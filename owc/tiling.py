"""Tiling (plan section 4 "Tiling", sweep 8.5): a large W split into blocks, one optical block per tile.

Geometry
--------
``split_tiles(M, N, tile)`` cuts the (M, N) matrix into row-major blocks ``(r0, c0, m, n)`` of ``tile x tile``
(or ``tile = (tm, tn)``); the last row / column of blocks is smaller when ``tile`` does not divide M or N.
Tile ``(r0, c0, m, n)`` is compiled as its own optical block for ``W[r0:r0+m, c0:c0+n]`` with input slice
``x[c0:c0+n]`` (same optics and compile settings for every tile, seed ``tile_seed(ccfg.seed, i)``, training /
evaluation activations sliced to the tile's columns).

Electronic assembly
-------------------
Each tile has its own detector gain ``s_t`` (float, or (m,) per-channel) applied electronically after its
homodyne readout. Tiles that split the input (same rows, different columns) are summed, tiles that split the
output are concatenated::

    y[r0:r0+m] += s_t * Re(C_t z_t),        z_t = lift(x[c0:c0+n]) = z[cols_t]

where ``z = lift(x)`` is the lift of the full input and ``cols_t`` are the tile's lifted columns: ``c0..c0+n``
(signed), or ``c0..c0+n`` and ``N+c0..N+c0+n`` (pair encoding: both rails of the tile's inputs). Because every
tile is linear in its lifted input, the assembled system is the lifted matrix

    W_opt_full[r0:r0+m, cols_t] = s_t W_opt,t        (M, N_lift),   y = W_opt_full lift(x)

``TiledSystem`` implements the ``OpticalSystem`` protocol for this assembly (lift / target_lift / forward /
effective_matrix / efficiency / plate_stacks / phase_parameters / set_quant_beta / quantized_levels /
describe), so ``owc.compile.evaluate`` and ``owc.noise.monte_carlo`` work on tiled results unchanged.

Assembled metrics (``TiledResult.metrics``) are ``owc.compile.evaluate`` on the ``TiledSystem`` against the full
W: ``matrix_err`` is the lifted Frobenius error of ``W_opt_full`` vs ``target_lift(W)`` with one global
least-squares gain on top of the per-tile gains (``matrix_err_norefit`` without it; for the signed encoding
the lifted matrix is the signed-equivalent matrix, for the pair encoding ``matrix_err_signed`` reports the
signed-equivalent part ``(A - B)/2``); ``act_err`` compares the summed tile outputs on the full ``X_eval``
(lifted per-tile readouts, so the pair encoding's common mode is included) with ``X_eval W^T``. Efficiencies
are input-power weighted over tiles (each tile has its own encoder and detectors):
``eta = sum_t E||c_t||^2 / sum_t E||u0_t||^2``.

Approximations of the assembled ``TiledSystem`` under noise: the per-tile gains are fixed electronic gains, and
an ``owc.noise`` detector model applied to its outputs treats the electronic sum as one detector (per-tile shot
noise scaled by ``s_t`` would be the physical model). A device draw's ``stack_draws`` are split across tiles in
``plate_stacks()`` order and ``enc_gain`` (full lifted length) is sliced per tile, i.e. tiles that share inputs
share encoder errors.

Checkpoints: with ``run_dir`` each tile compiles with its own ``run_dir/ckpt_tiles/t<i>/ckpt.pt`` (finished tiles
keep their final checkpoint, so a resumed tiled compile skips them), and ``run_dir/ckpt.pt`` is a small manifest
so the runner sees the run as resumable. Both are removed once the tiled result is assembled (the runner then
keeps the result in ``compiled.pt``).
"""
from __future__ import annotations

import dataclasses
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from .compile import (CompileResult, _S_EVAL, _errors, _evaluate, _gpu_peak_gb, _is_pair, _plain, _sync, _takes_kw,
                      compile_matrix, eval_inputs, stream_seed)
from .config import CompileConfig, OpticsConfig

__all__ = ["Tile", "TiledResult", "TiledSystem", "split_tiles", "tile_seed", "lifted_columns", "compile_tiled"]

TileSpec = Union[int, Tuple[int, int], Sequence[int]]


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------

def _tile_hw(tile: TileSpec) -> Tuple[int, int]:
    if isinstance(tile, (tuple, list)):
        if len(tile) != 2:
            raise ValueError(f"tile must be an int or (tile_m, tile_n), got {tile!r}")
        tm, tn = int(tile[0]), int(tile[1])
    else:
        tm = tn = int(tile)
    if tm <= 0 or tn <= 0:
        raise ValueError(f"tile sizes must be positive, got {tile!r}")
    return tm, tn


def split_tiles(M: int, N: int, tile: TileSpec) -> List[Tuple[int, int, int, int]]:
    """Row-major blocks ``(r0, c0, m, n)`` covering an (M, N) matrix; edge tiles are smaller."""
    M, N = int(M), int(N)
    if M <= 0 or N <= 0:
        raise ValueError(f"matrix shape must be positive, got {(M, N)}")
    tm, tn = _tile_hw(tile)
    return [(r0, c0, min(tm, M - r0), min(tn, N - c0)) for r0 in range(0, M, tm) for c0 in range(0, N, tn)]


def tile_seed(seed: int, index: int) -> int:
    """Compile seed of tile ``index``: tile 0 keeps ``seed``; the others get independent streams."""
    return int(seed) if int(index) == 0 else stream_seed(int(seed), 1000 + int(index))


def lifted_columns(c0: int, n: int, N: int, encoding: str) -> Tensor:
    """Lifted-input columns of a tile's inputs ``x[c0:c0+n]`` within ``lift(x)`` of the full N inputs."""
    cols = torch.arange(int(c0), int(c0) + int(n))
    if encoding == "signed":
        return cols
    if encoding == "pair":
        return torch.cat([cols, cols + int(N)])
    raise ValueError(f"unknown encoding {encoding!r}")


# ------------------------------------------------------------------------------------------------
# assembled system
# ------------------------------------------------------------------------------------------------

class TiledSystem(nn.Module):
    """Electronic assembly of independently compiled tiles (``OpticalSystem`` protocol, see module docstring).

    ``boxes[i] = (r0, c0, m, n)``; ``systems[i]`` the compiled tile system (N_lift_t lifted inputs, m outputs);
    ``scales[i]`` its detector gain (float or (m,) tensor). All tiles must share the optics encoding ``cfg``.
    """

    arch = "tiled"

    def __init__(self, boxes: Sequence[Tuple[int, int, int, int]], systems: Sequence[nn.Module],
                 scales: Sequence[Any], M: int, N: int, cfg: OpticsConfig):
        super().__init__()
        if not (len(boxes) == len(systems) == len(scales)) or len(boxes) == 0:
            raise ValueError("need one box, system and scale per tile (at least one tile)")
        self.cfg = cfg
        self.M, self.N = int(M), int(N)
        self.encoding = cfg.encoding
        self.N_lift = self.N if self.encoding == "signed" else 2 * self.N
        self.boxes: List[Tuple[int, int, int, int]] = [tuple(int(v) for v in b) for b in boxes]  # type: ignore
        self.tiles = nn.ModuleList(list(systems))
        dev = None
        for i, (sysm, (r0, c0, m, n)) in enumerate(zip(self.tiles, self.boxes)):
            if r0 < 0 or c0 < 0 or r0 + m > self.M or c0 + n > self.N:
                raise ValueError(f"tile {i} {(r0, c0, m, n)} lies outside the {self.M} x {self.N} matrix")
            if int(getattr(sysm, "M", m)) != m or int(getattr(sysm, "N", n)) != n:
                raise ValueError(f"tile {i}: system is {getattr(sysm, 'M', '?')} x {getattr(sysm, 'N', '?')}, "
                                 f"box is {m} x {n}")
            p = next(iter(sysm.parameters()), None)
            dev = p.device if p is not None else torch.device("cpu")
            rdt = p.dtype if (p is not None and not p.dtype.is_complex) else torch.float32
            s = torch.as_tensor(scales[i], dtype=torch.float64).reshape(-1)
            if s.numel() not in (1, m):
                raise ValueError(f"tile {i}: scale must be a scalar or have m={m} entries, got {s.numel()}")
            self.register_buffer(f"scale_{i}", s.to(device=dev, dtype=rdt))
            cols = lifted_columns(c0, n, self.N, self.encoding)
            if int(getattr(sysm, "N_lift", cols.numel())) != cols.numel():
                raise ValueError(f"tile {i}: system has N_lift={sysm.N_lift}, expected {cols.numel()}")
            self.register_buffer(f"cols_{i}", cols.to(dev), persistent=False)
            self.register_buffer(f"rows_{i}", torch.arange(r0, r0 + m, device=dev), persistent=False)
        self._nstacks = [len(list(s.plate_stacks())) if hasattr(s, "plate_stacks") else 0 for s in self.tiles]

    # ---- helpers ---------------------------------------------------------------------------------
    def scale_of(self, i: int) -> Tensor:
        return getattr(self, f"scale_{i}")

    def cols_of(self, i: int) -> Tensor:
        return getattr(self, f"cols_{i}")

    def _tile_draw(self, draw: Any, i: int) -> Any:
        """The part of a device draw that belongs to tile i (stack draws in plate_stacks() order, enc_gain
        columns of the tile's lifted inputs)."""
        if draw is None:
            return None
        sd = None
        if getattr(draw, "stack_draws", None):
            total = sum(self._nstacks)
            if len(draw.stack_draws) != total:
                raise ValueError(f"draw has {len(draw.stack_draws)} stack draws, the tiled system has {total} stacks")
            a = sum(self._nstacks[:i])
            sd = list(draw.stack_draws[a:a + self._nstacks[i]])
            if len(sd) == 1:                           # single-stack tile: its draw is that stack's draw
                one = sd[0]
                return dataclasses.replace(one, enc_gain=self._gain_slice(draw.enc_gain, i),
                                           ref_offset=draw.ref_offset, stack_draws=None)
        return dataclasses.replace(draw, enc_gain=self._gain_slice(draw.enc_gain, i), stack_draws=sd)

    def _gain_slice(self, g: Any, i: int) -> Optional[Tensor]:
        if g is None:
            return None
        g = torch.as_tensor(g)
        if g.shape[-1] != self.N_lift:
            raise ValueError(f"enc_gain must have N_lift={self.N_lift} entries, got {tuple(g.shape)}")
        return g.index_select(-1, self.cols_of(i).to(g.device))

    # ---- protocol --------------------------------------------------------------------------------
    def lift(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.N:
            raise ValueError(f"expected last dim N={self.N}, got {tuple(x.shape)}")
        return x if self.encoding == "signed" else torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)

    def target_lift(self, W: Tensor) -> Tensor:
        if W.shape[-1] != self.N:
            raise ValueError(f"expected W with N={self.N} columns, got {tuple(W.shape)}")
        return W if self.encoding == "signed" else torch.cat([W, -W], dim=-1)

    def forward(self, z: Tensor, draw: Any = None, return_complex: bool = False) -> Tensor:
        """Lifted inputs (..., N_lift) -> electronically summed outputs (..., M): ``sum_t s_t y_t`` placed on rows."""
        if z.shape[-1] != self.N_lift:
            raise ValueError(f"expected last dim N_lift={self.N_lift}, got {tuple(z.shape)}")
        out: Optional[Tensor] = None
        for i, sysm in enumerate(self.tiles):
            zt = z.index_select(-1, self.cols_of(i).to(z.device))
            y = sysm(zt, self._tile_draw(draw, i), return_complex=return_complex)
            y = y * self.scale_of(i).to(y.device)
            if out is None:
                out = y.new_zeros(*y.shape[:-1], self.M)
            out = out.index_add(-1, getattr(self, f"rows_{i}").to(y.device), y)
        assert out is not None
        return out

    @torch.no_grad()
    def effective_matrix(self, draw: Any = None, complex: bool = False, chunk: int = 64) -> Tensor:
        """Assembled ``sum_t s_t C_t`` placed at (rows_t, cols_t): (M, N_lift), real part unless ``complex``."""
        C: Optional[Tensor] = None
        for i, sysm in enumerate(self.tiles):
            fn = sysm.effective_matrix
            d = self._tile_draw(draw, i)
            Ct = fn(d, complex=True, chunk=chunk) if _takes_kw(fn, "chunk") else fn(d, complex=True)
            if C is None:
                C = torch.zeros(self.M, self.N_lift, dtype=Ct.dtype, device=Ct.device)
            r0, _, m, _ = self.boxes[i]
            s = self.scale_of(i).to(Ct.device).reshape(-1, 1)
            C[r0:r0 + m].index_add_(1, self.cols_of(i).to(Ct.device), s * Ct)
        assert C is not None
        return C if complex else C.real.contiguous()

    @torch.no_grad()
    def efficiency(self, z: Tensor, draw: Any = None, chunk: int = 64) -> Dict[str, float]:
        """Input-power-weighted efficiencies over the tiles (each tile has its own encoder and detectors)."""
        if z.dim() == 1:
            z = z[None]
        acc = {"in": 0.0, "eta": 0.0, "eta_signal": 0.0, "eta_plane": 0.0}
        for i, sysm in enumerate(self.tiles):
            zt = z.index_select(-1, self.cols_of(i).to(z.device))
            d = self._tile_draw(draw, i)
            w = zt.to(torch.float64).pow(2)
            if d is not None and getattr(d, "enc_gain", None) is not None:
                g = torch.as_tensor(d.enc_gain).to(device=zt.device, dtype=torch.complex128)
                w = w * (g.real.pow(2) + g.imag.pow(2))
            e_in = float(w.sum())
            if e_in <= 0.0:
                continue
            fn = sysm.efficiency
            r = fn(zt, d, chunk=chunk) if _takes_kw(fn, "chunk") else fn(zt, d)
            acc["in"] += e_in
            for k in ("eta", "eta_signal", "eta_plane"):
                acc[k] += e_in * float(r[k])
        if acc["in"] <= 0.0:
            nan = float("nan")
            return {"eta": nan, "eta_signal": nan, "eta_plane": nan}
        return {k: acc[k] / acc["in"] for k in ("eta", "eta_signal", "eta_plane")}

    def plate_stacks(self) -> list:
        return [st for s in self.tiles for st in (s.plate_stacks() if hasattr(s, "plate_stacks") else [])]

    def phase_parameters(self) -> List[nn.Parameter]:
        return [p for s in self.tiles for p in s.phase_parameters()]

    def set_quant_beta(self, beta: float) -> None:
        for s in self.tiles:
            s.set_quant_beta(beta)

    def set_grad_checkpoint(self, on: bool) -> None:
        for s in self.tiles:
            if hasattr(s, "set_grad_checkpoint"):
                s.set_grad_checkpoint(on)

    def quantized_levels(self) -> List[Tensor]:
        out: List[Tensor] = []
        for s in self.tiles:
            q = s.quantized_levels()
            out.extend(q if isinstance(q, (list, tuple)) else [q])
        return out

    def describe(self) -> Dict[str, Any]:
        first = self.tiles[0].describe() if hasattr(self.tiles[0], "describe") else {}
        return {"arch": self.arch, "tile_arch": first.get("arch"), "M": self.M, "N": self.N,
                "N_lift": self.N_lift, "encoding": self.encoding, "n_tiles": len(self.boxes),
                "tiles": [list(b) for b in self.boxes], "n_stacks": int(sum(self._nstacks)),
                "free_phases_per_weight": float(sum(p.numel() for p in self.phase_parameters())) / (self.M * self.N),
                "tile0": first}

    def extra_repr(self) -> str:
        return f"M={self.M}, N={self.N}, tiles={len(self.boxes)}, encoding={self.encoding!r}"


# ------------------------------------------------------------------------------------------------
# results
# ------------------------------------------------------------------------------------------------

class Tile(NamedTuple):
    """One compiled tile: block position / size and its ``CompileResult`` (a plain tuple ``(r0, c0, m, n, result)``)."""

    r0: int
    c0: int
    m: int
    n: int
    result: CompileResult

    @property
    def system(self) -> nn.Module:
        return self.result.system

    @property
    def scale(self) -> Any:
        return self.result.scale

    @property
    def C_opt(self) -> Tensor:
        return self.result.C_opt

    @property
    def W_opt(self) -> Tensor:
        return self.result.W_opt

    @property
    def matrix_err(self) -> Optional[float]:
        return self.result.metrics.get("matrix_err")

    @property
    def act_err(self) -> Optional[float]:
        return self.result.metrics.get("act_err")


@dataclass
class TiledResult:
    """Outcome of ``compile_tiled``.

    ``tiles``: ``[Tile(r0, c0, m, n, CompileResult)]``; ``metrics``: assembled metrics on the full matrix (module
    docstring); ``W_opt_full`` (M, N_lift): assembled effective matrix with the per-tile gains applied;
    ``scales``: per-tile gains; ``tile_table``: per-tile metrics rows. ``system``: the ``TiledSystem``;
    ``scale``: the global gain refitted on top of the per-tile gains (~1); ``C_opt`` (M, N_lift) complex
    assembly; ``history``: per-evaluation-step aggregate of the tile curves (``matrix_err`` is the exact
    norm-weighted RMS ``sqrt(sum_t e_t^2 ||W_t||^2 / sum_t ||W_t||^2)`` = the assembled error before the global
    refit; ``act_err`` the same weighting with each tile's target output energy, an approximation since tile
    outputs sharing rows add coherently); ``tile_histories``: the per-tile curves.
    """

    tiles: List[Tile]
    metrics: dict
    W_opt_full: Tensor
    scales: List[Any]
    tile_table: List[dict]
    system: TiledSystem
    W: Tensor
    W_target: Tensor
    scale: Any
    C_opt: Tensor
    history: List[dict]
    tile_histories: List[List[dict]]
    pruned: bool

    @property
    def systems(self) -> List[nn.Module]:
        return [t.result.system for t in self.tiles]

    @property
    def W_opt(self) -> Tensor:
        return self.W_opt_full

    def table(self):
        """Per-tile metrics as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.tile_table)


# ------------------------------------------------------------------------------------------------
# compile
# ------------------------------------------------------------------------------------------------

class _Prefixed:
    """Log wrapper that prefixes every message (tile id)."""

    def __init__(self, log: Callable, prefix: str):
        self.log, self.prefix = log, prefix

    def __call__(self, *args: Any, **kw: Any) -> Any:
        return self.log(self.prefix + " ".join(str(a) for a in args), **kw)


def _cols(X: Optional[Tensor], c0: int, n: int) -> Optional[Tensor]:
    return None if X is None else X[:, c0:c0 + n]


def _clear_caches(system: nn.Module) -> None:
    """Drop the cached transfer functions of a tile's propagators (rebuilt on demand, deterministic)."""
    for st in (system.plate_stacks() if hasattr(system, "plate_stacks") else []):
        prop = getattr(st, "prop", None)
        if prop is not None and hasattr(prop, "clear_cache"):
            prop.clear_cache()


def _aggregate_history(tiles: List[Tile], weights_m: List[float], weights_a: List[float]) -> List[dict]:
    """Per-step aggregate of the tile evaluation curves (steps every tile evaluated; see TiledResult)."""
    hists = [t.result.history for t in tiles]
    common = sorted(set.intersection(*[{int(r["step"]) for r in h} for h in hists])) if hists else []
    by_step = [{int(r["step"]): r for r in h} for h in hists]
    out = []
    wm, wa = sum(weights_m), sum(weights_a)
    for s in common:
        rows = [b[s] for b in by_step]

        def rms(key: str, w: List[float], tot: float) -> Optional[float]:
            vals = [r.get(key) for r in rows]
            if tot <= 0 or any(v is None for v in vals):
                return None
            return math.sqrt(sum(wi * float(v) ** 2 for wi, v in zip(w, vals)) / tot)

        def mean(key: str) -> Optional[float]:
            vals = [r.get(key) for r in rows if r.get(key) is not None]
            return float(sum(vals) / len(vals)) if vals else None

        row = {"step": s, "loss": mean("loss"), "lr": rows[0].get("lr"), "beta": rows[0].get("beta"),
               "matrix_err": rms("matrix_err", weights_m, wm), "act_err": rms("act_err", weights_a, wa),
               "matrix_err_cont": rms("matrix_err_cont", weights_m, wm),
               "act_err_cont": rms("act_err_cont", weights_a, wa), "eta": mean("eta"),
               "seconds": float(sum(float(r.get("seconds") or 0.0) for r in rows)),
               "gpu_mem": max((r.get("gpu_mem") for r in rows if r.get("gpu_mem") is not None), default=None),
               "tiles": len(rows)}
        if row["matrix_err"] is not None and row["matrix_err_cont"] is not None:
            row["quant_penalty"] = row["matrix_err"] - row["matrix_err_cont"]
        out.append(row)
    return out


#: keywords of ``compile_tiled`` that ``owc.archs.lowrank.compile_lowrank`` accepts (architecture C tiles)
_LOWRANK_KW = ("noise", "baseline_err", "device", "compile_fn")


def _tile_compiler(arch: str, kw: dict, log: Callable) -> Callable[..., Any]:
    """Per-tile compile function: ``compile_matrix(arch=...)``, or ``compile_lowrank`` for architecture C.

    Architecture C is the low-rank split + digital residual of ``compile_lowrank``; ``compile_matrix(arch="C")``
    would only build its inner optical system and fit it to the whole tile. For C the tile's ``arch_params``
    become ``compile_lowrank`` arguments (rank, residual_bits, inner_arch, ...), and only the keywords it takes are
    forwarded (``_LOWRANK_KW``). Consumes ``arch_params`` from ``kw`` for C; ``kw`` is left as is otherwise.
    """
    try:
        from .archs import canonical_arch

        a = canonical_arch(arch)
    except Exception:                                   # owc.archs unavailable: only A works anyway
        a = str(arch).upper()
    if a != "C":
        return lambda Wt, optics, c, **k2: compile_matrix(Wt, optics, c, arch=arch, **k2, **kw)
    from .archs.lowrank import compile_lowrank

    params = dict(kw.pop("arch_params", None) or {})
    extra = {k: kw[k] for k in _LOWRANK_KW if k in kw}
    dropped = sorted(k for k in kw if k not in _LOWRANK_KW)
    if dropped:
        log(f"tiled compile: arch C tiles go through compile_lowrank, which does not take {dropped}; not passed")
    return lambda Wt, optics, c, **k2: compile_lowrank(Wt, optics, c, **k2, **params, **extra)


def compile_tiled(W: Tensor, tile: TileSpec, optics: OpticsConfig, ccfg: CompileConfig,
                  X_train: Optional[Tensor] = None, X_eval: Optional[Tensor] = None, arch: str = "A",
                  **kw: Any) -> TiledResult:
    """Compile W tile by tile (module docstring) and assemble the electronic sum.

    ``kw`` is passed to ``owc.compile.compile_matrix`` for every tile (``arch_params``, ``noise``, ``baseline_err``,
    ``device``, ``wfm_*``, ``eta_samples``), except ``run_dir`` (per-tile checkpoint directories under it) and
    ``log`` (messages prefixed with the tile). Architecture C tiles are compiled by
    ``owc.archs.lowrank.compile_lowrank`` (``_tile_compiler``): every tile gets its own low-rank split, optical
    part and digital residual, and the tile systems are ``LowRankResidualSystem``\\ s (same protocol, so the
    assembly below is unchanged). Auto-pruning is checked per tile against ``baseline_err``; if a
    tile is pruned the remaining tiles are not compiled, ``pruned = True`` and the assembled metrics treat the
    missing tiles as zero output (an upper bound on the error).
    """
    log = kw.pop("log", print)
    log = log if log is not None else (lambda *a, **k: None)
    run_dir = kw.pop("run_dir", None)
    M, N = int(W.shape[0]), int(W.shape[1])
    compile_fn = _tile_compiler(arch, kw, log)
    boxes = split_tiles(M, N, tile)
    T = len(boxes)
    root = Path(run_dir) if run_dir is not None else None
    tdir = root / "ckpt_tiles" if root is not None else None
    manifest = root / "ckpt.pt" if root is not None else None

    def write_manifest(done: List[int]) -> None:
        if manifest is None:
            return
        manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest.with_name("ckpt.pt.tmp")
        torch.save({"kind": "tiled", "tile": tile, "n_tiles": T, "boxes": boxes, "done": list(done),
                    "tile_dirs": "ckpt_tiles/t<i>"}, str(tmp))
        tmp.replace(manifest)

    log(f"tiled compile: {M} x {N} in {T} tile(s) of {tile} ({arch}, K={optics.K}, P={optics.P})")
    t0 = time.perf_counter()
    write_manifest([])
    done: List[Tile] = []
    pruned = False
    for i, (r0, c0, m, n) in enumerate(boxes):
        c_i = dataclasses.replace(ccfg, seed=tile_seed(ccfg.seed, i))
        res = compile_fn(W[r0:r0 + m, c0:c0 + n], optics, c_i, X_train=_cols(X_train, c0, n),
                         X_eval=_cols(X_eval, c0, n),
                         run_dir=(tdir / f"t{i:04d}") if tdir is not None else None,
                         log=_Prefixed(log, f"[tile {i + 1}/{T} r{r0} c{c0} {m}x{n}] "))
        _clear_caches(res.system)                      # identical H per tile: do not keep one copy per tile
        done.append(Tile(r0, c0, m, n, res))
        write_manifest(list(range(len(done))))
        if res.pruned:
            pruned = True
            log(f"tiled compile: tile {i} pruned; stopping after {len(done)}/{T} tiles")
            break

    scales = [t.result.scale for t in done]
    tsys = TiledSystem([(t.r0, t.c0, t.m, t.n) for t in done], [t.result.system for t in done], scales, M, N,
                       optics)
    eta_samples = int(kw.get("eta_samples", 512))
    X_ev = None if X_eval is None else X_eval[:max(1, int(ccfg.eval_samples))]
    probe_seed = stream_seed(int(ccfg.seed), _S_EVAL)
    m_all, C = _evaluate(tsys, W, X_ev, ccfg.gain, None, n_probe=int(ccfg.eval_samples), probe_seed=probe_seed,
                         eta_samples=eta_samples, chunk=int(ccfg.probe_chunk))
    tsys.set_quant_beta(1.0 if int(optics.levels) > 0 else 0.0)
    for s in tsys.tiles:
        _clear_caches(s)
    # the same errors with the per-tile gains as calibrated (no global refit), from the assembled C
    Wd, W_t, Z, T64, _ = eval_inputs(tsys, W, X_ev, int(ccfg.eval_samples), probe_seed)
    m_fix = _errors(C, Wd, W_t, Z.to(torch.float64), T64, 1.0, _is_pair(tsys, N))

    # per-tile table and aggregate curve
    dev = C.device
    X64 = None if X_ev is None else X_ev.detach().to(dev, torch.float64)
    table, wm, wa = [], [], []
    for i, t in enumerate(done):
        mt = t.result.metrics
        Wt = Wd[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n]
        lifted = tsys.tiles[i].target_lift(Wt)
        wm.append(float(lifted.to(torch.float64).pow(2).sum()))
        if X64 is not None:
            wa.append(float((X64[:, t.c0:t.c0 + t.n] @ Wt.to(torch.float64).T).pow(2).sum()))
        else:
            wa.append(wm[-1])
        sc = t.result.scale
        table.append({"tile": i, "r0": t.r0, "c0": t.c0, "m": t.m, "n": t.n,
                      "matrix_err": mt.get("matrix_err"), "act_err": mt.get("act_err"),
                      "matrix_err_cont": mt.get("matrix_err_cont"), "quant_penalty": mt.get("quant_penalty"),
                      "eta": mt.get("eta"), "imag_frac": mt.get("imag_frac"),
                      "scale": float(sc) if not isinstance(sc, Tensor) else float(sc.double().pow(2).mean().sqrt()),
                      "steps_done": mt.get("steps_done"), "pruned": bool(t.result.pruned),
                      "compile_seconds": mt.get("compile_seconds"), "seconds_per_step": mt.get("seconds_per_step"),
                      "fro_norm": math.sqrt(wm[-1])})
    history = _aggregate_history(done, wm, wa)
    _sync(dev)
    n_phase = int(sum(p.numel() for p in tsys.phase_parameters()))
    # per-tile bookkeeping; arch C (compile_lowrank) keeps the optical compile's numbers under "optical"
    tm = [{**(t.result.metrics.get("optical") or {}), **t.result.metrics} for t in done]
    for x in tm:
        for k in ("steps_done", "compile_seconds", "train_seconds", "gpu_peak_gb"):
            if x.get(k) is None:
                x[k] = (x.get("optical") or {}).get(k)
    train_s = sum(float(x.get("train_seconds") or 0.0) for x in tm)
    steps_total = sum(int(x.get("steps_done") or 0) for x in tm)
    metrics = dict(_plain(m_all))
    metrics.update({
        "tile": list(tile) if isinstance(tile, (tuple, list)) else int(tile), "n_tiles": T,
        "tiles_compiled": len(done), "pruned": pruned,
        "matrix_err_norefit": m_fix["matrix_err"], "act_err_norefit": m_fix["act_err"],
        "tile_matrix_err_max": max((float(r["matrix_err"]) for r in table if r["matrix_err"] is not None),
                                   default=None),
        "tile_act_err_max": max((float(r["act_err"]) for r in table if r["act_err"] is not None), default=None),
        "steps": int(ccfg.steps), "steps_done": min(int(x.get("steps_done") or 0) for x in tm),
        "compile_seconds": time.perf_counter() - t0,
        "tile_compile_seconds": sum(float(x.get("compile_seconds") or 0.0) for x in tm),
        "train_seconds": train_s, "seconds_per_step": (train_s / steps_total) if steps_total else None,
        "gpu_peak_gb": max((x.get("gpu_peak_gb") for x in tm if x.get("gpu_peak_gb") is not None), default=None),
        "free_phases_per_weight": n_phase / float(M * N), "n_params": n_phase, "n_phase_params": n_phase,
        "init": ccfg.init, "objective": ccfg.objective, "gain_mode": ccfg.gain, "arch": arch,
        "levels": int(optics.levels), "M": M, "N": N, "N_lift": tsys.N_lift,
    })
    s_glob = m_all["act_scale"] if ccfg.objective == "activation" else m_all["scale"]
    if isinstance(s_glob, Tensor):
        s_glob = s_glob.to(dev, Wd.dtype)
    gpu = _gpu_peak_gb(dev)
    if gpu is not None:
        metrics["gpu_peak_gb"] = max(gpu, metrics["gpu_peak_gb"] or 0.0)
    log(f"tiled compile: done, {len(done)}/{T} tiles, matrix_err {metrics['matrix_err']:.4g}, act_err "
        f"{metrics['act_err']:.4g}, eta {metrics['eta']:.3g}, {metrics['compile_seconds']:.1f} s"
        f"{' [PRUNED]' if pruned else ''}")
    result = TiledResult(tiles=done, metrics=metrics, W_opt_full=C.real.contiguous(), scales=scales,
                         tile_table=table, system=tsys, W=W, W_target=W_t, scale=s_glob,
                         C_opt=C, history=history, tile_histories=[t.result.history for t in done], pruned=pruned)
    if tdir is not None:
        shutil.rmtree(tdir, ignore_errors=True)
    if manifest is not None and manifest.exists():
        manifest.unlink()
    return result
