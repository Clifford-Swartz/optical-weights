"""G3 (plan sections 2 and 8.6, DESIGN.md section 6): one decoder layer's linears replaced by compiled optics.

Gate G3: the perplexity increase with one full layer (all seven linears) optical must not exceed the increase
with that layer quantised to INT4-RTN (g128). This module builds the optical layers from finished compiles and
measures the perplexity under the ``models.swap`` protocol (WikiText-2 raw test split, non-overlapping
``seq_len``-token windows, fp32 model).

Optical layers
--------------
A compiled projection (one ``owc.runner`` run directory, or an in-memory ``CompileResult`` / ``TiledResult``) is
an ``OpticalPart``: tiles ``t`` at ``(r0, c0)`` of size ``m x n`` with complex effective matrices ``C_t``
``(m, N_lift_t)`` (DESIGN.md section 1, ``C[k, j] = c_k(e_j)``) and deployed detector gains ``s_t`` (float or
``(m,)``), an encoding, and for architecture C a digital residual ``R`` ``(M, N)``. The layer computes
(``models.swap.OpticalLinear``)::

    y = sum_t s_t Re(C_t lift(x[c0:c0+n]))  placed on rows r0:r0+m   +   x R^T   (+ bias)

* untiled runs: one tile, ``C_opt`` and the run's ``scale``;
* tiled runs (``owc.tiling``): the per-tile ``C_t`` and gains ``s_t`` times the tiled result's global refit
  ``s`` (``scale.json``; ``y = s sum_t s_t y_t``);
* architecture C (``owc.archs.lowrank``): its ``C_opt = (g / sigma) C_inner + lift(R_q) / sigma`` with deployed
  scale ``sigma`` contains the digital part; the tile keeps only the optical part
  ``C_opt - lift(R_q) / sigma`` and ``R = s R_q`` is applied digitally, so the sum is unchanged noise-free and
  detector noise never touches the digital path.

Noise (``NoiseConfig``, optional; one evaluation per device draw)
----------------------------------------------------------------
Static (fabrication) errors: one ``owc.noise.sample_draw`` per projection device and draw (seeded by
``derive_seed(seed, "g3", name, "static", draw)``) on the compiled system (in memory, or rebuilt from the run's
``system.pt`` by ``owc.transfer.load_run``), ``C_t,d`` from ``effective_matrix(draw)`` (tile draws split by
``owc.tiling.TiledSystem``). Dynamic noise: the input DAC (``owc.noise.apply_dac``, per tile lifted input, signed
for the signed encoding, unipolar for the pair rails) and homodyne detection (``owc.noise.DetectorNoise`` per tile,
calibrated on that tile's clean outputs of ``N_CALIB`` calibration activations), drawn afresh on every forward
call from a per-tile generator on the model's device. Calibration as in ``owc.noise.monte_carlo``: each tile's
detector gain is refitted per ``noise.recalibrate`` (``none``: design gain; ``scale``: one least-squares factor;
``per_channel``: per output) on its noisy calibration readout against its own target block
``x[c0:c0+n] (W - R)[r0:r0+m, c0:c0+n]^T`` (each tile is a separate optical block, calibrated by driving its
own inputs). Calibration activations are the cached training activations of the layer input (``models.extract``),
never the test text.

Threshold and output
--------------------
The G3 threshold is ``g3_threshold_delta`` of ``reports/g3_baselines.json`` when its protocol (seq_len, windows)
matches, else the INT4-RTN (g128) all-linears delta recomputed here. Results go to ``reports/g3_<tag>.json``::

    {"kind": "g3_optical", "model", "layer", "ppl_base", "eval": {...}, "smoke": bool,
     "layers": {"<L>": {"ppl": {...}, "delta": {"optical_all": dPPL (noise-free), "optical_all_noisy": median
                         dPPL over draws}, "g3_delta": the gate value (noisy if noise was given),
                         "g3_threshold_delta": INT4-RTN delta, "pass": bool, "complete": all seven linears optical,
                         "projections": {name: {source, metrics, ...}}}}}

``owc.report`` reads it (``g3_delta`` first; incomplete layers and ``"smoke": true`` files never count).

CLI::

    python -m owc.g3 --layer 15 [--sweep g3_layer] [--run q_proj=runs/x/hash ...] [--noise g2_corner]
                     [--draws 4] [--per-projection] [--tag NAME] [--smoke]
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from .config import NoiseConfig, RunConfig, from_dict
from .utils import REPO_ROOT

__all__ = [
    "PROJECTIONS",
    "N_CALIB",
    "OpticalPart",
    "part_from_result",
    "part_from_run",
    "find_layer_runs",
    "optical_linear",
    "noisy_modules",
    "evaluate_g3",
    "main",
]

#: decoder-layer linears (``models.extract.LINEAR_NAMES``; repeated here so importing owc.g3 needs no models/)
PROJECTIONS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
N_CALIB = 2048
#: unit-vector probes per batch when extracting a noisy device's matrix; the model and earlier layers share the
#: GPU here, and the default 64 needs one 10 GiB buffer on the 4608^2 grid
EXTRACT_CHUNK = 16
PathLike = Union[str, Path]
LogFn = Callable[..., Any]
Gain = Union[float, Tensor]


# ------------------------------------------------------------------------------------------------
# optical parts
# ------------------------------------------------------------------------------------------------

@dataclass
class OpticalPart:
    """One compiled projection, ready to become an ``OpticalLinear`` (module docstring).

    ``tiles``: dicts ``r0, c0, m, n, C`` (complex64 CPU ``(m, N_lift_t)``), ``scale`` (float or float64 ``(m,)``).
    ``residual``: digital ``(M, N)`` float32 (architecture C) or None. ``system``: the compiled device (needed for
    static noise; ``load_system`` rebuilds it for run directories). ``W``: the target (recalibration).
    ``X_cal``: calibration inputs ``(n, N)`` (default: cached training activations of the layer input).
    """

    name: str
    M: int
    N: int
    encoding: str
    tiles: List[Dict[str, Any]]
    residual: Optional[Tensor] = None
    source: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    system: Optional[nn.Module] = None
    W: Optional[Tensor] = None
    X_cal: Optional[Tensor] = None
    run_dir: Optional[Path] = None

    def load_system(self, device: Any = None) -> nn.Module:
        """The compiled device (rebuilt from ``system.pt`` for run directories, ``owc.transfer``)."""
        if self.system is None:
            if self.run_dir is None:
                raise ValueError(f"{self.name}: no compiled system available (static noise needs one)")
            from .transfer import load_run

            h = load_run(self.run_dir, device=device)
            self.system = h.system
            if self.W is None:
                self.W = h.bundle.W.detach().to("cpu", torch.float32)
            if self.X_cal is None and h.bundle.X_train is not None:
                self.X_cal = h.bundle.X_train[:N_CALIB].detach().to("cpu", torch.float32)
        return self.system


def _lift(x: Tensor, encoding: str) -> Tensor:
    if encoding == "signed":
        return x
    if encoding == "pair":
        return torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)
    raise ValueError(f"unknown encoding {encoding!r}")


def _gain(g: Any) -> Gain:
    """float, or a float64 CPU vector for per-channel gains."""
    if isinstance(g, Tensor):
        g = g.detach().to("cpu", torch.float64)
        return float(g) if g.numel() == 1 else g.reshape(-1)
    if isinstance(g, (list, tuple, np.ndarray)):
        a = torch.as_tensor(np.asarray(g, dtype=np.float64))
        return float(a) if a.numel() == 1 else a.reshape(-1)
    return float(g)


def _mul(a: Gain, b: Gain) -> Gain:
    if isinstance(a, Tensor) or isinstance(b, Tensor):
        return torch.as_tensor(a, dtype=torch.float64) * torch.as_tensor(b, dtype=torch.float64)
    return float(a) * float(b)


def _rows(g: Gain, r0: int, m: int) -> Gain:
    """Rows r0:r0+m of a global gain (scalar gains apply to every row)."""
    return g[r0:r0 + m] if isinstance(g, Tensor) and g.numel() > 1 else g


def _col(g: Gain) -> Any:
    return g.reshape(-1, 1) if isinstance(g, Tensor) and g.numel() > 1 else g


def _digital_split(C: Tensor, residual: Optional[Tensor], sigma: Optional[Gain],
                   encoding: str) -> Tensor:
    """Optical part ``C - lift(R) / sigma`` of an architecture-C effective matrix (``C`` unchanged otherwise)."""
    C = C.detach().to("cpu", torch.complex128)
    if residual is None:
        return C.to(torch.complex64)
    R = residual.detach().to("cpu", torch.float64)
    R_lift = R if encoding == "signed" else torch.cat([R, -R], dim=1)
    s = _gain(sigma)
    return (C - (R_lift / _col(s))).to(torch.complex64)


def _lowrank_parts(system: Optional[nn.Module]) -> Tuple[Optional[Tensor], Optional[Gain]]:
    """(R_q, sigma) of a LowRankResidualSystem (architecture C), else (None, None)."""
    if system is None or not hasattr(system, "residual") or not hasattr(system, "out_scale"):
        return None, None
    return system.residual.detach().to("cpu", torch.float32), _gain(system.out_scale)


def part_from_result(name: str, result: Any, encoding: Optional[str] = None, W: Optional[Tensor] = None,
                     X_cal: Optional[Tensor] = None) -> OpticalPart:
    """``OpticalPart`` of an in-memory ``CompileResult`` / ``TiledResult`` / arch-C result (module docstring)."""
    system = getattr(result, "system", None)
    if encoding is None:
        cfg = getattr(system, "cfg", None)
        encoding = getattr(cfg, "encoding", None) or getattr(system, "encoding", None) or "signed"
    W = (W if W is not None else result.W).detach().to("cpu", torch.float32)
    M, N = int(W.shape[0]), int(W.shape[1])
    tiles_in = getattr(result, "tiles", None)
    tiles: List[Dict[str, Any]] = []
    residual: Optional[Tensor] = None
    if tiles_in:
        s_glob = _gain(result.scale)
        for t in tiles_in:
            res_t = t.result
            R_t, sig_t = _lowrank_parts(res_t.system)
            g = _mul(_rows(s_glob, t.r0, t.m), _gain(res_t.scale))
            tiles.append({"r0": int(t.r0), "c0": int(t.c0), "m": int(t.m), "n": int(t.n),
                          "C": _digital_split(res_t.C_opt, R_t, sig_t, encoding), "scale": g})
            if R_t is not None:
                residual = torch.zeros(M, N, dtype=torch.float64) if residual is None else residual
                residual[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n] += _col(_rows(s_glob, t.r0, t.m)) * R_t.to(torch.float64)
    else:
        R, sig = _lowrank_parts(system)
        tiles.append({"r0": 0, "c0": 0, "m": M, "n": N, "C": _digital_split(result.C_opt, R, sig, encoding),
                      "scale": _gain(result.scale)})
        residual = None if R is None else R.to(torch.float64)
    return OpticalPart(name=name, M=M, N=N, encoding=encoding, tiles=tiles,
                       residual=None if residual is None else residual.to(torch.float32), source="result",
                       metrics=dict(getattr(result, "metrics", None) or {}), system=system, W=W, X_cal=X_cal)


def _read_json(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def part_from_run(name: str, run_dir: PathLike) -> OpticalPart:
    """``OpticalPart`` of a finished runner run directory (``C_opt.npy`` / ``C_tiles.npz``, ``scale.json``,
    ``layout.json``, ``config.yaml``; the arch-C residual from ``system.pt``). The system itself is rebuilt only
    when static noise needs it (``OpticalPart.load_system``)."""
    from .runner import load_yaml

    run_dir = Path(run_dir)
    if not (run_dir / "DONE").exists():
        raise FileNotFoundError(f"{run_dir}: not a finished run (no DONE)")
    cfg = from_dict(load_yaml(run_dir / "config.yaml"))
    metrics = _read_json(run_dir / "metrics.json")
    layout = _read_json(run_dir / "layout.json")
    enc = cfg.optics.encoding
    M, N = int(metrics["m"]), int(metrics["n"])
    s_glob = _gain(_read_json(run_dir / "scale.json").get("scale", 1.0))
    state: Dict[str, Tensor] = {}
    sp = run_dir / "system.pt"
    if sp.exists():
        from .transfer import load_system_file

        state = load_system_file(sp)["state"]

    def lowrank(prefix: str) -> Tuple[Optional[Tensor], Optional[Gain]]:
        if f"{prefix}residual" in state and f"{prefix}out_scale" in state:
            return state[f"{prefix}residual"].to(torch.float32), _gain(state[f"{prefix}out_scale"])
        return None, None

    from .archs import canonical_arch

    is_c = canonical_arch(cfg.arch) == "C"
    if is_c and not state:
        raise FileNotFoundError(f"{run_dir}: architecture C needs system.pt to separate its digital residual")
    tiles: List[Dict[str, Any]] = []
    residual: Optional[Tensor] = None
    tp = run_dir / "C_tiles.npz"
    if tp.exists() and layout.get("tiles"):
        z = np.load(tp)
        for i, ti in enumerate(layout["tiles"]):
            if f"t{i}" not in z:
                raise KeyError(f"{tp}: missing tile matrix t{i}")
            if f"s{i}" in z:
                s_t = _gain(z[f"s{i}"])
            elif ti.get("scale") is not None:
                s_t = _gain(ti["scale"])
            else:
                raise KeyError(f"{run_dir}: no detector gain for tile {i} (C_tiles.npz s{i} / layout.json)")
            r0, c0, m, n = (int(ti[k]) for k in ("r0", "c0", "m", "n"))
            R_t, sig_t = lowrank(f"tiles.{i}.")
            tiles.append({"r0": r0, "c0": c0, "m": m, "n": n,
                          "C": _digital_split(torch.from_numpy(z[f"t{i}"]), R_t, sig_t, enc),
                          "scale": _mul(_rows(s_glob, r0, m), s_t)})
            if R_t is not None:
                residual = torch.zeros(M, N, dtype=torch.float64) if residual is None else residual
                residual[r0:r0 + m, c0:c0 + n] += _col(_rows(s_glob, r0, m)) * R_t.to(torch.float64)
    else:
        C = torch.from_numpy(np.load(run_dir / "C_opt.npy"))
        R, sig = lowrank("")
        tiles.append({"r0": 0, "c0": 0, "m": M, "n": N, "C": _digital_split(C, R, sig, enc), "scale": s_glob})
        residual = None if R is None else R.to(torch.float64)
    return OpticalPart(name=name, M=M, N=N, encoding=enc, tiles=tiles,
                       residual=None if residual is None else residual.to(torch.float32), source=str(run_dir),
                       metrics=metrics, run_dir=run_dir)


def find_layer_runs(runs_dir: PathLike = "runs", model: str = "smollm2", layer: int = 15,
                    names: Sequence[str] = PROJECTIONS, sweeps: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    """Best finished run per projection of ``model`` layer ``layer`` (full matrices only, no blocks).

    Best = lowest error on the converged check grid when the run has one (``err_fine``), else its compile-grid
    ``err``; ties go to the newest run."""
    runs_dir = Path(runs_dir)
    best: Dict[str, Tuple[float, float, Path]] = {}
    for mp in runs_dir.glob("*/*/metrics.json"):
        rd = mp.parent
        if rd.parent.name.startswith(("_", ".")) or (sweeps and rd.parent.name not in sweeps):
            continue
        if not (rd / "DONE").exists():
            continue
        m = _read_json(mp)
        if m.get("matrix_source") != model or int(m.get("matrix_layer", -1)) != int(layer):
            continue
        nm = m.get("matrix_name")
        if nm not in names or "/block" in str(m.get("matrix_id", "")):
            continue
        err = m.get("err_fine") if m.get("err_fine") is not None else m.get("err")
        if err is None:
            continue
        key = (float(err), -mp.stat().st_mtime)
        if nm not in best or key < best[nm][:2]:
            best[nm] = (key[0], key[1], rd)
    return {nm: v[2] for nm, v in sorted(best.items(), key=lambda kv: list(names).index(kv[0]))}


# ------------------------------------------------------------------------------------------------
# modules
# ------------------------------------------------------------------------------------------------

def optical_linear(part: OpticalPart, bias: Optional[Tensor] = None, tiles: Optional[List[Dict[str, Any]]] = None,
                   dac: Optional[Callable] = None) -> nn.Module:
    """``models.swap.OpticalLinear`` of ``part`` (noise-free unless ``tiles`` carry ``detector`` hooks)."""
    from models.swap import OpticalLinear

    tl = tiles if tiles is not None else part.tiles
    specs = []
    for t in tl:
        s = t["scale"]
        specs.append({"r0": t["r0"], "c0": t["c0"], "C": t["C"], "encoding": part.encoding,
                      "scale": s.to(torch.float32) if isinstance(s, Tensor) else float(s),
                      **({"detector": t["detector"]} if t.get("detector") is not None else {})})
    return OpticalLinear(specs, in_features=part.N, out_features=part.M, bias=bias, residual=part.residual,
                         dac=dac)


def _tile_matrices(part: OpticalPart, noise: NoiseConfig, seed: int, draw: int, device: Any) -> List[Tensor]:
    """Complex tile matrices of one fabricated device (static noise), optical parts only."""
    from .noise import _effective, derive_seed, make_generator, sample_draw

    system = part.load_system(device)
    d = sample_draw(noise, system, make_generator(derive_seed(int(seed), "g3", part.name, "static", int(draw))))
    out = []
    tiled = hasattr(system, "_tile_draw")                  # owc.tiling.TiledSystem: one draw part per tile
    subs = list(system.tiles) if tiled else [system]
    for i, sysm in enumerate(subs):
        di = system._tile_draw(d, i) if tiled else d
        C = _effective(sysm, di, EXTRACT_CHUNK)
        R, sig = _lowrank_parts(sysm)
        out.append(_digital_split(C, R, sig, part.encoding))
    if len(out) != len(part.tiles):
        raise ValueError(f"{part.name}: the system has {len(out)} tiles, the part {len(part.tiles)}")
    if part.run_dir is not None:                           # rebuilt next draw: the model shares this GPU
        part.system = None
        del system, subs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def noisy_modules(part: OpticalPart, noise: NoiseConfig, X_cal: Tensor, seed: int = 0, draw: int = 0,
                  device: Any = None, bias: Optional[Tensor] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    """The projection as one fabricated, calibrated device with dynamic noise (module docstring).

    Returns ``(OpticalLinear, info)``; ``info`` holds per-tile recalibrated gains and photon scales."""
    from .noise import (DetectorNoise, apply_dac, derive_seed, detector_active, make_generator, static_active)
    from .metrics import per_channel_scale

    dev = torch.device(device) if device is not None else torch.device("cpu")
    Cs = _tile_matrices(part, noise, seed, draw, dev) if static_active(noise) else [t["C"] for t in part.tiles]
    W = part.W
    if W is None:
        raise ValueError(f"{part.name}: recalibration needs the target W")
    W64 = W.to(dev, torch.float64)
    R64 = None if part.residual is None else part.residual.to(dev, torch.float64)
    X = X_cal.to(dev, torch.float64)
    signed = part.encoding == "signed"
    bits = int(noise.enc_bits)
    det_on = detector_active(noise)
    tiles, info = [], {"tiles": []}
    for i, (t, C) in enumerate(zip(part.tiles, Cs)):
        r0, c0, m, n = t["r0"], t["c0"], t["m"], t["n"]
        z = _lift(X[:, c0:c0 + n], part.encoding)
        if bits > 0:
            z = apply_dac(z, bits, signed)
        C128 = C.to(dev, torch.complex128)
        c = torch.complex(z @ C128.real.T, z @ C128.imag.T)                 # clean calibration readout
        det = DetectorNoise(noise, c) if det_on else None
        y = det(c, make_generator(derive_seed(int(seed), "g3", part.name, "cal", int(draw), i), dev)) \
            if det is not None else c.real
        target = W64[r0:r0 + m, c0:c0 + n] - (0.0 if R64 is None else R64[r0:r0 + m, c0:c0 + n])
        T = X[:, c0:c0 + n] @ target.T
        s0 = t["scale"]
        mode = noise.recalibrate
        if mode == "none":
            s = s0
        elif mode == "per_channel":
            s = per_channel_scale(y, T).to("cpu")
        else:                                                               # "scale": one LS factor
            s0d = s0.to(dev) if isinstance(s0, Tensor) else s0
            p = y * (s0d.reshape(1, -1) if isinstance(s0d, Tensor) else s0d)
            den = float((p * p).sum())
            alpha = float((p * T).sum()) / den if den > 0 else 0.0
            s = _mul(alpha, s0)
        hook = None
        if det is not None:
            gen = make_generator(derive_seed(int(seed), "g3", part.name, "det", int(draw), i), dev)
            hook = functools.partial(det, generator=gen)
        tiles.append({**t, "C": C.to("cpu", torch.complex64), "scale": s, "detector": hook})
        info["tiles"].append({"tile": i, "scale": _gain(s) if not isinstance(s, Tensor) else
                              float(s.double().pow(2).mean().sqrt()),
                              "photon_scale": None if det is None else det.g,
                              "adc_full_scale": None if det is None else det.full_scale})
    dac = functools.partial(apply_dac, bits=bits, signed=signed) if bits > 0 else None
    return optical_linear(part, bias=bias, tiles=tiles, dac=dac), info


# ------------------------------------------------------------------------------------------------
# evaluation
# ------------------------------------------------------------------------------------------------

def _ppl(model: nn.Module, ids: Tensor, layer: Optional[int], modules: Dict[str, nn.Module], seq_len: int,
         max_windows: Optional[int], batch_size: Optional[int]) -> Tuple[float, int, int]:
    from models.swap import nll_from_ids, swapped

    if layer is None or not modules:
        total, count, nw = nll_from_ids(model, ids, seq_len=seq_len, max_windows=max_windows, batch_size=batch_size)
    else:
        with swapped(model, layer, modules):
            total, count, nw = nll_from_ids(model, ids, seq_len=seq_len, max_windows=max_windows,
                                            batch_size=batch_size)
    return math.exp(total / count), count, nw


def _baseline_threshold(path: Path, layer: int, seq_len: int, n_windows: int) -> Optional[Dict[str, Any]]:
    """INT4-RTN reference of ``layer`` from ``g3_baselines.json`` if its protocol matches this evaluation."""
    d = _read_json(path)
    ev = d.get("eval") or {}
    e = (d.get("layers") or {}).get(str(layer))
    if not e or int(ev.get("seq_len", -1)) != int(seq_len) or int(ev.get("n_windows", -1)) != int(n_windows):
        return None
    thr = e.get("g3_threshold_delta")
    if thr is None:
        return None
    return {"threshold": float(thr), "ppl_base": d.get("ppl_base"), "source": str(path)}


def evaluate_g3(parts: Dict[str, OpticalPart], layer: int, *, model_name: str = "smollm2", model: Any = None,
                ids: Optional[Tensor] = None, noise: Optional[NoiseConfig] = None, draws: int = 1, seed: int = 0,
                seq_len: int = 1024, max_windows: Optional[int] = None, batch_size: Optional[int] = None,
                per_projection: bool = False, threshold: Optional[float] = None,
                baselines: Optional[PathLike] = None, device: Any = None, out: Optional[PathLike] = None,
                tag: str = "optical", smoke: bool = False, log: Optional[LogFn] = print) -> Dict[str, Any]:
    """Perplexity with ``layer``'s projections replaced by their optics (module docstring); writes ``out``.

    ``model`` / ``ids`` default to ``models.extract.load_model(model_name)`` and the WikiText-2 test tokens.
    ``threshold`` overrides the INT4-RTN delta (else ``baselines`` = reports/g3_baselines.json if the protocol
    matches, else recomputed with ``owc.baselines.quantize_rtn``)."""
    from models import extract as ex
    from models.swap import MatrixLinear

    log = log if log is not None else (lambda *a, **k: None)
    t_start = time.perf_counter()
    unknown = sorted(set(parts) - set(PROJECTIONS))
    if unknown:
        raise ValueError(f"unknown projections {unknown}; expected names in {PROJECTIONS}")
    if model is None:
        model, tok = ex.load_model(model_name, device=device)
        if ids is None:
            ids = ex.wikitext2_ids(tok, "test")
    if ids is None:
        raise ValueError("ids (token ids of the evaluation text) are required with a custom model")
    dev = next(model.parameters()).device
    lin = {nm: ex.get_linear(model, layer, nm) for nm in parts}
    for nm, p in parts.items():
        out_f, in_f = int(lin[nm].weight.shape[0]), int(lin[nm].weight.shape[1])
        if (p.M, p.N) != (out_f, in_f):
            raise ValueError(f"{nm}: compiled {p.M} x {p.N}, layer {layer} has {out_f} x {in_f}")
        if p.W is None:
            p.W = lin[nm].weight.detach().to("cpu", torch.float32)
    bias = {nm: lin[nm].bias for nm in parts}
    complete = set(parts) == set(PROJECTIONS)

    ppl0, count, n_win = _ppl(model, ids, None, {}, seq_len, max_windows, batch_size)
    log(f"g3: {model_name} layer {layer}, base PPL {ppl0:.4f} ({n_win} windows x {seq_len}, {count} tokens)")
    ref = None
    if threshold is None:
        bp = Path(baselines) if baselines is not None else REPO_ROOT / "reports" / "g3_baselines.json"
        ref = _baseline_threshold(bp, layer, seq_len, n_win) if bp.exists() else None
        if ref is not None:
            threshold = ref["threshold"]
            log(f"g3: INT4-RTN threshold +{threshold:.4f} from {bp.name}")
        else:
            from .baselines import quantize_rtn

            mods = {nm: MatrixLinear(quantize_rtn(ex.get_linear_weight(model, layer, nm), 4, 128),
                                     bias=ex.get_linear(model, layer, nm).bias) for nm in PROJECTIONS}
            p4, _, _ = _ppl(model, ids, layer, mods, seq_len, max_windows, batch_size)
            threshold = p4 - ppl0
            ref = {"threshold": threshold, "ppl_int4": p4, "source": "recomputed (INT4-RTN g128, all linears)"}
            log(f"g3: INT4-RTN all-linears PPL {p4:.4f} -> threshold +{threshold:.4f} (recomputed)")

    entry: Dict[str, Any] = {"ppl": {}, "delta": {}, "complete": complete, "g3_threshold_delta": threshold,
                             "threshold_source": None if ref is None else ref.get("source"),
                             "projections": {nm: {"source": p.source, "tiles": len(p.tiles),
                                                  "encoding": p.encoding, "residual": p.residual is not None,
                                                  **{k: p.metrics.get(k) for k in
                                                     ("arch", "K", "P", "levels", "oversample_final", "err",
                                                      "err_fine", "metric", "matrix_err", "act_err", "int4_ratio",
                                                      "eta") if k in p.metrics}}
                                             for nm, p in parts.items()}}
    key = "optical_all" if complete else "optical_partial"
    ideal = {nm: optical_linear(p, bias=bias[nm]) for nm, p in parts.items()}
    p_opt, _, _ = _ppl(model, ids, layer, ideal, seq_len, max_windows, batch_size)
    entry["ppl"][key] = p_opt
    entry["delta"][key] = p_opt - ppl0
    log(f"g3: {len(parts)}/7 linears optical (noise-free): PPL {p_opt:.4f} ({p_opt - ppl0:+.4f})")
    del ideal
    if per_projection:
        for nm, p in parts.items():
            pp, _, _ = _ppl(model, ids, layer, {nm: optical_linear(p, bias=bias[nm])}, seq_len, max_windows,
                            batch_size)
            entry["ppl"][f"optical_{nm}"] = pp
            entry["delta"][f"optical_{nm}"] = pp - ppl0
            log(f"g3:   {nm} alone: PPL {pp:.4f} ({pp - ppl0:+.4f})")
    gate = entry["delta"][key]
    if noise is not None:
        from .noise import dynamic_active, static_active

        if not (static_active(noise) or dynamic_active(noise)):
            log("g3: the noise config has no active source; noise-free result only")
        else:
            entry["noise"] = dataclasses.asdict(noise)
            entry["noise_draws"] = []
            n_draws = max(1, int(draws)) if static_active(noise) else 1
            for d in range(n_draws):
                mods, infos = {}, {}
                for nm, p in parts.items():
                    X_cal = p.X_cal
                    if X_cal is None:
                        X_cal = ex.load_activations(model_name, layer, ex.INPUT_KEY[nm], "train", n=N_CALIB)
                        p.X_cal = X_cal
                    mods[nm], infos[nm] = noisy_modules(p, noise, X_cal[:N_CALIB], seed=seed, draw=d, device=dev,
                                                        bias=bias[nm])
                pn, _, _ = _ppl(model, ids, layer, mods, seq_len, max_windows, batch_size)
                entry["noise_draws"].append({"draw": d, "ppl": pn, "delta": pn - ppl0, "tiles": infos})
                log(f"g3: noisy device draw {d + 1}/{n_draws}: PPL {pn:.4f} ({pn - ppl0:+.4f})")
                del mods
            deltas = [r["delta"] for r in entry["noise_draws"]]
            entry["delta"][key + "_noisy"] = statistics.median(deltas)
            entry["ppl"][key + "_noisy"] = statistics.median([r["ppl"] for r in entry["noise_draws"]])
            gate = entry["delta"][key + "_noisy"]
    if complete:
        entry["g3_delta"] = gate
        entry["pass"] = bool(gate <= threshold)
    res = {"kind": "g3_optical", "model": model_name, "layer": int(layer), "tag": tag, "smoke": bool(smoke),
           "ppl_base": ppl0,
           "eval": {"dataset": "wikitext-2-raw-v1", "split": "test", "seq_len": int(seq_len), "n_windows": n_win,
                    "n_predicted_tokens": count, "max_windows": max_windows},
           "layers": {str(layer): entry}, "seconds": time.perf_counter() - t_start}
    try:
        from .utils import provenance

        res["provenance"] = provenance()
    except Exception:                                      # provenance is informative only
        pass
    if complete:
        log(f"g3: layer {layer}: optical {'(noisy) ' if noise is not None else ''}dPPL {gate:+.4f} vs INT4-RTN "
            f"{threshold:+.4f} -> {'PASS' if entry['pass'] else 'FAIL'}{' [smoke: not gate evidence]' if smoke else ''}")
    else:
        log(f"g3: layer {layer}: only {sorted(parts)} optical; not a G3 result")
    if out is not None:
        op = Path(out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=1, default=str))
        log(f"g3: wrote {op}")
    return res


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def _noise_from_args(args: argparse.Namespace) -> Optional[NoiseConfig]:
    if args.noise is None:
        return None
    from .noise import preset

    spec = args.noise
    if spec.endswith((".yaml", ".yml", ".json")):
        from .runner import load_yaml

        d = load_yaml(Path(spec)) if not spec.endswith(".json") else json.loads(Path(spec).read_text())
        return NoiseConfig(**d)
    if spec.lstrip().startswith("{"):
        return NoiseConfig(**json.loads(spec))
    return preset(spec)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m owc.g3", description="G3: one layer optical, perplexity vs INT4-RTN.")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--model", default="smollm2")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--sweep", action="append", default=None, help="only runs of these sweeps (repeatable)")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=RUN_DIR",
                    help="explicit run directory for a projection (overrides discovery)")
    ap.add_argument("--noise", default=None, help="noise preset (owc.noise.PRESETS), YAML/JSON file or JSON object")
    ap.add_argument("--draws", type=int, default=1, help="device draws with static noise (median reported)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--per-projection", action="store_true", help="also swap each projection alone")
    ap.add_argument("--allow-partial", action="store_true", help="evaluate even if some projections are missing")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="plumbing check: never counted as G3 evidence")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    runs = find_layer_runs(args.runs_dir, args.model, args.layer, sweeps=args.sweep)
    for spec in args.run:
        nm, _, path = spec.partition("=")
        if nm not in PROJECTIONS or not path:
            ap.error(f"--run expects NAME=RUN_DIR with NAME in {PROJECTIONS}, got {spec!r}")
        runs[nm] = Path(path)
    missing = [nm for nm in PROJECTIONS if nm not in runs]
    print(f"g3: runs for {args.model} layer {args.layer}: " + ", ".join(f"{k}={v}" for k, v in runs.items()))
    if not runs or (missing and not args.allow_partial):
        print(f"g3: missing compiled projections {missing} (compile them, e.g. configs/g3_layer.yaml, or pass "
              f"--allow-partial)")
        return 2
    parts = {nm: part_from_run(nm, rd) for nm, rd in runs.items()}
    noise = _noise_from_args(args)
    tag = args.tag or (f"{args.model}_L{args.layer}" + (f"_{args.noise}" if args.noise and "{" not in args.noise
                                                        and "/" not in args.noise else ""))
    if args.out:
        out = Path(args.out)
    elif args.smoke:
        out = Path(args.runs_dir) / "_g3" / f"g3_{tag}.json"       # never in reports/: not gate evidence
    else:
        out = REPO_ROOT / "reports" / f"g3_{tag}.json"
    from .utils import get_device

    evaluate_g3(parts, args.layer, model_name=args.model, noise=noise, draws=args.draws, seed=args.seed,
                seq_len=args.seq_len, max_windows=args.max_windows, batch_size=args.batch_size,
                per_projection=args.per_projection, device=get_device(args.device), out=out, tag=tag,
                smoke=args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
