"""Rebuild compiled optical systems from their state, on any field grid; transfer check of compiled plates.

Why
---
A compiled device is fully described by its configuration (``RunConfig``: optics, architecture, tiling) and the
state of its system module (plate phases, plus a few architecture tensors such as arch B's Sigma mask or arch C's
digital residual and gains). The field grid (``optics.oversample``) is a *numerical* choice, not part of the
device: plate pixel ``(i, j)`` covers the same physical area on every grid. Rebuilding the same plates on a finer
grid therefore measures how well the training grid represented the physics (the "transfer check"). At
``oversample = 2`` the grid's Nyquist frequency equals ``1 / pitch``, so the light that sharp pixel edges diffract
beyond it is aliased back into the band; plates trained there typically lose ~2x in accuracy on a converged
grid (numbers in ``owc/compile.py``, "Grid refinement"). Every run reports this check (``owc.runner``,
``RunConfig.check_oversample``), and ``python -m owc.transfer RUN_DIR --oversample 4 8`` repeats it for finished
runs.

State format
------------
``system.pt`` in a run directory (written by ``owc.runner``): ``{"format": 1, "state": {name: CPU tensor},
"class": type name, "arch": cfg.arch, "boxes": [(r0, c0, m, n), ...] | None, "M": M, "N": N}`` where ``state`` is
``system.state_dict()``. A system is rebuilt as a *skeleton* from the configuration (``build_skeleton``) followed
by ``load_state_dict(state)`` (strict), so everything that affects the forward model must be a parameter or a
persistent buffer (the compiler's checkpoints rely on the same rule):

* architectures A, B, D: ``owc.archs.build_system`` (B needs W: its SVD sets the Sigma mask; the loaded
  ``mask_amp`` is authoritative);
* architecture C (``LowRankResidualSystem``): the inner system from ``owc.archs.build_system("C", ...)`` (its
  inner architecture; W only for an inner B) wrapped with the stored residual and optical gain;
* tiled results (``TiledSystem``): one skeleton per tile box (``owc.tiling.split_tiles``; a pruned tiled compile
  has fewer tiles) with the stored per-tile gains.

Changing ``optics.oversample`` (or ``pad_factor``) leaves every state tensor's shape unchanged (phases are
``(K, P, P)`` in plate pixels; masks, residuals and gains are per spot / per output), so the same state loads
on any grid. Other optics fields (pitch, gaps, P, K) must not change: that would be a different device. The
exception is architecture D, whose lenses are DFTs of the grid (focal length ``n dx^2 / lambda``): there a regrid
changes the device, so ``regrid`` refuses it and the runner skips its check (``grid_dependent``).

Transfer metrics (``transfer_metrics``) are ``owc.compile.evaluate`` of the regridded system against W with the
run's gain mode (detector gains are refitted on the fine grid, as a physical device would be calibrated) on the
compiler's evaluation set (``X_eval[:eval_samples]`` or the same Gaussian probes), quantised plates, no
continuous-phase pass. For architecture C ``evaluate`` refits one global gain on the hybrid output, which also
scales the digital residual (a second-order difference from ``compile_lowrank``'s optical-gain-only refit).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from .config import OpticsConfig, RunConfig, from_dict

__all__ = [
    "SYSTEM_FILE",
    "system_state",
    "save_system",
    "load_system_file",
    "grid_dependent",
    "final_oversample",
    "resolve_check_oversample",
    "tile_boxes",
    "build_skeleton",
    "rebuild",
    "regrid",
    "transfer_metrics",
    "RunHandle",
    "load_run",
]

SYSTEM_FILE = "system.pt"
FORMAT = 1
#: largest check grid (samples per side) the automatic check uses: one n = 8192 complex64 field is 512 MB, and
#: an effective-matrix extraction there takes minutes at P = 1024. Larger checks must be requested explicitly.
AUTO_CHECK_MAX_N = 8192
PathLike = Union[str, Path]
LogFn = Callable[..., Any]


# ------------------------------------------------------------------------------------------------
# state
# ------------------------------------------------------------------------------------------------

def system_state(system: nn.Module) -> Dict[str, Tensor]:
    """``system.state_dict()`` as detached CPU copies."""
    return {k: v.detach().to("cpu").clone() for k, v in system.state_dict().items()}


def save_system(system: nn.Module, path: PathLike, cfg: Optional[RunConfig] = None,
                boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None) -> Dict[str, Any]:
    """Write ``system.pt`` (module docstring); returns the blob without the tensors (for logs)."""
    path = Path(path)
    if boxes is None and hasattr(system, "boxes"):
        boxes = [tuple(int(v) for v in b) for b in system.boxes]
    blob = {"format": FORMAT, "state": system_state(system), "class": type(system).__name__,
            "arch": None if cfg is None else cfg.arch, "boxes": None if boxes is None else [list(b) for b in boxes],
            "M": int(getattr(system, "M", 0) or 0), "N": int(getattr(system, "N", 0) or 0)}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(blob, str(tmp))
    tmp.replace(path)
    return {k: v for k, v in blob.items() if k != "state"}


def load_system_file(path: PathLike) -> Dict[str, Any]:
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or int(blob.get("format", -1)) != FORMAT or "state" not in blob:
        raise ValueError(f"{path}: not a system state file (format {FORMAT})")
    return blob


# ------------------------------------------------------------------------------------------------
# grids
# ------------------------------------------------------------------------------------------------

def grid_dependent(obj: Union[RunConfig, nn.Module]) -> bool:
    """True when the physical optics change with the field grid, so a regrid is a different device.

    Architecture D (``owc.archs.fourier``) realises its lenses as centred DFTs of the grid: focal length
    ``f = n dx^2 / lambda = d_unit * pad_factor / oversample``. Neither the transfer check nor the compiler's grid
    refinement applies to it (systems flag this with ``grid_dependent_optics``; configs by architecture,
    including architecture C with an inner D).
    """
    if isinstance(obj, RunConfig):
        from .archs import canonical_arch

        a = canonical_arch(obj.arch)
        if a == "C":
            a = canonical_arch(str((obj.arch_params or {}).get("inner_arch", "A")))
        return a == "D"
    return any(bool(getattr(m, "grid_dependent_optics", False)) for m in obj.modules())


def final_oversample(cfg: RunConfig) -> int:
    """Oversample of the grid the finished compile lives on (the refinement grid when a refinement ran)."""
    c, o = cfg.compile, cfg.optics
    k = int(getattr(c, "refine_oversample", 0) or 0)
    if k > 0 and int(getattr(c, "refine_steps", 0) or 0) > 0 and k != int(o.oversample) and not grid_dependent(cfg):
        return k
    return int(o.oversample)


def resolve_check_oversample(cfg: RunConfig) -> int:
    """Oversample of the transfer check for ``cfg`` (0 = no check).

    ``check_oversample = None`` (auto): 4 when the final compile grid is coarser than 4 and the check grid has at
    most ``AUTO_CHECK_MAX_N`` samples per side, else 0; ``0``: off; ``k``: ``k`` unless it equals the final grid.
    Always 0 for grid-dependent optics (``grid_dependent``: architecture D).
    """
    if grid_dependent(cfg):
        return 0
    want = getattr(cfg, "check_oversample", None)
    fin = final_oversample(cfg)
    o = cfg.optics
    if want is None:
        if fin >= 4:
            return 0
        n = int(o.P) * 4 * int(o.pad_factor)
        return 4 if n <= AUTO_CHECK_MAX_N else 0
    k = int(want)
    return 0 if (k <= 0 or k == fin) else k


def tile_boxes(cfg: RunConfig, M: int, N: int, n_tiles: Optional[int] = None) -> Optional[List[Tuple[int, int, int, int]]]:
    """Tile boxes of a tiled run (``None`` if untiled); the first ``n_tiles`` if a pruned compile stopped early."""
    if not cfg.tile:
        return None
    from .tiling import split_tiles

    boxes = [tuple(int(v) for v in b) for b in split_tiles(int(M), int(N), cfg.tile)]
    return boxes if n_tiles is None else boxes[:int(n_tiles)]


# ------------------------------------------------------------------------------------------------
# skeletons
# ------------------------------------------------------------------------------------------------

def _sub(state: Dict[str, Tensor], prefix: str) -> Dict[str, Tensor]:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def _is_lowrank_state(state: Dict[str, Tensor]) -> bool:
    return "residual" in state and "optical_gain" in state and "out_scale" in state


def _single(arch: str, optics: OpticsConfig, M: int, N: int, state: Dict[str, Tensor], W: Optional[Tensor],
            arch_params: Optional[dict], device: Any) -> nn.Module:
    from .archs import LowRankResidualSystem, build_system, canonical_arch

    a = canonical_arch(arch)
    params = dict(arch_params or {})
    if a == "C" or _is_lowrank_state(state):
        inner_arch = canonical_arch(params.get("inner_arch", "A"))
        inner = None
        if _sub(state, "optical."):
            # the inner system of architecture C (W only matters for an inner B: its Sigma mask)
            W_in = W if inner_arch == "B" else None
            inner = build_system("C", optics, M, N, W=W_in, arch_params=params, device=device)
        g = state["optical_gain"].to(torch.float64)
        return LowRankResidualSystem(optics, N, M, inner, state["residual"], g if g.dim() else float(g),
                                     rank=int(params.get("rank", 64)),
                                     residual_bits=int(params.get("residual_bits", 4)),
                                     residual_method=str(params.get("residual_method", "rtn")),
                                     residual_mode=str(params.get("residual_mode", "lowrank")),
                                     inner_arch=inner_arch, device=device)
    return build_system(a, optics, M, N, W=W, arch_params=params or None, device=device)


def build_skeleton(cfg: RunConfig, M: int, N: int, state: Dict[str, Tensor], W: Optional[Tensor] = None,
                   device: Any = None, optics: Optional[OpticsConfig] = None,
                   boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None) -> nn.Module:
    """A system with the architecture / tiling of ``cfg`` (and ``optics``, default ``cfg.optics``) whose
    ``load_state_dict(state)`` reproduces the compiled device (module docstring)."""
    optics = optics or cfg.optics
    tiled = any(k.startswith("tiles.") for k in state)
    if not tiled:
        return _single(cfg.arch, optics, M, N, state, W, cfg.arch_params, device)
    from .tiling import TiledSystem

    n_tiles = len({k.split(".")[1] for k in state if k.startswith("tiles.")})
    if boxes is None:
        boxes = tile_boxes(cfg, M, N, n_tiles)
        if boxes is None:
            raise ValueError("a tiled system state needs cfg.tile or explicit boxes")
    boxes = [tuple(int(v) for v in b) for b in boxes][:n_tiles]
    systems, scales = [], []
    for i, (r0, c0, m, n) in enumerate(boxes):
        Wt = None if W is None else W[r0:r0 + m, c0:c0 + n]
        systems.append(_single(cfg.arch, optics, m, n, _sub(state, f"tiles.{i}."), Wt, cfg.arch_params, device))
        scales.append(state.get(f"scale_{i}", torch.ones(())).to(torch.float64))
    return TiledSystem(boxes, systems, scales, M, N, optics)


def _refresh_derived(system: nn.Module) -> None:
    """Recompute non-persistent tensors derived from loaded persistent ones (arch B's mask map)."""
    for mod in system.modules():
        fn = getattr(mod, "refresh_derived", None)
        if callable(fn):
            fn()


def rebuild(cfg: RunConfig, state: Dict[str, Tensor], M: int, N: int, W: Optional[Tensor] = None,
            device: Any = None, optics: Optional[OpticsConfig] = None,
            boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None) -> nn.Module:
    """Skeleton + strict ``load_state_dict``; plates left fabricated (``beta = 1``, or 0 for continuous plates)."""
    optics = optics or cfg.optics
    sysm = build_skeleton(cfg, M, N, state, W=W, device=device, optics=optics, boxes=boxes)
    sysm.load_state_dict(state, strict=True)
    _refresh_derived(sysm)
    if hasattr(sysm, "set_quant_beta"):
        sysm.set_quant_beta(1.0 if int(optics.levels) > 0 else 0.0)
    sysm.eval()
    return sysm


def regrid(system: nn.Module, cfg: RunConfig, M: int, N: int, oversample: int, W: Optional[Tensor] = None,
           device: Any = None, pad_factor: Optional[int] = None) -> nn.Module:
    """The same compiled plates on a field grid with ``oversample`` (and optionally ``pad_factor``).

    Raises ValueError for grid-dependent optics (``grid_dependent``: architecture D), where it would change the
    device rather than its discretisation."""
    if grid_dependent(system):
        raise ValueError(f"{type(system).__name__}: its optics depend on the field grid (lens f = n dx^2 / lambda); "
                         f"regridding would build a different device")
    o = dataclasses.replace(cfg.optics, oversample=int(oversample),
                            pad_factor=int(pad_factor) if pad_factor else cfg.optics.pad_factor)
    boxes = [tuple(int(v) for v in b) for b in system.boxes] if hasattr(system, "boxes") else None
    if device is None:
        p = next(iter(system.parameters()), None)
        device = p.device if p is not None else None
    return rebuild(cfg, system_state(system), M, N, W=W, device=device, optics=o, boxes=boxes)


# ------------------------------------------------------------------------------------------------
# transfer check
# ------------------------------------------------------------------------------------------------

def transfer_metrics(system: nn.Module, cfg: RunConfig, W: Tensor, X_eval: Optional[Tensor] = None,
                     oversample: int = 4, device: Any = None, eta_samples: int = 256,
                     log: Optional[LogFn] = None) -> Dict[str, Any]:
    """Errors of ``system``'s plates on the ``oversample`` grid (module docstring). Returns ``{"oversample", "n",
    "matrix_err", "act_err", "eta", "eta_signal", "eta_plane", "imag_frac", "scale", "act_scale",
    "gaussian_eval", "seconds", "gpu_peak_gb"}``."""
    from .compile import _S_EVAL, evaluate, stream_seed

    t0 = time.perf_counter()
    M, N = int(W.shape[0]), int(W.shape[1])
    fine = regrid(system, cfg, M, N, oversample, W=W, device=device)
    dev = next(iter(fine.parameters())).device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    c = cfg.compile
    X = None if X_eval is None else X_eval[:max(1, int(c.eval_samples))]
    m = evaluate(fine, W, X, gain=c.gain, n_probe=int(c.eval_samples), probe_seed=stream_seed(int(c.seed), _S_EVAL),
                 eta_samples=int(eta_samples), chunk=int(c.probe_chunk), cont=False)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    out: Dict[str, Any] = {"oversample": int(oversample), "n": int(cfg.optics.P) * int(oversample)
                           * int(cfg.optics.pad_factor)}
    for k in ("matrix_err", "act_err", "eta", "eta_signal", "eta_plane", "imag_frac", "gaussian_eval",
              "matrix_err_signed", "common_mode"):
        if k in m:
            out[k] = m[k]
    for k in ("scale", "act_scale"):
        v = m.get(k)
        out[k] = (float(v) if not isinstance(v, Tensor) else [float(x) for x in v.reshape(-1).tolist()])
    out["seconds"] = time.perf_counter() - t0
    out["gpu_peak_gb"] = (torch.cuda.max_memory_allocated(dev) / 2 ** 30) if dev.type == "cuda" else None
    del fine
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if log is not None:
        log(f"transfer: oversample {oversample} (n = {out['n']}): matrix_err {out['matrix_err']:.4g}, act_err "
            f"{out['act_err']:.4g}, eta {out.get('eta', float('nan')):.3g} ({out['seconds']:.1f} s)")
    return out


# ------------------------------------------------------------------------------------------------
# run directories
# ------------------------------------------------------------------------------------------------

@dataclass
class RunHandle:
    """A finished run directory: configuration, metrics, layout, matrix bundle and the rebuilt system."""

    run_dir: Path
    cfg: RunConfig
    metrics: Dict[str, Any]
    layout: Dict[str, Any]
    M: int
    N: int
    bundle: Any = None
    system: Optional[nn.Module] = None
    info: Dict[str, Any] = field(default_factory=dict)


def _read_json(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def load_run(run_dir: PathLike, device: Any = None, with_system: bool = True, with_matrix: bool = True,
             log: Optional[LogFn] = None) -> RunHandle:
    """Load a run directory (DESIGN.md section 5 layout plus ``system.pt``).

    The matrix bundle comes from ``owc.matrices.load_matrix(cfg.matrix)`` (needed for arch B's Sigma mask and for
    evaluations). The system is rebuilt from ``system.pt``; runs written before it existed fall back to
    ``phases.npy`` for single-system architectures A, B and D.
    """
    from .runner import load_yaml

    run_dir = Path(run_dir)
    cfg = from_dict(load_yaml(run_dir / "config.yaml"))
    metrics = _read_json(run_dir / "metrics.json")
    layout = _read_json(run_dir / "layout.json")
    bundle = None
    M, N = int(metrics.get("m") or 0), int(metrics.get("n") or 0)
    if with_matrix:
        from .matrices import load_matrix

        bundle = load_matrix(cfg.matrix, device=device)
        M, N = int(bundle.W.shape[0]), int(bundle.W.shape[1])
    h = RunHandle(run_dir=run_dir, cfg=cfg, metrics=metrics, layout=layout, M=M, N=N, bundle=bundle)
    if not with_system:
        return h
    if M <= 0 or N <= 0:
        raise ValueError(f"{run_dir}: matrix shape unknown (no metrics.json m/n and with_matrix=False)")
    W = None if bundle is None else bundle.W
    sp = run_dir / SYSTEM_FILE
    o = cfg.optics
    fin = int(metrics.get("oversample_final") or final_oversample(cfg))
    optics = dataclasses.replace(o, oversample=fin) if fin != int(o.oversample) else o
    if sp.exists():
        blob = load_system_file(sp)
        boxes = blob.get("boxes")
        h.system = rebuild(cfg, blob["state"], M, N, W=W, device=device, optics=optics,
                           boxes=None if boxes is None else [tuple(b) for b in boxes])
        h.info["source"] = SYSTEM_FILE
    else:
        h.system = _from_phases(run_dir, cfg, M, N, W, device, optics)
        h.info["source"] = "phases.npy"
    if log is not None:
        log(f"load_run: {run_dir} -> {type(h.system).__name__} ({h.info['source']}, oversample {fin})")
    return h


def _from_phases(run_dir: Path, cfg: RunConfig, M: int, N: int, W: Optional[Tensor], device: Any,
                 optics: OpticsConfig) -> nn.Module:
    """Fallback for run dirs without system.pt: single-system A / B / D from phases.npy."""
    import numpy as np

    from .archs import build_system, canonical_arch

    if cfg.tile or canonical_arch(cfg.arch) == "C":
        raise FileNotFoundError(f"{run_dir}: no {SYSTEM_FILE}; tiled and arch-C runs need it to be rebuilt")
    sysm = build_system(cfg.arch, optics, M, N, W=W, arch_params=dict(cfg.arch_params) or None, device=device)
    ph = np.load(run_dir / "phases.npy")
    i = 0
    with torch.no_grad():
        for st in sysm.plate_stacks():
            k = int(st.phases.shape[0])
            st.phases.copy_(torch.from_numpy(ph[i:i + k]).to(st.phases))
            i += k
    if i != ph.shape[0]:
        raise ValueError(f"{run_dir}: phases.npy has {ph.shape[0]} plates, the system has {i}")
    sysm.set_quant_beta(1.0 if int(optics.levels) > 0 else 0.0)
    return sysm.eval()


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m owc.transfer",
                                 description="Evaluate finished runs' plates on finer field grids (transfer check).")
    ap.add_argument("runs", nargs="+", help="run directories (runs/<sweep>/<hash>)")
    ap.add_argument("--oversample", type=int, nargs="+", default=[4], help="check grids (default: 4)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--eta-samples", type=int, default=256)
    ap.add_argument("--json", default=None, help="also write the results to this JSON file")
    args = ap.parse_args(argv)
    from .utils import get_device

    dev = get_device(args.device)
    results = []
    for rd in args.runs:
        h = load_run(rd, device=dev, log=print)
        W = h.bundle.W.to(dev)
        X = None if h.bundle.X_eval is None else h.bundle.X_eval.to(dev)
        rec = {"run_dir": str(rd), "reported": {k: h.metrics.get(k) for k in ("matrix_err", "act_err", "err",
                                                                             "metric", "int4_rtn_fro",
                                                                             "int4_rtn_act")},
               "oversample_final": int(h.metrics.get("oversample_final") or final_oversample(h.cfg)), "checks": []}
        for k in args.oversample:
            rec["checks"].append(transfer_metrics(h.system, h.cfg, W, X, oversample=k, device=dev,
                                                  eta_samples=args.eta_samples, log=print))
        results.append(rec)
        del h
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
