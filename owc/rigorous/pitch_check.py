"""Pixel-pitch validity of the scalar thin-element plate model (plan section 8.3).

    python -m owc.rigorous.pitch_check [--runs runs/pitch ...] [--quick] [--pitches 4 2 1 0.5]
                                       [--material fused_silica] [--out reports/rigorous_pitch.md]

Question: what is the smallest pixel pitch (4 lambda down to lambda/2 at 940 nm) at which plates compiled
with the scalar thin-element (TEA) model still meet G1 when their *rigorous* optical response is used?

Per pitch:

1. **System.** A compiled run directory for that pitch (``--runs``: run dirs or parents of run dirs, e.g. the
   ``configs/pitch.yaml`` sweep), else a small system compiled on the fly with ``owc.compile`` (``--quick``:
   a 32 x 32 block of SmolLM2-135M layer-15 q_proj, falling back to a 32 x 32 Gaussian matrix when the model
   is not available), else random-phase plates (``--random-ok``; clearly labelled, no G1 verdict).
   G1 threshold: the run's INT4-RTN baseline (``metrics.json``), else INT4-RTN (g128) of the compiled matrix
   in the objective's metric.
2. **RCWA spot checks** (``owc.rigorous.rcwa``): cells cut from 3-5 plates (the quantised level maps), made
   periodic, both polarisations, plus converged 1-D multilevel gratings (TE/TM) and a Fourier-order
   convergence check. Cells are ``n x n`` pixels with ``n`` chosen so that the period stays <= 16 lambda
   (8 x 8 at lambda/2, 4 x 4 at lambda to 4 lambda, 2 x 2 at 8 lambda, 1-D gratings only beyond; RCWA cost
   grows like (period / lambda)^6 and the 1-D convergence data need M ~ period / lambda harmonics for ~1 %
   accuracy). This deviates from "8 x 8 to 16 x 16 patches" above lambda/2, deliberately: a converged 4 x 4
   cell is worth more than an unconverged 8 x 8 one (8 x 8 at 4 lambda would need M >= 32, a 8450-square
   eigenproblem per slice).
3. **Models** (``owc.rigorous.plate_model``): in-band TEA-vs-RCWA discrepancy ``D`` (at the output face and
   at the best reference plane), the requested per-level slab transmission + fitted coupling kernel
   (cross-validated), and the multislice (split-step) model of the etched staircase.
4. **Injection.** The multislice plate model is put into the compiled system through ``DeviceDraw.plate_fn``
   (all plates, ideal device otherwise) and the matrix error is re-evaluated with the scale refitted
   (``owc.compile.evaluate``). A thick plate contains the propagation through its own relief (thickness H),
   so the physical gaps are ``d_k - H`` between plates and ``d_0 - (H - z)``, ``d_K - z`` at the ends, where
   ``z`` (the depth of the effective thin-element plane below the relief top) is a one-parameter assembly
   calibration chosen by a scan. The model's own residual against RCWA (``D_ms``) is then added as a static
   random complex perturbation of the same in-band size (white per pixel), which is how a deterministic but
   design-uncorrelated error acts on the matrix; ``meets G1`` requires both errors <= the threshold.

``--quick`` (3 cells and 4 gratings per pitch, systems P = 64, K = 3, 800 compile steps) takes 3.3 minutes
for the four plan pitches on the RX 7900 XTX workstation (6.9 minutes with 16 and 8 lambda added; most of it
RCWA on the GPU); the full mode (5 plates x 2 cells, M = 16 at 4 lambda, K = 4, 2000 steps, 3 residual draws)
is estimated at 20-40 minutes. With ``--runs`` the multislice model is applied to G1-size plates
(P = 576, measured): 23 s per plate at 4 lambda, 4.6 s at 2 lambda, 0.4 s at lambda/2, 1.3 GB GPU peak.
Writes ``reports/rigorous_pitch.md`` and ``.json`` (``--out``); ``--rerender JSON`` rebuilds the markdown.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from owc.config import CompileConfig, MatrixSpec, OpticsConfig, from_dict
from owc.metrics import act_rel_error, matrix_rel_error
from owc.propagate import band_limit_frequency
from owc.system import DeviceDraw, OpticalSystem
from owc.utils import REPO_ROOT, get_device

from .plate_model import (MultisliceModel, OrderSample, PixelModel, best_reference_plane, cross_validate,
                          fit_pixel_model, pooled_error, relief_height_wl, rigorous_draw, samples_from_result,
                          tea_discrepancy)
from .rcwa import get_material, solve_grating_1d, solve_relief

__all__ = ["PITCHES", "default_cell", "grating_orders", "Settings", "Source", "find_runs", "load_run",
           "compile_source", "random_source", "check_pitch", "write_report", "main"]

PITCHES = (4.0, 2.0, 1.0, 0.5)
#: relative in-band change of the RCWA amplitudes (orders M -> M + conv_extra) above which a row is flagged
CONV_WARN = 0.05
LogFn = Callable[[str], None]


# ------------------------------------------------------------------------------------------------
# settings
# ------------------------------------------------------------------------------------------------

def default_cell(pitch_wl: float, quick: bool = False) -> Tuple[int, int]:
    """(cell side in pixels, Fourier orders M per axis) for RCWA cells at ``pitch_wl``.

    From the 1-D convergence study (random 16-level fused-silica gratings, in-band orders vs M = 64-96):
    period 4 lambda needs M ~ 10 (0.3-1 %), 8 lambda M ~ 12-16 (0.6 %), 16 lambda M ~ 16 (1 %; M = 12: 3 %).
    The period is capped at 16 lambda (2 x 2 cells up to 8 lambda); beyond that ``(0, 0)``: no 2-D cells, the
    comparison uses converged 1-D gratings only.
    """
    p = float(pitch_wl)
    if p <= 0.75:
        return 8, 10
    if p <= 1.5:
        return 4, 10
    if p <= 3.0:
        return 4, 12
    if p <= 4.0:
        return 4, (12 if quick else 16)
    if p <= 8.0:
        return 2, 16
    return 0, 0


def grating_orders(pitch_wl: float, n_px: int) -> int:
    """Converged orders for a 1-D grating of ``n_px`` pixels: ``max(32, ceil(1.5 n_px p / lambda))``."""
    return int(max(32, math.ceil(1.5 * n_px * float(pitch_wl))))


@dataclass
class Settings:
    pitches: Tuple[float, ...] = PITCHES
    material: str = "fused_silica"
    incidence: str = "substrate"
    pol: str = "x"                       # illumination polarisation used for the injected model
    n_plates: int = 3                    # plates spot-checked per pitch (<= K)
    cells_per_plate: int = 1
    cell_px: Optional[int] = None        # None: default_cell
    orders: Optional[int] = None         # None: default_cell
    conv_extra: int = 2                  # convergence check: one cell re-solved with orders + conv_extra
    n_gratings: int = 4                  # 1-D gratings per pitch
    grating_px: int = 16
    dx_wl: float = 1.0 / 16.0            # multislice fine sampling (wavelengths)
    kernel_radius: int = 2               # tau + kernel model: tap radius in samples (os = 2: +-1 pixel)
    residual_reps: int = 1
    z_grid: int = 3                      # calibration plane scan points in [0, H]
    seed: int = 0
    quick: bool = True
    # on-the-fly compile
    matrix: MatrixSpec = field(default_factory=lambda: MatrixSpec(
        source="smollm2", name="q_proj", layer=15, block=[0, 0, 32, 32], n_act_train=4096, n_act_eval=1024))
    P: int = 64
    K: int = 3
    levels: int = 16
    steps: int = 800
    random_ok: bool = False

    @classmethod
    def quick_settings(cls, **kw: Any) -> "Settings":
        return cls(**kw)

    @classmethod
    def full_settings(cls, **kw: Any) -> "Settings":
        base = dict(n_plates=5, cells_per_plate=2, conv_extra=4, n_gratings=8, residual_reps=3, z_grid=5,
                    quick=False, K=4, steps=2000)
        base.update(kw)
        return cls(**base)


# ------------------------------------------------------------------------------------------------
# system sources
# ------------------------------------------------------------------------------------------------

@dataclass
class Source:
    """A compiled (or random) optical system at one pitch, with its target and G1 threshold."""

    kind: str                            # "run" | "compiled" | "random"
    label: str
    pitch_wl: float
    system: nn.Module
    W: Optional[Tensor]
    X_eval: Optional[Tensor]
    metric: str                          # "fro" | "act"
    gain: Any
    threshold: Optional[float]
    threshold_source: str
    info: Dict[str, Any] = field(default_factory=dict)


def _stacks(system: nn.Module) -> list:
    if hasattr(system, "plate_stacks"):
        return list(system.plate_stacks())
    return [system.stack]


def find_runs(paths: Sequence[Union[str, Path]]) -> List[Path]:
    """Run directories (containing ``config.yaml`` and ``phases.npy``) at or below the given paths."""
    out: List[Path] = []
    for p in paths:
        p = Path(p)
        if not p.is_absolute() and not p.exists():
            p = REPO_ROOT / p
        if (p / "config.yaml").exists() and (p / "phases.npy").exists():
            out.append(p)
            continue
        if p.is_dir():
            out += sorted(c.parent for c in p.rglob("phases.npy") if (c.parent / "config.yaml").exists())
    seen, uniq = set(), []
    for r in out:
        if r.resolve() not in seen:
            seen.add(r.resolve())
            uniq.append(r)
    return uniq


def _rtn_threshold(W: Tensor, X_eval: Optional[Tensor], metric: str) -> float:
    from owc.baselines import quantize_rtn

    Wq = quantize_rtn(W, 4, 128)
    if metric == "act" and X_eval is not None:
        return float(act_rel_error(Wq, W, X_eval, fit_scale=False)[0])
    return float(matrix_rel_error(Wq, W, fit_scale=False)[0])


def load_run(run_dir: Union[str, Path], device: torch.device, log: LogFn = print) -> Source:
    """Rebuild a compiled system from a run directory (DESIGN.md section 5 layout)."""
    from owc.matrices import load_matrix
    from owc.runner import load_yaml

    run_dir = Path(run_dir)
    cfg = from_dict(load_yaml(run_dir / "config.yaml"))
    if cfg.tile:
        raise ValueError(f"{run_dir}: tiled runs are not supported by the pitch check")
    metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    bundle = load_matrix(cfg.matrix)
    W = bundle.W.to(torch.float32)
    M, N = int(W.shape[0]), int(W.shape[1])
    try:
        from owc.compile import build_system
        system = build_system(cfg.arch, cfg.optics, M, N, W=W, arch_params=cfg.arch_params, device=device)
    except ImportError:
        if cfg.arch != "A":
            raise
        system = OpticalSystem(cfg.optics, N, M, device=device)
    phases = np.load(run_dir / "phases.npy")
    i = 0
    with torch.no_grad():
        for st in _stacks(system):
            k = int(st.phases.shape[0])
            st.phases.copy_(torch.from_numpy(phases[i:i + k]).to(st.phases))
            i += k
    if i != phases.shape[0]:
        raise ValueError(f"{run_dir}: phases.npy has {phases.shape[0]} plates, the system has {i}")
    if hasattr(system, "set_quant_beta"):
        system.set_quant_beta(1.0)
    X_eval = bundle.X_eval
    metric = str(metrics.get("metric") or ("act" if cfg.compile.objective == "activation" and X_eval is not None
                                            else "fro"))
    thr = metrics.get(f"int4_rtn_{metric}")
    src_thr = "run metrics.json (int4_rtn_%s)" % metric
    if thr is None:
        thr = _rtn_threshold(W, X_eval, metric)
        src_thr = "INT4-RTN g128 of the run's matrix (recomputed)"
    info: Dict[str, Any] = {"run_dir": str(run_dir), "arch": cfg.arch, "matrix": dataclasses.asdict(cfg.matrix),
                            "reported_err": metrics.get("err"), "optics": dataclasses.asdict(cfg.optics)}
    c_path = run_dir / "C_opt.npy"
    if c_path.exists() and hasattr(system, "effective_matrix"):
        try:
            C_run = torch.from_numpy(np.load(c_path))
            C_now = system.effective_matrix(complex=True).detach().cpu().to(C_run.dtype)
            info["C_opt_rel_diff"] = float((C_now - C_run).abs().norm() / C_run.abs().norm().clamp_min(1e-30))
        except Exception as e:  # pragma: no cover - diagnostic only
            info["C_opt_rel_diff"] = f"failed: {e!r}"
    return Source("run", f"run {run_dir.name}", float(cfg.optics.pitch_wl), system, W, X_eval, metric,
                  cfg.compile.gain, float(thr), src_thr, info)


def _load_small_matrix(spec: MatrixSpec, log: LogFn) -> Tuple[Any, str]:
    from owc.matrices import load_matrix

    try:
        b = load_matrix(spec)
        return b, f"{spec.source} {spec.name} L{spec.layer} block {spec.block}"
    except Exception as e:
        log(f"pitch_check: cannot load {spec.source} matrix ({type(e).__name__}: {e}); using a Gaussian 32 x 32")
        spec2 = MatrixSpec(source="synthetic", kind="gaussian", m=32, n=32, seed=spec.seed)
        return load_matrix(spec2), "synthetic gaussian 32 x 32 (fallback)"


def compile_source(pitch_wl: float, st: Settings, device: torch.device, log: LogFn = print) -> Optional[Source]:
    """Compile a small system at ``pitch_wl`` with ``owc.compile`` (None if the compiler is unavailable)."""
    try:
        from owc.compile import compile_matrix
    except Exception as e:
        log(f"pitch_check: owc.compile unavailable ({type(e).__name__}: {e})")
        return None
    bundle, mlabel = _load_small_matrix(st.matrix, log)
    W = bundle.W.to(torch.float32)
    X_train, X_eval = bundle.X_train, bundle.X_eval
    optics = OpticsConfig(P=st.P, K=st.K, pitch_wl=float(pitch_wl), levels=st.levels, oversample=2,
                          pad_factor=2, d_rel=1.0)
    objective = "activation" if X_train is not None else "matrix"
    ccfg = CompileConfig(objective=objective, steps=st.steps, batch=32, lr=0.05, eval_every=st.steps,
                         prune=False, seed=st.seed, eval_samples=1024, checkpoint_every=10 ** 9)
    t0 = time.perf_counter()
    res = compile_matrix(W, optics, ccfg, X_train=X_train, X_eval=X_eval, device=device, log=None)
    metric = "act" if X_eval is not None else "fro"
    thr = _rtn_threshold(W, X_eval, metric)
    info = {"matrix": mlabel, "objective": objective, "compile_s": time.perf_counter() - t0,
            "optics": dataclasses.asdict(optics), "steps": st.steps}
    return Source("compiled", f"compiled on the fly ({mlabel}, P={st.P}, K={st.K}, {st.steps} steps)",
                  float(pitch_wl), res.system, W, X_eval, metric, "global", thr,
                  "INT4-RTN g128 of the compiled matrix", info)


def random_source(pitch_wl: float, st: Settings, device: torch.device) -> Source:
    """Random-phase plates (no compile): only the matrix perturbation is meaningful."""
    optics = OpticsConfig(P=st.P, K=st.K, pitch_wl=float(pitch_wl), levels=st.levels, oversample=2,
                          pad_factor=2, d_rel=1.0)
    g = torch.Generator().manual_seed(st.seed)
    system = OpticalSystem(optics, 32, 32, device=device, generator=g)
    return Source("random", "RANDOM-PHASE PLATES (not compiled; no G1 verdict)", float(pitch_wl), system, None,
                  None, "fro", "global", None, "n/a", {"optics": dataclasses.asdict(optics)})


# ------------------------------------------------------------------------------------------------
# evaluation helpers
# ------------------------------------------------------------------------------------------------

def evaluate_error(src: Source, draw: Optional[DeviceDraw]) -> Optional[float]:
    """Matrix (``fro``) or activation (``act``) error with the scale refitted, ``owc.compile.evaluate``."""
    if src.W is None:
        return None
    try:
        from owc.compile import evaluate
        m = evaluate(src.system, src.W, src.X_eval, gain=src.gain, draw=draw, cont=False, eta_samples=8)
        return float(m["act_err"] if src.metric == "act" else m["matrix_err"])
    except ImportError:
        W_opt = src.system.effective_matrix(draw)
        W_t = src.system.target_lift(src.W.to(W_opt.device, W_opt.dtype))
        if src.metric == "act" and src.X_eval is not None:
            Z = src.system.lift(src.X_eval.to(W_opt.device, W_opt.dtype))
            return float(act_rel_error(W_opt, W_t, Z)[0])
        return float(matrix_rel_error(W_opt, W_t)[0])


@torch.no_grad()
def matrix_perturbation(src: Source, draw: DeviceDraw, W0: Tensor) -> float:
    """``min_s ||s W_opt(draw) - W_opt|| / ||W_opt||``: how much the plate model changes the optical matrix."""
    W1 = src.system.effective_matrix(draw)
    return float(matrix_rel_error(W1, W0)[0])


def _band(stack: nn.Module) -> float:
    """System pass band (1/lambda) for the light leaving the plates: min over the gaps after each plate of the
    band limit ``u_lim`` (``owc.propagate.band_limit_frequency``), capped at the evanescent cut 1/lambda."""
    cfg = stack.cfg
    wl = float(cfg.wavelength)
    if not cfg.band_limit:
        return 1.0
    gaps = [g for g in stack.gaps[1:] if g > 0] or [g for g in stack.gaps if g > 0]
    if not gaps:
        return 1.0
    return min(1.0, min(band_limit_frequency(cfg.n, cfg.dx, g, wl) for g in gaps) * wl)


# ------------------------------------------------------------------------------------------------
# per-pitch analysis
# ------------------------------------------------------------------------------------------------

def _plate_levels(stack: nn.Module, levels: int) -> np.ndarray:
    lv = stack.quantized_levels().detach().cpu().numpy().astype(np.int64)
    if int(stack.levels) <= 0:                                # continuous plates: report on a 16-level grid
        lv = np.round(lv / 256.0 * levels).astype(np.int64) % levels
    return lv


def spot_check(levels_kpp: np.ndarray, pitch_wl: float, st: Settings, f_band: float, levels: int,
               log: LogFn) -> Tuple[List[OrderSample], List[dict]]:
    """RCWA cells cut from the plates (both polarisations)."""
    n_def, M_def = default_cell(pitch_wl, st.quick)
    n_px = int(st.cell_px or n_def)
    M = int(st.orders or M_def)
    K, P, _ = levels_kpp.shape
    rng = np.random.default_rng(st.seed + int(round(1000 * pitch_wl)))
    plates = sorted(set(np.linspace(0, K - 1, min(st.n_plates, K)).round().astype(int).tolist()))
    samples: List[OrderSample] = []
    recs: List[dict] = []
    for k in plates:
        for c in range(st.cells_per_plate):
            r0, c0 = (int(v) for v in rng.integers(0, P - n_px + 1, size=2))
            cell = levels_kpp[k, r0:r0 + n_px, c0:c0 + n_px]
            res = solve_relief(cell, pitch_wl, levels, st.material, M, incidence=st.incidence)
            tag = f"plate{k}@({r0},{c0})"
            samples += samples_from_result(res, f_band, tag=tag, group=tag)
            recs.append({"tag": tag, "plate": k, "r0": r0, "c0": c0, "n_px": n_px, "orders": M,
                         "T": res.T, "R": res.R, "T_cross": res.T_cross,
                         "energy_error": max(res.energy_error("x"), res.energy_error("y")),
                         "seconds": res.timing["seconds"], "method": res.method, "level_map": cell.tolist()})
            log(f"  rcwa {tag} {n_px}x{n_px} M={M}: {res.timing['seconds']:.1f} s ({res.method}), "
                f"T={res.T['x']:.3f} R={res.R['x']:.3f} Tx={res.T_cross['x']:.4f} "
                f"|R+T-1|={recs[-1]['energy_error']:.1e}")
    return samples, recs


def convergence(cell: np.ndarray, pitch_wl: float, st: Settings, M: int, f_band: float, levels: int) -> dict:
    """In-band change of the normalised amplitudes when the orders go from M to M + conv_extra."""
    r1 = solve_relief(cell, pitch_wl, levels, st.material, M, incidence=st.incidence)
    r2 = solve_relief(cell, pitch_wl, levels, st.material, M + st.conv_extra, incidence=st.incidence)
    s1 = samples_from_result(r1, f_band)
    s2 = samples_from_result(r2, f_band)
    num = den = 0.0
    for a, b in zip(s1, s2):
        d = b.My - a.My, b.Mx - a.Mx
        bb = b.amp[d[0]:d[0] + a.amp.shape[0], d[1]:d[1] + a.amp.shape[1]]
        num += float(np.sum(np.abs(a.amp - bb)[a.mask] ** 2))
        den += float(np.sum(np.abs(bb)[a.mask] ** 2))
    return {"orders": [M, M + st.conv_extra], "rel_change": math.sqrt(num / den) if den > 0 else float("nan"),
            "seconds": r1.timing["seconds"] + r2.timing["seconds"]}


def gratings_1d(pitch_wl: float, st: Settings, f_band: float, levels: int,
                log: LogFn) -> Tuple[List[OrderSample], List[OrderSample], dict]:
    """Converged 1-D random multilevel gratings: TM (x-pol) and TE (y-pol, transposed) samples."""
    rng = np.random.default_rng(10_000 + st.seed + int(round(1000 * pitch_wl)))
    M = grating_orders(pitch_wl, st.grating_px)
    tm, te = [], []
    pw: Dict[str, List[float]] = {"T": [], "R": [], "T_cross": [], "E": []}
    t0 = time.perf_counter()
    for i in range(st.n_gratings):
        seq = rng.integers(0, levels, size=st.grating_px)
        res = solve_grating_1d(seq, pitch_wl, levels, st.material, M, incidence=st.incidence)
        sx, sy = samples_from_result(res, f_band, tag=f"g{i}", group=f"g{i}")
        tm.append(sx)
        te.append(sy)
        for k in ("T", "R", "T_cross"):
            pw[k] += [res.__dict__[k]["x"], res.__dict__[k]["y"]]
        pw["E"].append(max(res.energy_error("x"), res.energy_error("y")))
    sec = time.perf_counter() - t0
    log(f"  1-D gratings: {st.n_gratings} x {st.grating_px} px, M={M}: {sec:.1f} s")
    return tm, te, {"orders": M, "n_px": st.grating_px, "n": st.n_gratings, "seconds": sec,
                    "T": float(np.mean(pw["T"])), "R": float(np.mean(pw["R"])),
                    "T_cross": float(np.mean(pw["T_cross"])), "energy_error_max": float(max(pw["E"]))}


def _white(shape: Tuple[int, int], os_: int, seed: int, device: torch.device, cdtype: torch.dtype) -> Tensor:
    """Complex white noise CN(0, 1) per pixel, upsampled (nearest) to ``os`` samples per pixel."""
    g = torch.Generator().manual_seed(int(seed))
    w = (torch.randn(shape, generator=g, dtype=torch.float64) + 1j * torch.randn(shape, generator=g,
                                                                                 dtype=torch.float64)) / math.sqrt(2)
    w = w.repeat_interleave(os_, 0).repeat_interleave(os_, 1)
    return w.to(device=device, dtype=cdtype)


def inject(src: Source, model: MultisliceModel, st: Settings, rho_ms: float, rho_tea: float,
           kernel_model: Optional[PixelModel], log: LogFn) -> dict:
    """Matrix error with the rigorous-corrected plates (module docstring, step 4).

    ``plate_model.rigorous_draw`` puts the multislice plates into the system with the thick-plate gap
    correction; the calibration plane ``z`` is scanned on ``st.z_grid`` points in [0, H] and the best one is
    kept (an assembly calibration). One multislice evaluation per plate is shared by all draws.
    """
    stacks = _stacks(src.system)
    os_ = int(stacks[0].cfg.oversample)
    H_wl = relief_height_wl(model.levels, model.material)
    cache: dict = {}
    out: Dict[str, Any] = {"relief_height_wl": H_wl}
    with torch.no_grad():
        W0 = src.system.effective_matrix()
        # apply the model once per plate (timed); every later draw reuses the cached transmissions
        t0 = time.perf_counter()
        d0 = rigorous_draw(src.system, model, z_cal_wl=0.0, pol=st.pol, cache=cache)
        for si, stk in enumerate(stacks):
            stk.prepare(d0.for_stack(si) if d0.stack_draws else d0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out["model_seconds"] = time.perf_counter() - t0
    out["err_scalar"] = evaluate_error(src, None)

    def draw(z: float, extra: Optional[Callable[[int, int, Tensor], Tensor]] = None) -> DeviceDraw:
        return rigorous_draw(src.system, model, z_cal_wl=z, pol=st.pol, extra=extra, cache=cache)

    scan = []
    for z in np.linspace(0.0, H_wl, max(1, int(st.z_grid))).tolist():
        scan.append({"z_wl": z, "err": evaluate_error(src, draw(z)),
                     "delta_W": matrix_perturbation(src, draw(z), W0)})
    out["z_scan"] = scan
    best = min(scan, key=lambda r: r["err"] if src.W is not None else r["delta_W"])
    zb = best["z_wl"]
    out["z_cal_wl"] = zb
    out["err_ms"] = best["err"]
    out["delta_W_ms"] = best["delta_W"]

    def noise(rho: float, rep: int) -> Callable[[int, int, Tensor], Tensor]:
        def ex(si: int, k: int, t: Tensor) -> Tensor:
            seed = 7919 * (rep + 1) + 104729 * si + k + st.seed
            return rho * _white((t.shape[-2] // os_, t.shape[-1] // os_), os_, seed, t.device, t.dtype)
        return ex

    reps = max(1, int(st.residual_reps))
    e_res = [evaluate_error(src, draw(zb, noise(rho_ms, r))) for r in range(reps)]
    d_res = [matrix_perturbation(src, draw(zb, noise(rho_ms, r)), W0) for r in range(reps)]
    out["rho_ms"] = rho_ms
    out["err_ms_res"] = None if e_res[0] is None else float(np.mean(e_res))
    out["err_ms_res_draws"] = e_res
    out["delta_W_ms_res"] = float(np.mean(d_res))
    tea = PixelModel.identity(model.levels, os_)
    e_tea = [evaluate_error(src, rigorous_draw(src.system, tea, extra=noise(rho_tea, r))) for r in range(reps)]
    out["rho_tea"] = rho_tea
    out["err_tea_noise"] = None if e_tea[0] is None else float(np.mean(e_tea))
    if kernel_model is not None:
        dk = rigorous_draw(src.system, kernel_model, pol=st.pol)
        out["err_kernel"] = evaluate_error(src, dk)
        out["delta_W_kernel"] = matrix_perturbation(src, dk, W0)
    thr = src.threshold
    if thr is not None and out["err_ms"] is not None:
        out["meets_g1_ms"] = bool(out["err_ms"] <= thr)
        out["meets_g1"] = bool(out["err_ms"] <= thr and out["err_ms_res"] <= thr)
        out["scalar_meets_g1"] = bool(out["err_scalar"] <= thr)
    else:
        out["meets_g1"] = None
    return out


def check_pitch(src: Source, st: Settings, log: LogFn = print) -> dict:
    """Full analysis at one pitch (spot checks, models, injection)."""
    p = float(src.pitch_wl)
    stacks = _stacks(src.system)
    cfg0 = stacks[0].cfg
    L = int(cfg0.levels) if int(cfg0.levels) > 0 else 16
    os_ = int(cfg0.oversample)
    f_band = _band(stacks[0])
    mat = get_material(st.material)
    log(f"pitch {p:g} lambda: {src.label}; band |f| <= {f_band:.3f}/lambda, L = {L}, material {mat.name}")
    t0 = time.perf_counter()
    lv = _plate_levels(stacks[0], L)
    n_def, _ = default_cell(p, st.quick)
    if int(st.cell_px or n_def) >= 2:
        samples, cells = spot_check(lv, p, st, f_band, L, log)
    else:
        samples, cells = [], []
        log(f"  no 2-D cells at pitch {p:g} lambda (period cap 16 lambda): 1-D gratings only")
    out: Dict[str, Any] = {"pitch_wl": p, "source": {"kind": src.kind, "label": src.label, "metric": src.metric,
                                                     "threshold": src.threshold,
                                                     "threshold_source": src.threshold_source, **src.info},
                           "f_band_wl": f_band, "levels": L, "cells": cells}
    if cells and st.conv_extra > 0:
        M = cells[0]["orders"]
        cv = convergence(np.asarray(cells[0]["level_map"]), p, st, M, f_band, L)
        out["convergence"] = cv
        log(f"  convergence M={M}->{M + st.conv_extra}: in-band change {cv['rel_change']:.4f} ({cv['seconds']:.0f} s)")
    tm: List[OrderSample] = []
    te: List[OrderSample] = []
    if st.n_gratings > 0:
        tm, te, ginfo = gratings_1d(p, st, f_band, L, log)
        out["gratings"] = ginfo
    if not samples:
        if not tm:
            raise ValueError(f"pitch {p:g}: no 2-D cells and no 1-D gratings to compare with")
        samples = tm + te
    out["compared_on"] = "2-D cells" if cells else "1-D gratings"
    # TEA discrepancy
    z_best, zinfo = best_reference_plane(samples)
    out["D_tea_face"] = tea_discrepancy(samples, 0.0)["pooled"]
    out["D_tea_best"] = zinfo["D_at_best"]
    out["z_best_wl"] = z_best
    for pol in ("x", "y"):
        sub = [s for s in samples if s.tag.endswith("/" + pol)]
        out[f"D_tea_best_{pol}"] = tea_discrepancy(sub, z_best)["pooled"]
    # requested model: per-level slab transmission + coupling kernel (cross-validated)
    kw = dict(os=os_, radius=st.kernel_radius, kind="kernel", z_ref=z_best, incidence=st.incidence, ridge=1e-3)
    cvk = cross_validate(samples, L, mat, **kw)
    out["D_kernel_cv"] = cvk["D_cv"]
    kernel_model = fit_pixel_model(samples, L, mat, pitch_wl=p, **kw)
    out["D_kernel_train"] = kernel_model.info.get("train_D")
    tau_model = fit_pixel_model(samples, L, mat, os=os_, kind="tau", z_ref=z_best, incidence=st.incidence)
    out["D_tau"] = tau_model.info.get("train_D")
    # multislice model (no fitted parameters)
    ms = MultisliceModel(p, L, mat, os=os_, dx_wl=st.dx_wl,
                         tau=None if mat.single_material else tau_model.tau)
    pred = [ms.orders(s.level_map, s.My, s.Mx) for s in samples]
    out["D_ms"] = pooled_error(pred, samples, 0.0)
    for pol in ("x", "y"):
        sub = [(b, s) for b, s in zip(pred, samples) if s.tag.endswith("/" + pol)]
        out[f"D_ms_{pol}"] = pooled_error([b for b, _ in sub], [s for _, s in sub], 0.0)
    # 1-D gratings (TE / TM separately)
    if tm:
        for name, sm in (("TM", tm), ("TE", te)):
            zb1, zi1 = best_reference_plane(sm)
            out[f"D_tea_1d_{name}"] = zi1["D_at_best"]
            out[f"D_ms_1d_{name}"] = pooled_error([ms.orders(s.level_map, s.My, s.Mx) for s in sm], sm, 0.0)
    if cells:
        out["cell_power"] = {k: float(np.mean([c[k]["x"] for c in cells] + [c[k]["y"] for c in cells]))
                             for k in ("T", "R", "T_cross")}
        out["energy_error_max"] = float(max(c["energy_error"] for c in cells))
    else:
        g = out["gratings"]
        out["cell_power"] = {k: g[k] for k in ("T", "R", "T_cross")}
        out["energy_error_max"] = g["energy_error_max"]
    log(f"  D_TEA face {out['D_tea_face']:.3f} | best plane {out['D_tea_best']:.3f} (z={z_best:.2f}) | "
        f"tau+kernel cv {out['D_kernel_cv']:.3f} | multislice {out['D_ms']:.3f}"
        + (f" | 1-D TEA TE/TM {out['D_tea_1d_TE']:.3f}/{out['D_tea_1d_TM']:.3f}, multislice "
           f"{out['D_ms_1d_TE']:.3f}/{out['D_ms_1d_TM']:.3f}" if st.n_gratings > 0 else ""))
    # injection
    inj = inject(src, ms, st, out["D_ms"], out["D_tea_best"], kernel_model, log)
    out["injection"] = inj
    out["seconds"] = time.perf_counter() - t0
    e = inj.get("err_ms")
    log(f"  injection: scalar err {_f(inj['err_scalar'])} -> multislice {_f(e)} (z_cal={inj['z_cal_wl']:.2f}) -> "
        f"+residual {_f(inj['err_ms_res'])}; delta_W {inj['delta_W_ms']:.3f}; threshold {_f(src.threshold)}; "
        f"meets G1: {inj['meets_g1']}  [{out['seconds']:.0f} s]")
    return out


def _f(x: Any, fmt: str = "{:.4f}") -> str:
    return "n/a" if x is None else fmt.format(x)


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------

def write_report(results: List[dict], st: Settings, path_md: Path, meta: dict) -> None:
    """Markdown report (and a JSON twin next to it)."""
    path_md = Path(path_md)
    path_md.parent.mkdir(parents=True, exist_ok=True)
    res = sorted(results, key=lambda r: -r["pitch_wl"])
    valid = [r["pitch_wl"] for r in res if r["injection"].get("meets_g1")]
    verdicts = [r["injection"].get("meets_g1") for r in res]
    if all(v is None for v in verdicts):
        smallest = "undetermined (no compiled system: random plates give no G1 verdict)"
    elif valid:
        # smallest pitch such that it and every larger pitch checked pass
        ok = None
        for r in res:
            if r["injection"].get("meets_g1"):
                ok = r["pitch_wl"]
            else:
                break
        smallest = (f"{ok:g} lambda ({ok * 940:.0f} nm at 940 nm)" if ok is not None else
                    f"none contiguous from the largest pitch; passing pitches: {valid}")
    else:
        smallest = f"none of {[r['pitch_wl'] for r in res]} lambda"
    mat = get_material(st.material)
    lines: List[str] = []
    w = lines.append
    w("# Rigorous pixel-model validity (plan section 8.3)")
    w("")
    w(f"Generated by `python -m owc.rigorous.pitch_check` ({'--quick' if st.quick else 'full'}) on "
      f"{meta['date']}, {meta['seconds'] / 60:.1f} min. Material: **{mat.name}** relief (n = "
      f"{complex(mat.n).real:g}) on n = {complex(mat.n_substrate).real:g} substrate, L = {res[0]['levels']} levels, "
      f"relief height {res[0]['injection']['relief_height_wl']:.2f} lambda, light incident from the "
      f"{st.incidence}, x-polarised for the injection.")
    w("")
    w(f"**Smallest pitch at which scalar-compiled plates still meet G1 with the rigorous response: {smallest}.**")
    for r in res:                                                    # flag a pass with little margin
        i = r["injection"]
        thr = r["source"].get("threshold")
        e = max(v for v in (i.get("err_ms"), i.get("err_ms_res")) if v is not None) if i.get("err_ms") else None
        if i.get("meets_g1") and thr and e is not None and e > 0.95 * thr:
            w(f"The pass at {r['pitch_wl']:g} lambda is marginal: rigorous error {e:.4f} vs threshold {thr:.4f}.")
    plan = [r for r in res if any(abs(r["pitch_wl"] - p) < 1e-9 for p in PITCHES)]
    if plan and len(plan) < len(res):
        ok_plan = [r["pitch_wl"] for r in plan if r["injection"].get("meets_g1")]
        w(f"Plan sweep (section 8.3: {', '.join(f'{p:g}' for p in PITCHES)} lambda): "
          + (f"passing pitches {ok_plan}." if ok_plan else "**no pitch passes**.")
          + " Larger pitches were added to locate the crossover.")
    w("")
    kinds = sorted({r["source"]["kind"] for r in res})
    w("Systems: " + "; ".join(f"{r['pitch_wl']:g} lambda: {r['source']['label']}" for r in res) + ".")
    if "random" in kinds:
        w("")
        w("> **Random-phase plates were used for at least one pitch: those rows carry no G1 verdict.**")
    w("")
    w("## 1. Optics: TEA vs RCWA (in-band order amplitudes)")
    w("")
    w("`D` = in-band RMS amplitude error relative to the in-band TEA amplitude (orders reaching the next plate: "
      "propagating and inside the system's band limit). TEA is compared at the output face and at the best "
      "reference plane (depth `z` below the relief top); the multislice model at the face.")
    w("")
    w("| pitch | cells (px, orders M) | M convergence | T / R / cross-pol | D TEA face | D TEA best (z) | "
      "D TEA 1-D TE / TM | D tau+kernel (CV) | D multislice 2-D | D multislice 1-D TE / TM |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        c = r["cells"]
        cv = r.get("convergence", {})
        pw = r["cell_power"]
        g = r.get("gratings", {})
        cells_txt = (f"{len(c)} x {c[0]['n_px']}x{c[0]['n_px']}, M={c[0]['orders']}" if c else
                     f"1-D only ({g.get('n')} x {g.get('n_px')} px, M={g.get('orders')})")
        conv_txt = f"{_f(cv.get('rel_change'), '{:.3f}')} (M+{st.conv_extra})" if cv else "n/a (1-D converged)"
        if cv and cv.get("rel_change", 0.0) > CONV_WARN:
            conv_txt += " **unconverged**"
        w(f"| {r['pitch_wl']:g} lambda | {cells_txt} | {conv_txt} | {pw['T']:.3f} / {pw['R']:.3f} / "
          f"{pw['T_cross']:.4f} | {r['D_tea_face']:.3f} | {r['D_tea_best']:.3f} ({r['z_best_wl']:.2f}) | "
          f"{_f(r.get('D_tea_1d_TE'), '{:.3f}')} / {_f(r.get('D_tea_1d_TM'), '{:.3f}')} | {r['D_kernel_cv']:.3f} | "
          f"{r['D_ms']:.3f} | {_f(r.get('D_ms_1d_TE'), '{:.3f}')} / {_f(r.get('D_ms_1d_TM'), '{:.3f}')} |")
    w("")
    w("## 2. System: matrix error with the rigorous-corrected plates")
    w("")
    w("Scale refitted (`owc.compile.evaluate`). `multislice`: every plate replaced by the multislice model, "
      "gaps corrected for the relief thickness, calibration plane `z` scanned in [0, H]. `+ residual`: plus a "
      "static random complex perturbation of in-band size `D multislice` (the model's own error vs RCWA). "
      "`TEA + D noise`: scalar plates plus a random perturbation of size `D TEA best` (naive estimate). "
      "`delta W`: relative change of the optical matrix (scale refitted). Meets G1 = both multislice errors <= "
      "threshold.")
    w("")
    w("| pitch | metric | threshold (INT4) | err scalar | err multislice (z) | err + residual | err TEA + D noise | "
      "err tau+kernel | delta W | meets G1 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        i = r["injection"]
        s = r["source"]
        w(f"| {r['pitch_wl']:g} lambda | {s['metric']} | {_f(s['threshold'])} | {_f(i['err_scalar'])} | "
          f"{_f(i['err_ms'])} ({i['z_cal_wl']:.2f}) | {_f(i['err_ms_res'])} | {_f(i.get('err_tea_noise'))} | "
          f"{_f(i.get('err_kernel'))} | {i['delta_W_ms']:.3f} | "
          f"{'n/a' if i.get('meets_g1') is None else ('yes' if i['meets_g1'] else 'no')} |")
    w("")
    w("## 3. Reading the numbers")
    w("")
    H = res[0]["injection"]["relief_height_wl"]
    big = res[0]
    bi = big["injection"]
    w(f"* The TEA error is set by the relief depth, not by lambda/pitch alone: {res[0]['levels']} levels of "
      f"{mat.name} need (L-1)/L lambda/(n-1) = {H:.2f} lambda of relief, so light diffracts over that depth "
      f"while it accumulates the phase. At the largest pitch checked ({big['pitch_wl']:g} lambda) the in-band "
      f"deviation is D = {big['D_tea_best']:.3f} even at the best reference plane. (Control: a shallow 0.39 rad "
      f"fused-silica step at pitch 10 lambda agrees with TEA to 0.3 % in band, tests/test_rigorous.py.)")
    w("* The requested compact model (per-level slab transmission tau_l + fitted coupling kernel) recovers "
      "almost none of the discrepancy (" + ", ".join(f"{r['pitch_wl']:g} lambda: {r['D_tea_best']:.3f} -> "
                                                     f"{r['D_kernel_cv']:.3f}" for r in res)
      + "): the error is not a linear blur of the TEA field, and injecting that model would wrongly predict "
      "small matrix errors (`err tau+kernel`). The multislice model (split-step angular spectrum through the "
      "staircase, no fitted parameters) recovers most of it (" +
      ", ".join(f"{r['pitch_wl']:g} lambda: {r['D_ms']:.3f}" for r in res) + "); its remaining error is the "
      "vector/reflection/waveguide part, added to the injection as a random perturbation.")
    if bi.get("err_ms") is not None:
        fails = [r for r in res if r["injection"].get("meets_g1") is False]
        ex = fails[0] if fails else big
        ei = ex["injection"]
        small = [f"{r['pitch_wl']:g} lambda: {r['injection']['err_ms']:.4f} vs random "
                 f"{_f(r['injection'].get('err_tea_noise'))}" for r in res
                 if r["D_tea_best"] < 0.1 and r["injection"].get("err_ms") is not None]
        coherent = (f", and more when D is small ({', '.join(small)}): the rigorous deviation is the same edge "
                    f"physics on every plate, so it adds coherently" if small else "")
        w(f"* Matrix error: at {ex['pitch_wl']:g} lambda the rigorous plates take the error from "
          f"{ei['err_scalar']:.4f} to {ei['err_ms']:.4f} against an INT4 threshold of "
          f"{_f(ex['source']['threshold'])}; TEA plus a random perturbation of the same in-band size D gives "
          f"{_f(ei.get('err_tea_noise'))}. A static per-plate deviation of in-band size D thus costs about as much "
          f"as etch noise of sigma ~ D rad{coherent}. G1 needs the per-plate deviation well below the INT4 "
          f"margin, i.e. a few per cent; options are a larger pitch, a shallower relief (fewer levels or a "
          f"higher-index film, whose per-level Fabry-Perot ripple must then be compiled in) or compiling with the "
          f"rigorous plate model in the loop (`plate_model.rigorous_draw(..., ste=True)`).")
    unconv = [r for r in res if r.get("convergence", {}).get("rel_change", 0.0) > CONV_WARN]
    if unconv:
        w("* RCWA convergence: at " + ", ".join(f"{r['pitch_wl']:g} lambda ({r['convergence']['rel_change']:.0%} "
                                              f"change for M -> M+{st.conv_extra})" for r in unconv)
          + " the 2-D cell amplitudes are not converged at the default orders (high index contrast needs more "
          "harmonics than fused silica); the 2-D `D` values there are indicative only. The converged 1-D "
          "TE/TM columns and the multislice injection (which does not use RCWA) are unaffected; rerun with "
          "`--orders` for converged 2-D values.")
    w("* Scope: normal-incidence plate response (the incident field at a plate is spread over angles up to "
      "~lambda/(2 pitch)), ideal device otherwise, x-polarised light, the substrate thickness and its back "
      "surface are not modelled (they enter the gaps). Cells are periodic patches of the compiled plates. "
      "Systems compiled on the fly are small (see section header); the per-plate deviations D transfer to "
      "the G1-size system, the matrix errors depend on its own scalar error and margin (`--runs`).")
    w("")
    others = []
    for js_path in sorted(path_md.parent.glob("rigorous_pitch*.json")):
        if js_path.resolve() == path_md.with_suffix(".json").resolve():
            continue
        try:
            oj = json.loads(js_path.read_text(encoding="utf-8"))
            ost = oj.get("settings", {})
            ores = oj.get("results", [])
            rows = ", ".join(f"{r['pitch_wl']:g}: D {r['D_tea_best']:.3f}, err {_f(r['injection'].get('err_ms'))}"
                             for r in sorted(ores, key=lambda r: -r["pitch_wl"]))
            others.append(f"* `{js_path.with_suffix('.md').name}` ({ost.get('material')}, pitches "
                          f"{ost.get('pitches')}): smallest valid pitch **{oj.get('smallest_valid_pitch')}**. "
                          f"Per pitch (lambda): {rows}.")
        except Exception:                                               # unreadable sibling: skip
            continue
    if others:
        w("## Other runs of this check")
        w("")
        w("Other `pitch_check` outputs in this directory (other materials or pitch sets), read from their JSON "
          "files (D = in-band TEA discrepancy at the best plane, err = matrix error with multislice plates):")
        w("")
        for line in others:
            w(line)
        w("")
    w("## 4. Settings and runtime")
    w("")
    w(f"* RCWA: torcwa 0.1.4.2 wrapped with exact pixel Fourier coefficients and Li's factorisation, "
      f"complex128; layer solver `expm` on the GPU (eigen-decomposition-free), `eig` on the CPU for small "
      f"problems. Cells per pitch: {st.n_plates} plates x {st.cells_per_plate}; 1-D gratings: {st.n_gratings} x "
      f"{st.grating_px} px; multislice sampling lambda/{1 / st.dx_wl:.0f}.")
    for r in res:
        secs = sum(c["seconds"] for c in r["cells"])
        w(f"* {r['pitch_wl']:g} lambda: RCWA cells {secs:.0f} s (max |R+T-1| = {r['energy_error_max']:.1e}), "
          f"1-D gratings {r.get('gratings', {}).get('seconds', 0.0):.0f} s, multislice plate model "
          f"{r['injection']['model_seconds']:.1f} s, total {r['seconds']:.0f} s.")
    w("")
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js = {"meta": meta, "settings": _jsonable(dataclasses.asdict(st)), "smallest_valid_pitch": smallest,
          "results": _jsonable(results)}
    path_md.with_suffix(".json").write_text(json.dumps(js, indent=1), encoding="utf-8")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, complex):
        return [x.real, x.imag]
    if isinstance(x, Tensor):
        return x.detach().cpu().tolist()
    return x


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m owc.rigorous.pitch_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="*", default=None, help="run dirs (or parents) with compiled plates")
    ap.add_argument("--quick", action="store_true", help="small on-the-fly systems, fewer cells (~5-10 min)")
    ap.add_argument("--pitches", nargs="*", type=float, default=list(PITCHES))
    ap.add_argument("--material", default="fused_silica")
    ap.add_argument("--incidence", default="substrate", choices=["substrate", "air"])
    ap.add_argument("--plates", type=int, default=None)
    ap.add_argument("--cells-per-plate", type=int, default=None)
    ap.add_argument("--cell", type=int, default=None, help="cell side in pixels (default per pitch)")
    ap.add_argument("--orders", type=int, default=None, help="RCWA Fourier orders per axis (default per pitch)")
    ap.add_argument("--random-ok", action="store_true", help="fall back to random plates if nothing compiles")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/rigorous_pitch.md")
    ap.add_argument("--rerender", default=None, metavar="JSON",
                    help="rebuild the markdown (next to the JSON) from a saved report JSON, no recomputation")
    args = ap.parse_args(argv)
    if args.rerender:
        js_path = Path(args.rerender)
        if not js_path.is_absolute() and not js_path.exists():
            js_path = REPO_ROOT / js_path
        js = json.loads(js_path.read_text(encoding="utf-8"))
        sd = dict(js["settings"])
        sd["pitches"] = tuple(sd.get("pitches", PITCHES))
        if isinstance(sd.get("matrix"), dict):
            sd["matrix"] = MatrixSpec(**sd["matrix"])
        write_report(js["results"], Settings(**sd), js_path.with_suffix(".md"), js["meta"])
        print(f"pitch_check: re-rendered {js_path.with_suffix('.md')}")
        return 0

    kw: Dict[str, Any] = {"pitches": tuple(args.pitches), "material": args.material, "incidence": args.incidence,
                          "seed": args.seed, "random_ok": args.random_ok}
    if args.plates is not None:
        kw["n_plates"] = args.plates
    if args.cells_per_plate is not None:
        kw["cells_per_plate"] = args.cells_per_plate
    if args.cell is not None:
        kw["cell_px"] = args.cell
    if args.orders is not None:
        kw["orders"] = args.orders
    st = Settings.quick_settings(**kw) if args.quick else Settings.full_settings(**kw)
    device = get_device(args.device)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    log = print
    t_start = time.perf_counter()
    runs: Dict[float, Path] = {}
    if args.runs:
        for rd in find_runs(args.runs):
            try:
                from owc.runner import load_yaml
                pw = float(from_dict(load_yaml(rd / "config.yaml")).optics.pitch_wl)
                runs.setdefault(pw, rd)
            except Exception as e:
                log(f"pitch_check: skipping {rd} ({e!r})")
        log(f"pitch_check: run dirs by pitch: { {k: str(v) for k, v in runs.items()} }")
    results = []
    for p in st.pitches:
        src: Optional[Source] = None
        try:
            if p in runs:
                src = load_run(runs[p], device, log)
            if src is None:
                src = compile_source(p, st, device, log)
            if src is None and st.random_ok:
                src = random_source(p, st, device)
            if src is None:
                log(f"pitch {p:g}: no compiled system (pass --runs, make owc.compile importable or use --random-ok)")
                continue
            results.append(check_pitch(src, st, log))
        except Exception:
            log(f"pitch {p:g}: FAILED\n{traceback.format_exc()}")
        finally:
            del src
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not results:
        log("pitch_check: nothing to report")
        return 1
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "seconds": time.perf_counter() - t_start,
            "device": str(device), "argv": list(sys.argv if argv is None else argv)}
    write_report(results, st, out, meta)
    log(f"pitch_check: wrote {out} and {out.with_suffix('.json')} ({meta['seconds'] / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
