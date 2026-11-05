"""Bench-mode emulation for Stage 2: SLM plates, DMD input, camera homodyne readout; gate G4.

Plan section 7 ("bench mode"), section 2 G4 ("bench-mode simulation (SLM + DMD + camera parameters)
predicts G1 within 2x so Stage 2 can test it") and DESIGN.md section 6 (G4: bench-mode error <= 2 x
glass-mode error for the same matrix).

The Stage 2 bench realises a compiled design with off-the-shelf parts::

    DMD (G x G binary mirrors per macro-pixel) --relay + spatial filter--> input plane
      --d0--> SLM region 1 --d1--> SLM region 2 ... SLM region K --dK--> camera (+ phase-stepped reference)

The K plates are K side-by-side P x P regions of ONE phase-only LCoS SLM, visited in K passes via a
folding mirror (multi-plane light conversion layout).

Geometry (``bench_optics``, ``bench_system``)
--------------------------------------------
``bench_optics(glass, bench)`` keeps P, K, ``d_rel`` (and ``d0_rel``/``dK_rel``), oversample, pad_factor, the
layouts, fills, encoding, ref_phase and dtype, and sets pitch = SLM pitch (``pitch_wl = slm_pitch /
wavelength``), ``levels = 2**slm_bits`` and ``wavelength = bench.wavelength``. It checks that the K plates fit
side by side on the SLM (``K P <= long side``, ``P <= short side``) and raises with the largest P otherwise.

Scale invariance: gaps are given in ``d_unit = P pitch^2 / lambda``. On the field grid (frequencies
``f = q / (n dx)``, ``dx = pitch / os``) the paraxial kernel phase ``pi lambda d f^2 = pi d_rel P (q os / n)^2``
does not depend on pitch or wavelength, so a phase design gives the same paraxial system at any pitch.
The exact angular-spectrum kernel adds ``-(pi/4) d_rel P (lambda/pitch)^2 (q os/n)^4 + O((lambda/pitch)^4)``
rad: the bench (8.5 lambda at 8 um / 940 nm, largest angle sin = 0.12) is more paraxial than a 4 lambda
glass design (0.25), but at large P the correction still reaches radians near the band edge. A design
meant for the bench should therefore be compiled at the bench geometry (configs/bench_mode.yaml does),
and ``evaluate_bench`` reports the ideal twin (bench geometry, no bench imperfections) separately so that
a geometry change is not mistaken for bench error. The band limit in Nyquist units,
``(2 pitch_wl/os) / sqrt((2 d_rel pitch_wl/pad)^2 + 1)``, is nearly invariant (0.970 at 4 lambda, 0.993
at 8.5 lambda for ``d_rel = 1``, ``os = pad = 2``).

``bench_system(system, bench)`` is a deep copy of ``system`` whose PlateStacks display the glass design on
the SLM: phases = the glass stack's fabricated phase (quantised at the glass levels, wrapped), which the
twin's 8-bit quantiser maps to gray levels (exact when L divides 2**slm_bits); gaps rescaled by
``d_unit_bench / d_unit_glass`` (``gaps_rel`` preserved); propagator rebuilt at the SLM pitch and bench
wavelength. Encoder and detector depend only on P, os, pad and fills, so they are unchanged.

SLM (static per bench device; ``BenchModel.plate_fn`` = ``DeviceDraw.plate_fn``, step 5 of
``PlateStack.transmission``, applied to the os-upsampled commanded phase map)
----------------------------------------------------------------------------------------------------
1. 8-bit command: the twin's stack quantises the design to gray levels ``phi_g = 2 pi g / 2**b`` (the
   calibrated, nominally linear 0..2 pi LUT).
2. LUT error: true phase ``phi + e(phi mod 2 pi)``. ``e`` is a smooth random curve, a Legendre series
   ``sum_{j=1..J} c_j P_j(phi/pi - 1)`` with ``c_j ~ N(0, 1/j^2)`` (``lut_order = J``), shifted to zero mean
   and scaled to RMS ``slm_lut_error`` over the 2**b gray levels. A constant offset is a global phase:
   LUT calibration cannot observe it and the reference-phase setting absorbs it. Differentiable in phi.
3. Fringing crosstalk: Gaussian low-pass of the (wrapped) true phase map, sigma = ``slm_crosstalk_px``
   pixels, evaluated where it acts (``fringe_transmission``). The continuous profile ``g_sigma * phi`` of
   the piecewise-constant map, with exact box-Gaussian weights and a reflecting region edge, is evaluated
   at Q x Q midpoints per field sample, and ``exp(i phi)`` is box-averaged back onto the sample. At os = 2
   a field sample is half a pixel, wider than the fringe (sigma = 0.3 px = 2.4 um at 8 um). A Gaussian
   point-sampled on the field grid is a no-op for sigma below ~0.15 px, although the fringe changes about
   ``sigma / sqrt(2 pi)`` of each boundary sample. At sigma = 0.3 px it misses the boundary-sample
   transmission by up to 0.55 at flyback steps (validated against the analytic box average,
   tests/test_bench.py). The sub-sample average also gives the fringe's amplitude loss, the light its
   phase gradient sends to high angles. Blurring the wrapped map reproduces the LCoS flyback zone at
   2 pi -> 0 steps: neighbours at gray 2**b - 1 and 0 are driven at opposite voltage extremes, so the
   fringing field sweeps through all intermediate phases between them.
4. Fill factor, area-averaged dead zone: ``t = fill e^{i phi} + (1 - fill) e^{i phi_gap}`` (``phi_gap = 0``).
   Adequate at the sampled bandwidth: the gap lines (width ``(1 - sqrt(fill)) pitch``, 0.3 um at 8 um and
   93 %) are far narrower than a field sample ``dx = pitch / os``. At os = 2 every sample touches exactly
   one pixel boundary per axis, so every sample holds the same share of dead zone and the per-sample
   area average (the box-sampling model this code uses for all pixelated devices) is exactly ``t``. ``t``
   keeps the dead-zone grid's zeroth diffraction order exactly, i.e. its phase pull towards ``phi_gap``
   and its zero-order loss ``1 - |t|^2 = 2 fill (1 - fill)(1 - cos(phi - phi_gap))`` (13 % on average, 26 %
   at a pi step for fill = 0.93). What it drops is the grid's orders ``q / pitch``, ``q != 0``. These lie at
   or beyond the grid's Nyquist frequency (``1/pitch`` at os = 2) and the band limit. They leave at angles
   >= lambda / pitch, so over one gap they walk >= ``d_rel P pitch`` sideways (a whole region per d_unit)
   onto the opaque surround. The model books that light as loss, which is where it goes.

Flicker (dynamic, per camera frame)
-----------------------------------
The LC phase ripples at the SLM drive frequency: ``delta(t) = flicker_rad sin(2 pi f t + psi)``. The K
regions of one SLM share the drive, so the ripple is common to all passes (``flicker_common=True``).
Independent devices (``False``) give each plate a static random lag ``psi_k``. The ripple is a uniform
phase of the whole region, active area and dead zone alike (the dead-zone term is the area average of
LC that the neighbours' fringing fields drive). Plate k then transmits ``e^{i delta_k(t)} t_k``, and the
optics is linear, so the signal field becomes ``e^{i Delta(t)} u`` with ``Delta = sum_k delta_k =
A sin(2 pi f t + Theta)`` and ``A = flicker_rad |sum_k e^{i psi_k}|`` (``= K flicker_rad`` on one SLM). A ripple
confined to the active area would add ``(1 - e^{i delta})(1 - fill) e^{i phi_gap}`` per plate, at most
``flicker_rad (1 - fill) = 3.5e-3`` in amplitude, which is neglected. ``Delta`` leaves ``|u|^2`` unchanged and enters a
frame only through the interference term, averaged over the exposure (t uniform in the window
``T = exposure_s``)::

    F_m = <e^{i Delta(t)}>_T = sum_n J_n(A) sinc(n Omega / 2) e^{i n (Theta_m + Omega/2)},   Omega = 2 pi f T

(Jacobi-Anger, exact), with an independent uniform ``Theta_m`` per frame (camera not synchronised to the
SLM). Noise-free, an N-step readout then returns ``Re(c G)``, ``G = (F_0 + F_1)/2`` (N = 2) or
``(1/N) sum_m F_m (1 + e^{-2 i theta_m})`` (N >= 3), with ``E[G] = J_0(A)``.

DMD input (dynamic, per input vector)
------------------------------------
Each macro-pixel is a group of G x G binary mirrors (``G = dmd_group``), relayed through a spatial filter
that passes the macro-pixel shape but not the mirror grid. Its field amplitude is the ON fraction
``n / G^2``, n = 0..G^2, so there are G^2 + 1 levels. Per-vector absmax scaling: the lifted input z is
shown as ``a = |z| / max|z|`` quantised to ``n = floor(a G^2 + 1/2)``, and the readout is multiplied back by
``max|z|`` digitally. Sign (``bench.dmd_sign``):

* ``"pair"``: the pi step comes from the SLM, as in glass mode. With ``encoding="pair"`` the B rails carry
  the fixed pi step and ``z = [relu(x), relu(-x)] >= 0`` is shown as is. With ``encoding="signed"`` an SLM
  region imaged onto the DMD writes pi on the macro-pixels whose input is negative, refreshed per vector.
  The pi step itself is ideal.
* ``"bias"``: show ``x + b`` with ``b = max|x|``, so no pi step is needed (with ``encoding="pair"`` only the A
  rails light up), then subtract ``b y_1`` digitally. ``y_1`` is the device's response to ``lift(1)``,
  measured at calibration as a noise-free, flicker-averaged average: ``J_0(A) Re(c(lift(1)))``. This costs
  dynamic range in two ways. The DMD levels span ``[0, 2b]`` instead of ``[-b, b]``, which loses one bit.
  The bias light also takes the camera's photon budget, so the signal ``W x`` rides on a large bias response.

Camera (dynamic, per frame)
---------------------------
The detector plane is imaged onto the camera with one camera pixel per field sample. An external
reference beam fills detector region k with ``A_r r_k``, where ``r_k = e^{i ref_phase} / sqrt(n_k)`` is the
detector's reference mode. It is phase-stepped by ``theta_m = 2 pi m / N`` (N = ``phase_steps``: 0, pi for
2 steps; 0, pi/2, pi, 3pi/2 for 4). Frame m, pixel p, in optical units, exposure-averaged::

    I_m[p] = |u_p|^2 + A_r^2 |r_p|^2 + 2 A_r Re(u_p conj(r_p) e^{-i theta_m} F_m)

Photo-electrons are ``Poisson(QE kappa I_m[p])``, with kappa photons per unit ``|u|^2``. Above 1e6 electrons
a Gaussian is used instead, because the ROCm/CUDA Poisson sampler saturates at 2**32. Then add
``N(0, cam_read_e^2)`` (read plus dark noise), clip to [0, full well] and digitise with ``cam_bits`` over the
full well. Divided back by ``QE kappa``, the estimator is ``y_k = sum_{p in R_k} (I_0 - I_pi) / (4 A_r)``
(N = 2), or ``Re(c_hat_k)`` with ``c_hat_k = sum_{p in R_k} sum_m I_m e^{i theta_m} / (N A_r)`` (N >= 3, which
also gives ``Im c_k``). Without noise both equal ``Re(c_k)`` exactly, because the DC terms cancel. For N = 4,
``Re(c_hat)`` uses only the 0 and pi frames, so its noise is the same as N = 2.

Calibration is done per measurement campaign, as on a bench, on up to ``calib_vectors`` of the campaign's
own inputs. First ``kappa = photons / mean_k sum_{p in R_k} |u_p|^2``, where ``photons`` is the mean signal
photon count per detection region per frame. Then ``A_r`` is set so that the brightest frame pixel,
bounded by ``QE kappa (|u_p| + A_r |r_p|)^2``, sits at half the full well. This leaves 2x headroom for brighter
test vectors. With a strong reference the readout is shot-noise limited by the reference:
``std(y_k) = 1 / sqrt(8 QE kappa)`` in optical units, independent of ``A_r``.

Evaluation (``evaluate_bench``)
-------------------------------
Build the bench twin. Then, for each of ``draws`` bench devices (new LUT error curve, new flicker, shot and
read noise), measure two things:

1. The matrix. Probe every lifted input with the DMD (pair mode), or every logical input as ``e_j + 1``
   minus the bias response (bias mode), and read it through the camera to get ``W_hat``. The error is
   ``||s W_hat - T||_F / ||T||_F``, where T is the lifted target ``target_lift(W)`` restricted to the
   probed directions: all of it in pair mode, the logical W in bias mode.
2. Activations. Pass ``X_eval`` through DMD, optics and camera to get ``Y_hat``. The error is
   ``||s Y_hat - X W^T|| / ||X W^T||``.

The scale s is refitted per device by least squares (scale recalibration). Reported: median and p95 over
devices; the glass-mode errors of the same system (noise-free, same definitions); the ideal-twin errors;
``ratio = median bench / glass``; and ``g4_pass = median bench <= 2 glass``.

For a design compiled bench-aware (trained with ``bench_noise_draw``), pass the glass design's G1 error as
``glass_err``. Such a design's own glass error rises, because it leans on the SLM's imperfections, so a
same-plates comparison would pass trivially. Measured on a P = 64 design: 0.06 -> 0.61.

Cost per device: ``N_lift + n_eval + 2 calib_vectors`` field computations (plates prepared once per campaign
for architecture A), plus two effective matrices per call. Measured at P = 576 (n = 2304, K = 2, 2048
activations) on the RX 7900 XTX: about 14 s for one device including both effective matrices, peak 0.83 GB.

``bench_noise_draw(system, bench, generator)`` gives a ``DeviceDraw`` for bench-aware training. It
carries the static SLM model as ``plate_fn`` (differentiable) and the flicker's net readout rotation
``-arg G`` as ``ref_offset``, a scalar, or (batch, 1) with ``batch=``. The DMD (``dmd_quantize``) and the
camera depend on the input or the readout, so they are not part of a DeviceDraw.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from .config import BenchConfig, OpticsConfig, to_dict
from .metrics import rel_error, summarize_mc
from .propagate import Propagator
from .system import TWO_PI, DeviceDraw, OpticalSystem

__all__ = [
    "SIGN_MODES",
    "POISSON_EXACT_MAX",
    "slm_max_plate",
    "check_slm_fit",
    "bench_optics",
    "bench_geometry",
    "bench_system",
    "legendre_series",
    "FRINGE_SUB_MIN",
    "FRINGE_SUB_MAX",
    "fringe_transmission",
    "phase_steps",
    "flicker_factor",
    "readout_factor",
    "dmd_quantize",
    "DMDPatterns",
    "dmd_patterns",
    "homodyne_frames",
    "homodyne_estimate",
    "camera_detect",
    "CameraCalibration",
    "BenchModel",
    "bias_response",
    "bench_outputs",
    "bench_noise_draw",
    "evaluate_bench",
]

SIGN_MODES = ("pair", "bias")
#: Shot noise is sampled exactly (torch.poisson) up to this mean electron count, and from the Gaussian
#: N(lam, lam) above it: ROCm/CUDA ``torch.poisson`` saturates at 2**32 counts (measured, torch 2.9.1+rocm6.4),
#: and at 1e6 the Poisson skewness 1/sqrt(lam) = 1e-3 makes the Gaussian an excellent approximation.
POISSON_EXACT_MAX = 1.0e6

DeviceLike = Union[str, torch.device, None]
C128 = torch.complex128
F64 = torch.float64


# ------------------------------------------------------------------------------------------------
# configuration checks and geometry
# ------------------------------------------------------------------------------------------------

def _check_bench(b: BenchConfig) -> None:
    """Raise ValueError for physically meaningless BenchConfig values."""
    if not isinstance(b, BenchConfig):
        raise TypeError(f"expected a BenchConfig, got {type(b).__name__}")
    checks = [
        (b.wavelength > 0, "wavelength must be > 0"),
        (b.slm_pitch > 0, "slm_pitch must be > 0"),
        (len(list(b.slm_pixels)) == 2 and min(int(v) for v in b.slm_pixels) >= 1,
         "slm_pixels must be [width, height] with positive entries"),
        (1 <= int(b.slm_bits) <= 16, "slm_bits must be in 1..16"),
        (b.slm_lut_error >= 0, "slm_lut_error must be >= 0"),
        (0 < b.slm_fill <= 1, "slm_fill must be in (0, 1]"),
        (b.slm_crosstalk_px >= 0, "slm_crosstalk_px must be >= 0"),
        (b.flicker_rad >= 0, "flicker_rad must be >= 0"),
        (b.flicker_hz >= 0, "flicker_hz must be >= 0"),
        (b.exposure_s >= 0, "exposure_s must be >= 0"),
        (int(b.dmd_group) >= 1, "dmd_group must be >= 1"),
        (b.dmd_sign in SIGN_MODES, f"dmd_sign must be one of {SIGN_MODES}"),
        (int(b.cam_bits) >= 0, "cam_bits must be >= 0 (0 = no ADC)"),
        (0 < b.cam_full_well_e < math.inf, "cam_full_well_e must be finite and > 0"),
        (b.cam_read_e >= 0, "cam_read_e must be >= 0"),
        (0 < b.cam_qe <= 1, "cam_qe must be in (0, 1]"),
        (int(b.phase_steps) >= 2, "phase_steps must be >= 2"),
        (0 < b.photons < math.inf, "photons must be finite and > 0"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"BenchConfig: {msg}")


def slm_max_plate(K: int, bench: BenchConfig) -> int:
    """Largest P such that K regions of P x P SLM pixels fit side by side: ``min(long // K, short)``."""
    dims = [int(v) for v in bench.slm_pixels]
    long_side, short_side = max(dims), min(dims)
    K = int(K)
    return short_side if K <= 0 else min(long_side // K, short_side)


def check_slm_fit(P: int, K: int, bench: BenchConfig) -> None:
    """Raise ValueError unless K P x P regions fit side by side on the SLM (multi-pass, folding mirror)."""
    pmax = slm_max_plate(K, bench)
    if int(P) > pmax:
        w, h = (int(v) for v in bench.slm_pixels)
        raise ValueError(
            f"{K} plate regions of {P} x {P} pixels do not fit side by side on the {w} x {h} SLM "
            f"(need {int(K) * int(P)} x {P}); max P = {pmax} for K = {K}")


def _bench_cfg(cfg: OpticsConfig, bench: BenchConfig) -> OpticsConfig:
    """``cfg`` at the SLM pitch, bench wavelength and 2**slm_bits levels (everything else unchanged)."""
    _check_bench(bench)
    wl = float(bench.wavelength)
    return dataclasses.replace(cfg, wavelength=wl, pitch_wl=float(bench.slm_pitch) / wl,
                               levels=2 ** int(bench.slm_bits))


def bench_optics(glass: OpticsConfig, bench: BenchConfig) -> OpticsConfig:
    """Bench geometry of a glass design: same P, K, d_rel and layouts; SLM pitch, 2**bits levels, bench lambda.

    Raises ValueError (with the largest P) if the K plates do not fit side by side on the SLM.
    """
    _check_bench(bench)
    check_slm_fit(glass.P, glass.K, bench)
    return _bench_cfg(glass, bench)


def bench_geometry(cfg: OpticsConfig, bench: BenchConfig, n_plates: Optional[int] = None) -> Dict[str, Any]:
    """Physical bench numbers for a bench-geometry config (JSON-serialisable): SLM use, gaps, DMD, camera."""
    K = int(cfg.K if n_plates is None else n_plates)
    w, h = (int(v) for v in bench.slm_pixels)
    gaps = cfg.gaps() if n_plates is None or n_plates == cfg.K else []
    return {
        "slm_px": [w, h],
        "slm_pitch_um": float(bench.slm_pitch) * 1e6,
        "pitch_wl": float(cfg.pitch_wl),
        "regions": K,
        "region_px": int(cfg.P),
        "region_mm": float(cfg.P * cfg.pitch * 1e3),
        "max_P": slm_max_plate(K, bench),
        "slm_long_axis_used": float(K * cfg.P) / float(max(w, h)),
        "d_unit_mm": float(cfg.d_unit * 1e3),
        "gaps_mm": [float(g) * 1e3 for g in gaps],
        "slm_levels": int(2 ** int(bench.slm_bits)),
        "dmd_levels": int(bench.dmd_group) ** 2 + 1,
        "camera_px_per_axis": int(cfg.P * cfg.oversample),
        "phase_steps": int(bench.phase_steps),
    }


def _stacks(system: nn.Module) -> List[nn.Module]:
    if not hasattr(system, "plate_stacks"):
        raise TypeError("system must implement the OpticalSystem protocol (plate_stacks, field_out, detector, "
                        "lift, target_lift, effective_matrix)")
    return list(system.plate_stacks())


def _device_of(system: nn.Module) -> torch.device:
    for s in _stacks(system):
        return s.phases.device
    for p in system.parameters():
        return p.device
    for b in system.buffers():
        return b.device
    return torch.device("cpu")


@torch.no_grad()
def bench_system(system: nn.Module, bench: BenchConfig) -> nn.Module:
    """Deep copy of ``system`` with its glass design displayed on the bench SLM (see module docstring).

    Every PlateStack gets: ``phases`` = the glass stack's fabricated phase (``fab_phase(k)``: quantised at the
    glass levels, wrapped to [0, 2 pi)), ``levels = 2**slm_bits``, ``beta = 1`` (the SLM is always quantised),
    gaps scaled by ``d_unit_bench / d_unit_glass`` and a propagator at the SLM pitch and bench wavelength.
    Every ``OpticsConfig`` attribute of the copy's modules is replaced by its bench version. The total plate
    count over all stacks must fit on the SLM. Verified for architectures A, B (two stacks around an ideal
    Sigma amplitude mask) and D (lenses as unitary DFTs with ``f`` derived from cfg). C is covered through its
    inner system. An element that stored other physical lengths in metres would need its own hook.
    """
    _check_bench(bench)
    stacks = _stacks(system)
    n_plates = sum(int(s.K) for s in stacks)
    P = int(stacks[0].P) if stacks else int(system.cfg.P)
    check_slm_fit(P, n_plates, bench)
    memo: Dict[int, Any] = {id(s.prop): None for s in stacks}      # do not copy cached transfer functions
    twin = copy.deepcopy(system, memo)

    converted: Dict[int, OpticsConfig] = {}
    fresh: set = set()

    def conv(c: OpticsConfig) -> OpticsConfig:
        if id(c) in fresh:
            return c
        if id(c) not in converted:
            new = _bench_cfg(c, bench)
            converted[id(c)] = new
            fresh.add(id(new))
        return converted[id(c)]

    for m in twin.modules():
        c = m.__dict__.get("cfg")
        if isinstance(c, OpticsConfig):
            m.cfg = conv(c)
    for sg, sb in zip(stacks, twin.plate_stacks()):
        new = sb.cfg if isinstance(sb.cfg, OpticsConfig) else _bench_cfg(sg.cfg, bench)
        sb.cfg = new
        factor = float(new.d_unit) / float(sg.cfg.d_unit)
        sb.gaps = [float(g) * factor for g in sg.gaps]
        sb.levels = int(new.levels)
        sb.beta = 1.0
        sb.prop = Propagator(sb.n, new.dx, new.wavelength, new.band_limit, device=sg.phases.device,
                             dtype=sg.cdtype)
        if sg.K > 0:
            design = torch.stack([sg.fab_phase(k) for k in range(sg.K)]).detach()
            sb.phases.copy_(design.to(dtype=sb.phases.dtype, device=sb.phases.device))
    return twin


# ------------------------------------------------------------------------------------------------
# SLM, flicker, DMD and camera building blocks (pure functions, vectorised)
# ------------------------------------------------------------------------------------------------

def legendre_series(x: Tensor, coeffs: Sequence[float]) -> Tensor:
    """``sum_j coeffs[j] P_j(x)`` (Legendre polynomials, Bonnet recurrence), in x's dtype; differentiable."""
    c = [float(v) for v in coeffs]
    out = torch.full_like(x, c[0]) if c else torch.zeros_like(x)
    if len(c) < 2:
        return out
    p_prev, p = torch.ones_like(x), x
    out = out + c[1] * p
    for j in range(1, len(c) - 1):
        p_prev, p = p, ((2 * j + 1) * x * p - j * p_prev) / (j + 1)
        out = out + c[j + 1] * p
    return out


#: Sub-samples per field sample (per axis) for the box average of the fringing-smoothed transmission
#: (``fringe_transmission``): ``Q = clamp(ceil(2.4 / sigma), FRINGE_SUB_MIN, FRINGE_SUB_MAX)``, sigma in samples.
FRINGE_SUB_MIN = 8
FRINGE_SUB_MAX = 32


def _symmetric_pad(x: Tensor, r: int, dim: int) -> Tensor:
    """Pad by ``r`` (<= size) with the map reflected about the region edge (edge repeated, scipy "reflect").

    Flips and a concatenation, so the backward is a deterministic sum (no atomics)."""
    if r <= 0:
        return x
    n = x.shape[dim]
    return torch.cat([x.narrow(dim, 0, r).flip(dim), x, x.narrow(dim, n - r, r).flip(dim)], dim)


def _box_gauss_weights(sigma: float, Q: int, R: int) -> List[List[float]]:
    """``w[q][a] = Phi((u_q - a)/sigma) - Phi((u_q - a - 1)/sigma)``, ``u_q = (q + 1/2)/Q``, ``a = -R..R``.

    The exact weight of the field sample at offset ``a`` (a box of unit width) in the Gaussian blur at the
    sub-sample position ``u_q`` of the current sample; renormalised to sum 1 (the truncated tails are
    below Phi(-4) = 3e-5)."""
    from scipy.special import ndtr

    u = (np.arange(Q) + 0.5) / Q
    a = np.arange(-R, R + 1)
    w = ndtr((u[:, None] - a[None, :]) / sigma) - ndtr((u[:, None] - a[None, :] - 1.0) / sigma)
    w = w / w.sum(axis=1, keepdims=True)
    return w.tolist()


def fringe_transmission(phi: Tensor, sigma: float, sub: Optional[int] = None) -> Tensor:
    """Field-sample transmission of a fringing-smoothed phase map: ``t_s = <exp(i (g_sigma * phi)(x))>_{sample s}``.

    ``phi`` (…, H, W) is piecewise constant on field samples (the os-upsampled pixel map); ``sigma`` is the
    Gaussian fringing width in field samples. The continuous blur of a piecewise-constant map is exact and
    separable: at sub-sample position ``u`` of a sample, neighbour ``a`` has weight
    ``Phi((u - a)/sigma) - Phi((u - a - 1)/sigma)`` (``_box_gauss_weights``). The profile is evaluated at
    ``Q x Q`` midpoints per sample, and ``exp(i phi)`` is averaged over them. The midpoint rule is the only
    approximation: its error is O((1/(Q sigma))^2), so ``Q = sub`` or ``clamp(ceil(2.4/sigma), 8, 32)``. Against
    the analytic box average of a phase step this gives <= 5e-3 in t at the default sigma = 0.6 samples, for
    a fringe effect of 0.3 at a flyback step.

    This matters at the default os = 2, where a field sample is half a pixel. A Gaussian point-sampled on
    the field grid is a no-op for ``sigma <~ 0.3`` samples, because the neighbour weight
    ``exp(-1/(2 sigma^2))`` is 4e-6 at 0.2. The physical fringe still changes a fraction ``sigma/sqrt(2 pi)``
    of each sample it crosses. The sub-sample average also gives the amplitude loss of the fringe's phase
    gradient, which is largest in the 2 pi -> 0 flyback zones (|t| = 0.69 at sigma = 0.3 samples).
    Reflecting boundary at the region edge. Memory: O(Q) field-sized maps. Differentiable, deterministic.
    """
    sigma = float(sigma)
    if sigma <= 0.0:
        return torch.complex(torch.cos(phi), torch.sin(phi))
    H, W = phi.shape[-2:]
    Q = int(sub) if sub else int(min(FRINGE_SUB_MAX, max(FRINGE_SUB_MIN, math.ceil(2.4 / sigma))))
    reach = int(math.ceil(4.0 * sigma)) + 1                     # neighbours a sub-sample can see (Phi(-4) tails)
    Rx, Ry = max(1, min(reach, W)), max(1, min(reach, H))       # per axis, at most one reflection
    wx, wy = _box_gauss_weights(sigma, Q, Rx), _box_gauss_weights(sigma, Q, Ry)
    # pass 1 (columns): every column sub-position at once -> (…, Qx, H + 2 Ry, W)
    xp = _symmetric_pad(_symmetric_pad(phi, Rx, phi.dim() - 1), Ry, phi.dim() - 2)
    cols = torch.stack([sum(wx[q][j] * xp[..., :, j:j + W] for j in range(2 * Rx + 1)) for q in range(Q)], dim=-3)
    # pass 2 (rows), one row sub-position at a time: average exp(i phi) over the Q x Q midpoints
    acc = None
    for q in range(Q):
        ph = sum(wy[q][j] * cols[..., j:j + H, :] for j in range(2 * Ry + 1))     # (…, Qx, H, W)
        t = torch.complex(torch.cos(ph), torch.sin(ph)).mean(dim=-3)
        acc = t if acc is None else acc + t
    return acc / Q


def phase_steps(n_steps: int) -> Tensor:
    """Reference phase steps ``theta_m = 2 pi m / N`` (float64): (0, pi) for N = 2, (0, pi/2, pi, 3pi/2) for 4."""
    n = int(n_steps)
    if n < 2:
        raise ValueError(f"phase_steps must be >= 2, got {n}")
    return TWO_PI * torch.arange(n, dtype=F64) / n


def flicker_factor(amplitude: float, sweep: float, theta: Tensor) -> Tensor:
    """Exposure-averaged flicker phasor ``F = (1/Omega) int_Theta^{Theta+Omega} exp(i A sin x) dx`` (complex128).

    ``amplitude`` = A (rad), ``sweep`` = Omega = 2 pi f T (rad of flicker cycle swept during the exposure;
    0 = instantaneous: ``F = exp(i A sin Theta)``), ``theta`` = Theta (any shape). Jacobi-Anger:
    ``F = sum_n J_n(A) sinc(n Omega/2) e^{i n (Theta + Omega/2)}``, truncated at |n| <= ceil(A) + 20 (the
    dropped terms are below 1e-18 for A <= 2). ``|F| <= 1``; averaged over uniform Theta, ``E[F] = J_0(A)``.
    """
    from scipy.special import jv

    A, Om = float(amplitude), float(sweep)
    nmax = int(math.ceil(abs(A))) + 20
    n = np.arange(-nmax, nmax + 1, dtype=np.float64)
    half = 0.5 * n * Om
    sinc = np.ones_like(half)
    nz = half != 0.0
    sinc[nz] = np.sin(half[nz]) / half[nz]
    coef = torch.as_tensor(jv(n, A) * sinc, dtype=F64, device=theta.device)
    nn_ = torch.as_tensor(n, dtype=F64, device=theta.device)
    ph = (theta.to(F64) + 0.5 * Om)[..., None] * nn_
    return (coef * torch.polar(torch.ones_like(ph), ph)).sum(-1)


def readout_factor(F: Tensor, thetas: Tensor) -> Tensor:
    """Net factor G of an N-step in-phase readout with per-frame phasors ``F`` (…, N): ``y = Re(c G)``.

    N = 2 (estimator (I_0 - I_pi)/(4 A_r)): ``G = (F_0 + F_1)/2``; N >= 3 (``Re`` of the N-step complex
    estimator): ``G = (1/N) sum_m F_m (1 + e^{-2 i theta_m})``. ``G == 1`` without flicker.
    """
    N = F.shape[-1]
    if N == 2:
        return F.mean(-1)
    th = thetas.to(device=F.device, dtype=F64)
    w = 1.0 + torch.polar(torch.ones_like(th), -2.0 * th)
    return (F * w).mean(-1)


def dmd_quantize(a: Tensor, group: int) -> Tensor:
    """Binary-mirror amplitude levels: ``floor(a G^2 + 1/2) / G^2`` for a in [0, 1] (G^2 + 1 levels)."""
    g2 = float(int(group) ** 2)
    return torch.floor(a.clamp(0.0, 1.0) * g2 + 0.5) / g2


@dataclass
class DMDPatterns:
    """DMD frames for a batch: displayed lifted amplitudes and the digital post-processing.

    ``z`` (B, N_lift): shown amplitudes in [-1, 1] (G^2 + 1 levels in magnitude, sign = SLM pi step);
    ``scale`` (B,): per-vector absmax multiplied back digitally; ``bias`` (B,): ``b`` whose response
    ``b y_1`` is subtracted digitally (0 in pair mode). Estimate: ``y = scale * y_meas(z) - bias * y_1``.
    """

    z: Tensor
    scale: Tensor
    bias: Tensor
    mode: str
    levels: int


def dmd_patterns(x: Tensor, system: nn.Module, group: int, mode: str = "pair", lifted: bool = False) -> DMDPatterns:
    """DMD frames for inputs x (B, N) (or lifted z (B, N_lift) with ``lifted=True``, pair mode only).

    ``"pair"``: ``z = lift(x)``, shown as ``sign(z) Q(|z| / max|z|)``; ``"bias"``: ``b = max|x|``,
    ``z = lift(x + b) >= 0``, shown as ``Q(z / max z)``. Q = ``dmd_quantize``. Zero vectors are shown dark.
    """
    if mode not in SIGN_MODES:
        raise ValueError(f"unknown dmd sign mode {mode!r}; expected one of {SIGN_MODES}")
    x = x.to(F64)
    if mode == "pair":
        z = x if lifted else system.lift(x)
        bias = torch.zeros(z.shape[0], dtype=F64, device=z.device)
    else:
        if lifted:
            raise ValueError("bias mode takes logical inputs x (B, N), not lifted ones")
        bias = x.abs().amax(-1)
        z = system.lift(x + bias[:, None])
    amax = z.abs().amax(-1)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    zq = torch.sign(z) * dmd_quantize(z.abs() / safe[:, None], group)
    return DMDPatterns(zq, amax, bias, mode, int(group) ** 2 + 1)


def homodyne_frames(u: Tensor, r: Tensor, A_r: float, thetas: Tensor, F: Optional[Tensor] = None) -> Tensor:
    """Exposure-averaged phase-stepped frames (float64, optical units), (B, N, M, S)::

        I_m[p] = |u_p|^2 + A_r^2 |r_p|^2 + 2 A_r Re(u_p conj(r_p) e^{-i theta_m} F_m)

    ``u`` (B, M, S) signal samples of each detector region, ``r`` (M, S) reference mode samples (0 on
    padding), ``thetas`` (N,) reference steps, ``F`` (B, N) flicker phasors (None = 1).
    """
    u = u.to(C128)
    r = r.to(device=u.device, dtype=C128)
    th = thetas.to(device=u.device, dtype=F64)
    w = u * r.conj()                                                     # (B, M, S)
    dc = u.real.square() + u.imag.square() + (A_r * A_r) * (r.real.square() + r.imag.square())
    rot = torch.polar(torch.ones_like(th), -th)                          # (N,)
    rot = rot.expand(u.shape[0], -1) if F is None else rot * F.to(device=u.device, dtype=C128)
    cross = torch.real(w[:, None] * rot[:, :, None, None])               # (B, N, M, S)
    return (dc[:, None] + (2.0 * A_r) * cross).clamp_min(0.0)


def homodyne_estimate(frames: Tensor, A_r: float, thetas: Tensor,
                      valid: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
    """Phase-stepping estimator from frames (B, N, M, S) in optical units -> ``(y (B, M), c_hat or None)``.

    N = 2: ``y = sum_p (I_0 - I_pi) / (4 A_r)``. N >= 3: ``c_hat = sum_p sum_m I_m e^{i theta_m} / (N A_r)``,
    ``y = Re(c_hat)``. Exact (``y = Re(c)``) for noise-free frames without flicker. ``valid`` (M, S) masks
    region padding entries.
    """
    if valid is not None and not bool(valid.all()):
        frames = frames * valid.to(device=frames.device, dtype=frames.dtype)
    N = frames.shape[1]
    per_step = frames.sum(-1)                                            # (B, N, M), pixel sums first
    if N == 2:
        return (per_step[:, 0] - per_step[:, 1]) / (4.0 * A_r), None
    th = thetas.to(device=frames.device, dtype=F64)
    ph = torch.polar(torch.ones_like(th), th)                            # e^{+i theta_m}
    c = (per_step.to(C128) * ph[None, :, None]).sum(1) / (N * A_r)
    return c.real.contiguous(), c


def camera_detect(lam: Tensor, full_well: float, read_e: float, bits: int,
                  generator: Optional[torch.Generator] = None) -> Tuple[Tensor, int]:
    """Mean photo-electrons ``lam`` -> digitised electron estimate (same shape, float64) and #clipped pixels.

    ``e = clip(Poisson(lam) + N(0, read_e^2), 0, full_well)`` (Gaussian ``N(lam, lam)`` above
    ``POISSON_EXACT_MAX``); ADC: ``DN = floor(e (2^bits - 1) / full_well + 1/2)``, returned as
    ``DN full_well / (2^bits - 1)`` (``bits == 0``: no ADC).
    """
    lam = lam.to(F64).clamp_min(0.0)
    e = torch.poisson(lam.clamp_max(POISSON_EXACT_MAX), generator=generator)
    big = lam > POISSON_EXACT_MAX
    if bool(big.any()):
        g = torch.randn(lam.shape, generator=generator, dtype=F64, device=lam.device)
        e = torch.where(big, lam + lam.sqrt() * g, e)
    if read_e > 0:
        e = e + float(read_e) * torch.randn(lam.shape, generator=generator, dtype=F64, device=lam.device)
    fw = float(full_well)
    n_clip = int((e >= fw).sum())
    e = e.clamp(0.0, fw)
    if int(bits) > 0:
        q = float(2 ** int(bits) - 1) / fw
        e = torch.floor(e * q + 0.5) / q
    return e, n_clip


@dataclass
class CameraCalibration:
    """Exposure and reference setting of one measurement campaign (see module docstring, "Camera")."""

    kappa: float          # photons per frame per unit |u|^2 (optical units)
    A_r: float            # reference amplitude: region k sees the reference field A_r r_k
    region_power: float   # mean signal power per detection region on the calibration set (optical units)
    mode_power: float     # mean |c_k|^2 on the calibration set (optical units)
    u_max: float          # brightest signal sample amplitude on the calibration set
    ref_e_per_px: float   # reference photo-electrons per pixel (largest over regions)
    peak_e: float         # bound on the brightest frame pixel (electrons) = full_well / 2 by construction

    def as_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in dataclasses.asdict(self).items()}


# ------------------------------------------------------------------------------------------------
# one bench device
# ------------------------------------------------------------------------------------------------

class BenchModel:
    """One bench device: static SLM response (LUT error curve, flicker lags) plus the dynamic models.

    ``plate_fn`` (via ``device_draw``) applies LUT error, fringing crosstalk and fill factor to the
    commanded phase map; ``flicker_factors``, ``calibrate_camera`` and ``readout`` are the per-frame flicker,
    the exposure/reference calibration and the noisy camera + phase-stepping estimator. The LUT
    coefficients and flicker lags are drawn from ``generator`` (CPU) at construction, always in the same
    amount, so a seeded generator gives the same device whatever the severities.
    """

    def __init__(self, bench: BenchConfig, oversample: int = 2, n_plates: int = 1,
                 generator: Optional[torch.Generator] = None, gap_phase: float = 0.0, lut_order: int = 4,
                 flicker_common: bool = True):
        _check_bench(bench)
        if int(lut_order) < 0:
            raise ValueError(f"lut_order must be >= 0, got {lut_order}")
        self.bench = bench
        self.os = int(oversample)
        self.n_plates = int(n_plates)
        self.gray_levels = 2 ** int(bench.slm_bits)
        self.gap_phase = float(gap_phase)
        self.lut_order = int(lut_order)
        self.flicker_common = bool(flicker_common)
        gen = generator if generator is not None else torch.Generator().manual_seed(0)
        if torch.device(gen.device).type != "cpu":
            raise ValueError("BenchModel draws its static device parameters from a CPU generator")
        raw = torch.randn(self.lut_order, generator=gen, dtype=F64)
        lags = torch.rand(max(self.n_plates, 0), generator=gen, dtype=F64) * TWO_PI
        self.lut_coeffs: List[float] = self._normalise_lut(raw)
        self.flicker_lags = torch.zeros_like(lags) if self.flicker_common else lags
        if self.n_plates > 0:
            s = torch.polar(torch.ones_like(self.flicker_lags), self.flicker_lags).sum().abs().item()
        else:
            s = 0.0
        self.flicker_amplitude = float(bench.flicker_rad) * float(s)
        self.flicker_sweep = TWO_PI * float(bench.flicker_hz) * float(bench.exposure_s)
        self.thetas = phase_steps(bench.phase_steps)

    @classmethod
    def for_system(cls, system: nn.Module, bench: BenchConfig, generator: Optional[torch.Generator] = None,
                   **kw: Any) -> "BenchModel":
        """A device for ``system``: its oversampling and its total plate count (all stacks share the SLM)."""
        stacks = _stacks(system)
        os_ = int(stacks[0].os) if stacks else int(system.cfg.oversample)
        return cls(bench, os_, sum(int(s.K) for s in stacks), generator, **kw)

    # ---- SLM ---------------------------------------------------------------------------------
    def _normalise_lut(self, raw: Tensor) -> List[float]:
        """Legendre coefficients (c_0..c_J) of the LUT error: zero mean, RMS slm_lut_error over gray levels."""
        J = self.lut_order
        sigma = float(self.bench.slm_lut_error)
        if J == 0 or sigma == 0.0:
            return [0.0]
        c = [0.0] + [float(v) / (j + 1) for j, v in enumerate(raw.tolist())]      # c_j ~ N(0, 1/j^2)
        G = self.gray_levels
        x = 2.0 * torch.arange(G, dtype=F64) / G - 1.0                             # phi_g / pi - 1
        vals = legendre_series(x, c)
        mu = float(vals.mean())
        rms = float((vals - mu).square().mean().sqrt())
        if rms == 0.0:
            return [0.0]
        k = sigma / rms
        out = [v * k for v in c]
        out[0] -= mu * k
        return out

    @property
    def lut_on(self) -> bool:
        return any(v != 0.0 for v in self.lut_coeffs)

    def lut_error(self, phi: Tensor) -> Tensor:
        """LUT error e(phi mod 2 pi) (rad), same dtype/device as phi."""
        x = torch.remainder(phi, TWO_PI) / math.pi - 1.0
        return legendre_series(x, self.lut_coeffs)

    def lut_table(self) -> Tensor:
        """LUT error at the 2**slm_bits gray levels (float64): zero mean, RMS = slm_lut_error."""
        g = torch.arange(self.gray_levels, dtype=F64)
        return self.lut_error(TWO_PI * g / self.gray_levels)

    def true_phase(self, phi: Tensor) -> Tensor:
        """Commanded phase -> phase the LC produces (LUT error only)."""
        return phi + self.lut_error(phi) if self.lut_on else phi

    def plate_fn(self, k: int, phi: Tensor) -> Tensor:
        """``DeviceDraw.plate_fn``: commanded phase map (P os, P os) -> complex SLM transmission.

        ``t = fill <exp(i (g_sigma * (phi + e(phi))))>_sample + (1 - fill) exp(i phi_gap)`` with the fringing
        width ``sigma = slm_crosstalk_px * os`` samples (``fringe_transmission``); identical for every region k.
        """
        b = self.bench
        ph = self.true_phase(phi)
        t = fringe_transmission(ph, float(b.slm_crosstalk_px) * self.os)
        fill = float(b.slm_fill)
        if fill < 1.0:
            gap = complex(math.cos(self.gap_phase), math.sin(self.gap_phase)) * (1.0 - fill)
            t = fill * t + gap
        return t

    def device_draw(self, ref_offset: Any = 0.0) -> DeviceDraw:
        """DeviceDraw with this device's SLM as ``plate_fn`` (shared by every stack) and ``ref_offset``."""
        return DeviceDraw(plate_fn=self.plate_fn, ref_offset=ref_offset)

    # ---- flicker -----------------------------------------------------------------------------
    def flicker_factors(self, batch: int, generator: Optional[torch.Generator] = None,
                        device: DeviceLike = None) -> Optional[Tensor]:
        """Per-frame exposure-averaged flicker phasors (batch, N) complex128, or None without flicker."""
        if self.flicker_amplitude == 0.0:
            return None
        N = self.thetas.numel()
        theta = torch.rand(int(batch), N, generator=generator, dtype=F64, device=device) * TWO_PI
        return flicker_factor(self.flicker_amplitude, self.flicker_sweep, theta)

    @property
    def mean_readout_factor(self) -> float:
        """``E[G] = J_0(A)``: average in-phase gain of the readout under flicker (1 without)."""
        from scipy.special import j0

        return float(j0(self.flicker_amplitude))

    # ---- camera ------------------------------------------------------------------------------
    def calibrate_camera(self, region_power: float, mode_power: float, u_max_k: Tensor,
                         r_abs_k: Tensor) -> CameraCalibration:
        """Exposure (kappa) and reference amplitude A_r from calibration statistics (module docstring).

        ``region_power``: mean signal power per region; ``u_max_k`` (M,): brightest signal amplitude per region;
        ``r_abs_k`` (M,): reference-mode amplitude ``1/sqrt(n_k)`` per region.
        """
        b = self.bench
        if not region_power > 0.0:
            raise ValueError("bench camera calibration: no signal light reaches the detector regions")
        kappa = float(b.photons) / float(region_power)
        qk = float(b.cam_qe) * kappa
        amp = math.sqrt(float(b.cam_full_well_e) / (2.0 * qk))           # |field| at half full well
        u_max_k = u_max_k.to(F64).cpu()
        r_abs_k = r_abs_k.to(F64).cpu()
        ok = r_abs_k > 0
        A = float(((amp - u_max_k[ok]) / r_abs_k[ok]).min())
        if not A > 0.0:
            raise ValueError(
                f"bench camera: the signal alone exceeds half the full well (brightest sample "
                f"{qk * float(u_max_k.max()) ** 2:.4g} e- vs {b.cam_full_well_e / 2:.4g}); lower "
                f"BenchConfig.photons ({b.photons:g}) or raise cam_full_well_e")
        peak = float((qk * (u_max_k[ok] + A * r_abs_k[ok]).square()).max())
        return CameraCalibration(kappa=kappa, A_r=A, region_power=float(region_power),
                                 mode_power=float(mode_power), u_max=float(u_max_k.max()),
                                 ref_e_per_px=qk * A * A * float(r_abs_k.max()) ** 2, peak_e=peak)

    def readout(self, u: Tensor, r: Tensor, valid: Optional[Tensor], cal: CameraCalibration,
                F: Optional[Tensor] = None, generator: Optional[torch.Generator] = None,
                noise: bool = True) -> Tuple[Tensor, Optional[Tensor], int]:
        """Region samples u (B, M, S) -> ``(y (B, M), c_hat (B, M) or None, #clipped pixel-frames)``.

        Frames from ``homodyne_frames``; with ``noise`` they go through ``camera_detect`` (shot, read/dark
        noise, full-well clip, ADC) in electrons and back; then ``homodyne_estimate``. Optical units.
        """
        b = self.bench
        I = homodyne_frames(u, r, cal.A_r, self.thetas, F)
        n_clip = 0
        if noise:
            qk = float(b.cam_qe) * cal.kappa
            e, n_clip = camera_detect(I * qk, b.cam_full_well_e, b.cam_read_e, b.cam_bits, generator)
            I = e / qk
        y, c = homodyne_estimate(I, cal.A_r, self.thetas, valid)
        return y, c, n_clip


# ------------------------------------------------------------------------------------------------
# measurement campaigns
# ------------------------------------------------------------------------------------------------

def _auto_chunk(n: int) -> int:
    """Input vectors per field_out call: about 2**25 field samples (256 MB complex64) per batch."""
    return int(max(1, min(256, (1 << 25) // (int(n) * int(n)))))


def _field_fn(system: nn.Module, draw: Optional[DeviceDraw]) -> Callable[[Tensor], Tensor]:
    """``z -> system.field_out(z, draw)``. For an unmodified architecture-A ``OpticalSystem`` the plates are
    prepared once (same calls as ``OpticalSystem.field_out``, so bitwise the same fields) instead of per batch."""
    if isinstance(system, OpticalSystem) and type(system).field_out is OpticalSystem.field_out:
        gain = None if draw is None else draw.enc_gain
        prep = system.stack.prepare(None if draw is None else draw.for_stack(0))

        def fast(z: Tensor) -> Tensor:
            u, box = system.encoder.forward_box(z, gain)
            return system.stack.apply(u, prep, box)

        return fast
    return lambda z: system.field_out(z, draw)


def _region_samples(system: nn.Module, z: Tensor, draw: Optional[DeviceDraw],
                    chunk: int) -> Iterator[Tuple[int, Tensor]]:
    """Yield ``(i0, u)``: detector-region samples u (b, M, S) complex128 of ``system.field_out(z[i0:i0+b])``."""
    det = system.detector
    M, S = det.region_weight.shape
    idx = det.region_index
    rdt = _real_dtype(system)
    field = _field_fn(system, draw)
    for i0 in range(0, z.shape[0], chunk):
        zz = z[i0:i0 + chunk].to(dtype=rdt)
        u = field(zz)
        b, n = u.shape[0], u.shape[-1]
        g = torch.index_select(u.reshape(b, n * n), -1, idx).view(b, M, S)
        del u
        yield i0, g.to(C128)


def _calib_indices(B: int, k: int, device: torch.device) -> Tensor:
    k = max(1, min(int(B), int(k)))
    return torch.linspace(0, B - 1, k, dtype=F64).round().long().unique().to(device)


def _campaign(system: nn.Module, pats: DMDPatterns, draw: DeviceDraw, model: BenchModel,
              generator: Optional[torch.Generator], chunk: int, calib_vectors: int,
              noise: bool = True) -> Tuple[Tensor, Dict[str, Any]]:
    """Measure the DMD frames ``pats`` through optics and camera: (B, M) in-phase outputs (optical units,
    for the shown normalised amplitudes) and diagnostics. Calibrates exposure and reference first."""
    det = system.detector
    wdet = det.region_weight.to(C128)                                  # conj(r_k[p]), 0 on padding
    r = wdet.conj()
    valid = det.region_valid
    vf = valid.to(F64)
    r_abs = (r.abs() * vf).amax(-1)                                    # (M,) 1/sqrt(n_k)
    z = pats.z
    B = z.shape[0]
    dev = z.device
    # pass 1: exposure / reference calibration on a subset of the campaign's own frames
    ci = _calib_indices(B, calib_vectors, dev)
    psum = 0.0
    c2sum = 0.0
    count = 0
    umax = torch.zeros(r_abs.shape[0], dtype=F64, device=r_abs.device)
    for _, u in _region_samples(system, z[ci], draw, chunk):
        a = u.abs() * vf
        psum += float(a.square().sum())
        count += u.shape[0] * u.shape[1]
        umax = torch.maximum(umax, a.amax(dim=(0, 2)))
        c2sum += float((u * wdet).sum(-1).abs().square().sum())
    cal = model.calibrate_camera(psum / count, c2sum / count, umax, r_abs)
    # pass 2: every frame, with flicker and camera noise
    Y = torch.empty(B, r_abs.shape[0], dtype=F64, device=dev)
    clipped = 0
    for i0, u in _region_samples(system, z, draw, chunk):
        F = model.flicker_factors(u.shape[0], generator, u.device)
        y, _, nc = model.readout(u, r, valid, cal, F, generator, noise)
        Y[i0:i0 + u.shape[0]] = y.to(dev)
        clipped += nc
    frames = B * model.thetas.numel() * int(valid.sum())
    info = cal.as_dict()
    info.update({"mode_photons": cal.kappa * cal.mode_power, "region_photons": float(model.bench.photons),
                 "clip_frac": clipped / max(1, frames), "vectors": B, "calib_vectors": int(ci.numel())})
    return Y, info


def _estimate(Y: Tensor, pats: DMDPatterns, y1: Optional[Tensor]) -> Tensor:
    """Digital post-processing: ``scale * y_meas - bias * y_1`` (B, M)."""
    out = Y * pats.scale[:, None].to(Y)
    if y1 is not None:
        out = out - pats.bias[:, None].to(Y) * y1[None, :].to(Y)
    return out


def _real_dtype(system: nn.Module) -> torch.dtype:
    stacks = _stacks(system)
    return stacks[0].rdtype if stacks else torch.float32


def _device_generator(generator: Optional[torch.Generator], device: torch.device) -> torch.Generator:
    """``generator`` if it lives on ``device``; else a ``device`` generator seeded from it (deterministic)."""
    device = torch.device(device)
    if generator is not None and torch.device(generator.device).type == device.type:
        return generator
    seed = 0 if generator is None else int(torch.randint(0, 2 ** 62, (1,), generator=generator))
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def bias_response(system: nn.Module, draw: Optional[DeviceDraw], model: "BenchModel") -> Tensor:
    """Calibrated bias response ``y_1 = J_0(A) Re(c(lift(1)))`` (M,) float64: the device's in-phase output for
    all logical inputs at 1, averaged over many frames (camera noise gone, flicker averaged to J_0(A))."""
    dev = _device_of(system)
    ones = torch.ones(1, int(system.N), dtype=F64, device=dev)
    c1 = system(system.lift(ones).to(_real_dtype(system)), draw, return_complex=True)[0]
    return model.mean_readout_factor * c1.real.to(F64)


@torch.no_grad()
def bench_outputs(system: nn.Module, x: Tensor, model: "BenchModel", *, generator: Optional[torch.Generator] = None,
                  mode: Optional[str] = None, lifted: bool = False, draw: Optional[DeviceDraw] = None,
                  chunk: Optional[int] = None, calib_vectors: int = 128,
                  noise: bool = True) -> Tuple[Tensor, Dict[str, Any]]:
    """Bench estimate of the in-phase outputs: DMD -> optics with the device's SLM -> camera -> digital.

    ``system`` is the system the bench runs (normally ``bench_system(glass, bench)``); ``x`` (B, N) logical
    inputs, or lifted inputs (B, N_lift) with ``lifted=True`` (pair mode only); ``model`` the bench device;
    ``mode`` the DMD sign mode (default ``model.bench.dmd_sign``); ``draw`` (default ``model.device_draw()``);
    ``generator``: noise generator (a CPU generator is turned into a device generator seeded from it);
    ``noise=False`` gives the noise-free camera (flicker still applies). Exposure and reference are
    calibrated on up to ``calib_vectors`` of these inputs. Returns ``(Y_hat (B, M) float64, diagnostics)``,
    with ``Y_hat ~ Re(C) lift(x)`` (pair) or ``Re(C) lift(x + b) - b Re(C) lift(1)`` (bias) in optical units.
    """
    mode = mode or model.bench.dmd_sign
    dev = _device_of(system)
    draw = draw if draw is not None else model.device_draw()
    gdev = _device_generator(generator, dev)
    pats = dmd_patterns(x.detach().to(dev), system, int(model.bench.dmd_group), mode, lifted)
    y1 = bias_response(system, draw, model) if mode == "bias" else None
    Y, info = _campaign(system, pats, draw, model, gdev, int(chunk) if chunk else _auto_chunk(int(system.cfg.n)),
                        calib_vectors, noise)
    info["dmd_levels"] = pats.levels
    info["dmd_sign"] = mode
    return _estimate(Y, pats, y1), info


# ------------------------------------------------------------------------------------------------
# training-time perturbation
# ------------------------------------------------------------------------------------------------

def bench_noise_draw(system: nn.Module, bench_cfg: Optional[BenchConfig], generator: Optional[torch.Generator],
                     batch: Optional[int] = None, **model_kw: Any) -> DeviceDraw:
    """A random bench device as a DeviceDraw (bench-aware QAT): SLM ``plate_fn`` + flicker ``ref_offset``.

    ``plate_fn`` (LUT error, crosstalk, fill; differentiable in the phases) is drawn from ``generator``;
    ``ref_offset = -arg G`` is the net in-phase rotation of one N-step readout under flicker (scalar, or a
    (batch, 1) tensor with one readout per sample). The flicker's |G| ~ 1 - A^2/4 gain and the DMD/camera
    noise are not part of a DeviceDraw (use ``dmd_quantize`` on the inputs, detector noise downstream).
    """
    bench = bench_cfg if bench_cfg is not None else BenchConfig()
    model = BenchModel.for_system(system, bench, generator, **model_kw)
    ref: Any = 0.0
    if model.flicker_amplitude > 0.0:
        F = model.flicker_factors(int(batch) if batch else 1, generator, "cpu")
        off = -torch.angle(readout_factor(F, model.thetas))
        ref = off[:, None].contiguous() if batch else float(off[0])
    return model.device_draw(ref_offset=ref)


# ------------------------------------------------------------------------------------------------
# G4 evaluation
# ------------------------------------------------------------------------------------------------

def _glass_mode_errors(Wopt: Tensor, system: nn.Module, W: Tensor,
                       X: Optional[Tensor]) -> Dict[str, Optional[float]]:
    """Glass-mode (G1) errors: ``||s W_opt - target_lift(W)||_F`` and ``||s lift(X) W_opt^T - X W^T||`` (relative)."""
    em, sm = rel_error(Wopt, system.target_lift(W))
    out: Dict[str, Optional[float]] = {"matrix_err": em, "matrix_scale": sm, "act_err": None, "act_scale": None}
    if X is not None:
        ea, sa = rel_error(system.lift(X) @ Wopt.T, X @ W.T)
        out.update({"act_err": ea, "act_scale": sa})
    return out


def _view_errors(Wopt: Tensor, V: Tensor, T_view: Tensor, X: Optional[Tensor], system: nn.Module, W: Tensor,
                 mode: str) -> Dict[str, Optional[float]]:
    """Errors a noise-free, imperfection-free bench would measure: the matrix in the probe view
    ``W_opt V^T`` and the activations through the DMD sign path (pair: ``lift(X) W_opt^T``; bias:
    ``X (W_opt V^T)^T``, since ``W_opt lift(x + b) - b W_opt lift(1) = W_opt V^T x`` on the bias path)."""
    Wv = Wopt @ V.T
    em, sm = rel_error(Wv, T_view)
    out: Dict[str, Optional[float]] = {"matrix_err": em, "matrix_scale": sm, "act_err": None, "act_scale": None}
    if X is not None:
        Y = system.lift(X) @ Wopt.T if mode == "pair" else X @ Wv.T
        ea, sa = rel_error(Y, X @ W.T)
        out.update({"act_err": ea, "act_scale": sa})
    return out


@torch.no_grad()
def evaluate_bench(system: nn.Module, W: Tensor, X_eval: Optional[Tensor] = None,
                   bench_cfg: Optional[BenchConfig] = None, draws: int = 8,
                   generator: Optional[torch.Generator] = None, glass_err: Optional[float] = None, *,
                   metric: Optional[str] = None, chunk: Optional[int] = None, calib_vectors: int = 128,
                   gap_phase: float = 0.0, lut_order: int = 4, flicker_common: bool = True,
                   factor: float = 2.0, log: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    """Bench-mode errors of ``system`` (compiled for target W) and gate G4 (see module docstring).

    ``W`` (M, N) target; ``X_eval`` (n, N) activations (optional); ``bench_cfg`` (default BenchConfig());
    ``draws`` bench devices; ``generator`` CPU generator (default seed 0); ``glass_err``: the glass-mode
    error to compare with (primary metric; default: computed here, noise-free, same definitions);
    ``metric``: "act" | "matrix" (default "act" if X_eval is given). Returns a JSON-serialisable dict with
    ``matrix_err`` / ``act_err`` = summarize_mc over devices (median, p95, ...), ``bench_err`` (median of
    the primary metric), ``glass_err``, ``ratio``, ``g4_pass`` (``bench_err <= factor * glass_err``),
    ``glass`` and ``twin`` (ideal bench geometry) errors, ``per_draw`` diagnostics and the geometry.
    """
    t_start = time.perf_counter()
    say = log if log is not None else (lambda *a, **k: None)
    if system is None:
        raise ValueError("evaluate_bench needs one optical system (tiled results are not supported)")
    bench = bench_cfg if bench_cfg is not None else BenchConfig()
    if isinstance(bench, dict):
        bench = BenchConfig(**bench)
    _check_bench(bench)
    if int(draws) < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")
    gen = generator if generator is not None else torch.Generator().manual_seed(0)
    dev = _device_of(system)
    W64 = W.detach().to(device=dev, dtype=F64)
    M, N = int(system.M), int(system.N)
    if tuple(W64.shape) != (M, N):
        raise ValueError(f"W must be ({M}, {N}) for this system, got {tuple(W64.shape)}")
    X = None if X_eval is None else X_eval.detach().to(device=dev, dtype=F64)
    if X is not None and (X.dim() != 2 or X.shape[1] != N):
        raise ValueError(f"X_eval must be (n, {N}), got {tuple(X.shape)}")
    primary = metric or ("act" if X is not None else "matrix")
    if primary not in ("act", "matrix"):
        raise ValueError(f"metric must be 'act' or 'matrix', got {metric!r}")
    if primary == "act" and X is None:
        raise ValueError("metric='act' needs X_eval")
    mode = bench.dmd_sign
    G = int(bench.dmd_group)
    N_lift = int(system.N_lift)
    n = int(system.cfg.n)
    chunk = int(chunk) if chunk else _auto_chunk(n)

    # probe view: every lifted direction (pair) or the logical unit vectors through the bias path
    if mode == "pair":
        V = torch.eye(N_lift, dtype=F64, device=dev)
        probe_x, probe_lifted = V, True
    else:
        probe_x, probe_lifted = torch.eye(N, dtype=F64, device=dev), False
        V = system.lift(probe_x)
    T_view = system.target_lift(W64) @ V.T
    Y_target = X @ W64.T if X is not None else None

    W_glass = system.effective_matrix(chunk=min(64, chunk)).to(F64)
    glass = _glass_mode_errors(W_glass, system, W64, X)
    twin = bench_system(system, bench)
    W_twin = twin.effective_matrix(chunk=min(64, chunk)).to(F64)
    twin_e = _view_errors(W_twin, V, T_view, X, twin, W64, mode)
    glass_key = "act_err" if primary == "act" else "matrix_err"
    g_err = float(glass_err) if glass_err is not None else float(glass[glass_key])
    n_plates = sum(int(s.K) for s in _stacks(twin))
    say(f"bench: {n_plates} SLM regions of {twin.cfg.P} px at {bench.slm_pitch * 1e6:g} um, dmd {mode} "
        f"G={G}, {bench.phase_steps}-step camera, {bench.photons:g} photons/region; glass {primary} "
        f"err {g_err:.4g}, ideal bench twin {twin_e[glass_key]:.4g}")

    per_draw: List[Dict[str, Any]] = []
    for d in range(int(draws)):
        model = BenchModel.for_system(twin, bench, gen, gap_phase=gap_phase, lut_order=lut_order,
                                      flicker_common=flicker_common)
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=gen))
        gdev = torch.Generator(device=dev).manual_seed(seed)        # dynamic noise of this device
        draw = model.device_draw()
        kw = dict(generator=gdev, mode=mode, draw=draw, chunk=chunk, calib_vectors=calib_vectors)
        Yp, info_m = bench_outputs(twin, probe_x, model, lifted=probe_lifted, **kw)
        em, sm = rel_error(Yp.T, T_view)
        rec: Dict[str, Any] = {"draw": d, "matrix_err": em, "matrix_scale": sm,
                               "flicker_amplitude": model.flicker_amplitude, "matrix_cam": info_m}
        if X is not None:
            Ya, info_a = bench_outputs(twin, X, model, **kw)
            ea, sa = rel_error(Ya, Y_target)
            rec.update({"act_err": ea, "act_scale": sa, "act_cam": info_a})
        per_draw.append(rec)
        say(f"bench draw {d + 1}/{draws}: matrix err {em:.4g}"
            + (f", act err {rec['act_err']:.4g}" if X is not None else ""))

    m_sum = summarize_mc([r["matrix_err"] for r in per_draw])
    a_sum = summarize_mc([r["act_err"] for r in per_draw]) if X is not None else None
    prim = a_sum if primary == "act" else m_sum
    assert prim is not None
    b_err = float(prim["median"])
    res: Dict[str, Any] = {
        "metric": primary,
        "draws": int(draws),
        "bench_err": b_err,
        "bench_err_p95": float(prim["p95"]),
        "matrix_err": m_sum,
        "act_err": a_sum,
        "glass_err": g_err,
        "glass_err_source": "given" if glass_err is not None else "computed",
        "glass": glass,
        "twin": twin_e,
        "ratio": b_err / g_err if g_err > 0 else None,
        "ratio_p95": float(prim["p95"]) / g_err if g_err > 0 else None,
        "g4_factor": float(factor),
        "g4_pass": bool(b_err <= float(factor) * g_err),
        "dmd_sign": mode,
        "matrix_view": "lifted" if mode == "pair" else "logical",
        "per_draw": per_draw,
        "bench": to_dict(bench),
        "bench_optics": to_dict(twin.cfg) if isinstance(getattr(twin, "cfg", None), OpticsConfig) else None,
        "geometry": bench_geometry(twin.cfg, bench, n_plates),
        "model": {"gap_phase": float(gap_phase), "lut_order": int(lut_order),
                  "flicker_common": bool(flicker_common), "calib_vectors": int(calib_vectors), "chunk": chunk},
        "time_s": time.perf_counter() - t_start,
    }
    say(f"bench: median {primary} err {b_err:.4g} (p95 {prim['p95']:.4g}) vs glass {g_err:.4g}: "
        f"ratio {res['ratio']}, G4 {'PASS' if res['g4_pass'] else 'FAIL'} ({res['time_s']:.1f} s)")
    return res
