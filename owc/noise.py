"""Noise and error models, device draws and Monte Carlo (plan section 7, glass mode; DESIGN.md section 4).

Every model is a toggle with a severity in ``owc.config.NoiseConfig`` (0 = ideal). **Static** errors belong to
one fabricated / assembled device: ``sample_draw`` samples them once per Monte Carlo draw into an
``owc.system.DeviceDraw``, which the system applies in the DESIGN.md section 3 order. **Dynamic** errors are
drawn on every inference: the input DAC (``apply_dac``) and homodyne detection (``DetectorNoise``: reference
jitter, shot noise, read noise, ADC). Bench-mode extras (SLM LUT, fringing, flicker, DMD, camera) belong to
``owc/bench.py``.

Static models (``sample_draw``; every severity is multiplied by ``scale``)
------------------------------------------------------------------------
======================  ======================  =============================================================
NoiseConfig             DeviceDraw              model (one realisation per device)
======================  ======================  =============================================================
etch_sigma = s          phase_noise (K, P, P)   ``phi += N(0, s^2)``, iid per plate pixel and per plate (random
                                                etch-depth error; a depth error ``s lam / (2 pi (n_glass - 1))``)
level_offset = a        level_offsets (L,)      ``phi += delta_l``, ``delta_l ~ U(-a, a)`` iid per level index l.
                                                A process-calibration error (one etch-depth calibration per
                                                fab run), so one vector is SHARED by all plates of all stacks
                                                with the same L. Its mean acts like a static reference-phase
                                                offset. No effect on continuous plates (L = 0; warns).
shift_px = a            shifts (K, 2)           ``(dy, dx) ~ U(-a, a)`` plate pixels, per axis and per plate
rotation_mrad = a       rotations (K,)          ``theta ~ U(-a, a)`` mrad (stored in rad), per plate, about the
                                                plate centre
gap_rel = a             gap_scale (K+1,)        ``d_k -> d_k (1 + U(-a, a))``, per gap
wavelength_drift = a    wavelength              ``lam = lam_design + U(-a, a)`` (m); one laser, shared by every
                                                stack
edge_rounding = r       plate_fn (RoundedEdges) deterministic ``sigma = r`` plate pixels (``= r * pitch``):
                        or edge_sigma_px        Gaussian low-pass of the etch-depth map (10-90 % edge width
                                                2.56 sigma). See "Edge rounding" below.
enc_amp_sigma = sa,     enc_gain (N_lift,)      ``g_j = (1 + N(0, sa^2)) exp(i N(0, sp^2))`` per lifted input,
enc_phase_sigma = sp                            i.e. per physical macro-pixel (the two rails of a pair are
                                                independent; a B-rail phase error is an imperfect pi step)
ref_phase_sigma = s     ref_offset              ``theta_ref ~ N(0, s^2)`` rad, static signal/reference phase error
======================  ======================  =============================================================

Edge rounding (``NoiseConfig.edge_model``, appended to the config): the physical model is a Gaussian
low-pass of the etch-depth map, transmission ``exp(i G_sigma * phi)``.

* ``"blur"`` (DESIGN.md step 4, ``DeviceDraw.edge_sigma_px``) point-samples the blurred depth at the
  sample centres. A blur narrower than about one sample leaves those values unchanged, although the
  transition region still scatters light.
* ``"cell"`` (default, ``RoundedEdges`` as ``plate_fn``, ``edge_sigma_px = 0``) gives every sample the exact
  average of the transmission over its cell.

Measured on a random 8-level, K = 2, P = 16 system (relative matrix error after a scale fit):

==============  =====================  ======================  ===========================
edge_rounding   ``"blur"`` at os = 2   ``"cell"`` at os = 2    resolved ``"blur"`` at os = 16
==============  =====================  ======================  ===========================
0.05            0.000                  0.182                   0.175
0.10            0.000                  0.331                   0.332
0.20            0.202                  0.535                   0.534
0.30            0.589                  0.654                   0.651
==============  =====================  ======================  ===========================

On the same grid where the blur is resolved, the cell model and the blur agree within 1-2 % (P = 12 and 16,
os = 8-16). Across grids the cell model moves by 0.4-7 % between os = 2 and 16. That residual is the os = 2
discretisation of the sharp pixels themselves: the noise-free matrices differ by about 11 % between os = 2
and 16. The sample blur only converges once ``sigma * os`` is about 1 sample or more.

Random-number protocol
----------------------
``sample_draw`` takes exactly ONE value ``b`` from the caller's generator (``base_seed``) and gives every source
its own sub-generator seeded with ``derive_seed(b, source[, stack])`` (SplitMix64 chain). Hence (i) the
standardised variates of a source do not depend on which other sources are active nor on the severities:
the same generator state gives common random numbers across a severity sweep, and a draw at ``scale = 2`` has
twice the deviations of the draw at ``scale = 1`` (bitwise for the additive fields; to rounding for
``gap_scale`` and ``wavelength``); (ii) the static draw of Monte Carlo draw d depends only on ``(b, d)``. Sub-generators live on the caller generator's device; a CPU generator (the default
everywhere) makes draws bitwise identical on every device.

Multi-stack protocol (architectures with several PlateStacks, e.g. B)
---------------------------------------------------------------------
``plate_stacks(system)``: the system itself if it is a ``PlateStack``; else ``system.plate_stacks()`` if
defined (its order must match the index i the architecture passes to ``draw.for_stack(i)``); else every
``PlateStack`` submodule in ``nn.Module.modules()`` order. With one stack ``sample_draw`` returns a flat
``DeviceDraw``. With several it returns a top-level draw with the device-level fields (``enc_gain``,
``ref_offset``, ``wavelength``, ``edge_sigma_px``) and ``stack_draws[i]`` holding stack i's plate fields
(``phase_noise``, ``level_offsets``, ``shifts``, ``rotations``, ``gap_scale``, the edge-rounding ``plate_fn``,
plus copies of ``wavelength`` and ``edge_sigma_px``). Plate errors are independent per stack, level offsets
are drawn once per distinct L (one process), the wavelength once (one laser). A caller that installs its
own ``plate_fn`` (bench mode) replaces the edge model, so it must model edges itself or use
``edge_model="blur"``.

Dynamic models
--------------
* Input DAC, ``apply_dac(z, bits)``: per-vector absmax ``a = max_j |z_j|``. A signed (bipolar) DAC has
  ``Q = 2^(b-1) - 1`` positive levels (codes ``-Q..Q``, zero exact); a non-negative (unipolar) DAC, used by the
  pair rails, has ``Q = 2^b - 1`` (codes ``0..Q``); ``z_q = a round(Q z / a) / Q``. The per-vector scale ``a`` is
  applied by the source power (or a multiplying-DAC reference) and undone digitally, so the optical field is
  proportional to ``z_q`` and the photon scale below is the same for every vector: vectors with a larger norm
  receive more photons, and ``photons`` is their mean.
* Homodyne detection, ``DetectorNoise(noise, c_calib)(c)``. ``c`` is the complex mode amplitude in optical units
  (DESIGN.md section 1). Photon units ``alpha = sqrt(g) c`` with ``g = photons / mean |c_calib|^2`` (mean over the
  calibration inputs and the M outputs), so ``photons`` is the mean photon number in a detected mode
  ("photons per detection"). Then::

      y_ph = Re(alpha exp(-i theta)) + n_shot + n_read,   theta ~ N(0, jitter^2) per inference,
                                                         n_shot ~ N(0, 1/4),  n_read ~ N(0, read_noise^2)
      y_ph -> ADC(y_ph): clip to [-R, R], R = adc_clip * RMS(Re(alpha_calib)), 2^bits-code mid-rise quantiser
      y = y_ph / sqrt(g)                                   (back to optical units; detector gains apply as before)

  ``theta`` is shared by the M outputs (one local oscillator). Where the 1/4 comes from: a 50:50 beam splitter
  mixes the signal mode ``a`` (coherent state ``|alpha>``) with a strong local oscillator ``b`` in the coherent
  state ``|beta>``, ``beta = |beta| e^{i theta}``, ``|beta|^2 >> |alpha|^2``. The output ports carry
  ``(a +- b)/sqrt(2)`` and the photocount difference is ``n_- = a^dag b + b^dag a``. Replacing ``b`` by ``beta``
  (classical LO; its own fluctuations cancel in the balanced difference) gives
  ``n_- = 2 |beta| X_theta``, ``X_theta = (a e^{-i theta} + a^dag e^{i theta}) / 2``. From ``[a, a^dag] = 1``,
  ``Var(X_theta) = 1/4`` for every coherent state, and ``<X_theta> = Re(alpha e^{-i theta})``. Semiclassically
  the two ports count Poisson photons with means ``~|beta|^2 / 2``, so ``Var(n_-) = |beta|^2`` and
  ``n_- / (2 |beta|)`` has variance 1/4: the LO shot noise. For ``|beta|^2 >> 1`` this difference of Poisson
  counts is Gaussian. The noise is independent of the signal and of the LO power. A quantum efficiency
  ``eta_q`` is equivalent to ``photons -> eta_q * photons``. ``read_noise`` is in the same sqrt-photon units
  (``read_noise = 0.5`` equals the shot noise). ``photons == 0`` disables shot and read noise (then
  ``g = 1``). The 1/4 makes the per-output SNR ``Re(alpha)^2 / (1/4 + read_noise^2)``, about ``2 photons``
  when the power is split evenly between the quadratures.

Monte Carlo (``monte_carlo``)
-----------------------------
Set-up: ``b = base_seed(generator)``; every other random number comes from ``derive_seed(b, ...)``, so draw d is
reproducible on its own (``first_draw`` resumes a run). Evaluation sets are the activations ``X_eval`` (if given;
metric ``act``) and ``n_probe`` Gaussian probes ``x ~ N(0, I_N)`` (metric ``matrix``, the compiler's matrix
objective). Each set is split once (seeded permutation) into a calibration part (``calib_frac``) and a
held-out part; targets are ``t = x W^T``. The noise-free reference ``C_0 = system.effective_matrix(None,
complex=True)`` gives the design gains ``s_0``: the global least-squares scale, or per-output LS gains when
``gain="per_channel"``, fitted on the calibration part of each set (and on the matrix rows for ``static_fro``).
Per draw d:

1. Static draw from its own generator (``derive_seed(b, "static", d)``), then
   ``C_d = system.effective_matrix(draw, complex=True)``. ``C_0`` is reused when no static source is active.
2. Fast path ``c = DAC(lift(x)) C_d^T``. It is exact because the optics is linear in z. tests/test_noise.py
   checks it against the full field simulation ``system.forward(z, draw)``, and ``validate=k`` repeats the
   check for k vectors per draw.
3. ``det = DetectorNoise(noise, c_cal)``: the photon scale and ADC range are calibrated on this device's
   clean calibration outputs. The calibration and held-out readouts get independent noise.
4. Detector gains per ``noise.recalibrate``: ``"none"`` keeps ``s_0``. ``"scale"`` refits one global factor
   ``alpha`` (gains ``alpha s_0``, i.e. the global LS scale when ``gain="global"``) on the noisy calibration
   readout. ``"per_channel"`` refits one LS gain per output. On the calibration data the residuals are
   therefore ordered ``per_channel <= scale <= none`` (nested least squares). An LS fit to noisy readouts
   includes the regression-dilution shrinkage, which is the MSE-optimal gain for equally noisy held-out
   readouts.
5. Errors on the held-out part: ``act_err = ||s * y - X W^T||_F / ||X W^T||_F``, ``matrix_err`` (the same with the
   probes), and ``static_fro = ||s Re(C_d) - W_lift||_F / ||W_lift||_F`` (static errors only, exact; gains
   fitted on the matrix rows under the same rule; the per-row "channel" is the output).

``matrix_err`` is the input-space error for ``x ~ N(0, I)``. Without dynamic noise its expectation is the
relative Frobenius error for the signed encoding. For the pair encoding it also contains the even part
``W_even |x|`` of an unbalanced pair (see models/swap.py), so it differs from the lifted Frobenius error
``static_fro``. With ``X_eval=None`` the ``act`` metric is not computed (``act_err = None``; its summary has
``n = 0``).

Deviation from DESIGN.md: with the default ``edge_model="cell"``, ``sample_draw`` realises ``edge_rounding``
through ``plate_fn = RoundedEdges(...)`` and leaves ``edge_sigma_px = 0``. It is the same physical model with
a converged discretisation. ``edge_model="blur"`` restores the DESIGN behaviour.

Extensions beyond DESIGN.md section 4 (additive): ``NoiseConfig.edge_model``, ``RoundedEdges``; the
``monte_carlo`` keywords ``calib_frac``, ``chunk``, ``n_probe``, ``first_draw``, ``validate`` and ``log``, plus
the ``static_fro``, ``noise_free`` and ``settings`` entries of its result. Helpers: ``plate_stacks``,
``derive_seed``, ``base_seed``, ``make_generator``, ``draw_summary``, ``dac_levels``, ``quantize_midrise``,
``static_active`` / ``detector_active`` / ``dynamic_active``, ``severity_sweep``, ``PRESETS`` / ``preset``,
``PLAN_SWEEPS``. ``apply_dac`` takes an optional ``signed`` flag (inferred from the data when omitted).
``DetectorNoise.__call__`` accepts ``generator=None`` (global RNG).
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import operator
import time
import warnings
import zlib
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from .config import NoiseConfig
from .metrics import per_channel_scale, summarize_mc
from .system import DeviceDraw, PlateStack

__all__ = [
    "STATIC_FIELDS",
    "DYNAMIC_FIELDS",
    "RECALIBRATE_MODES",
    "GAIN_MODES",
    "EDGE_MODELS",
    "RoundedEdges",
    "static_active",
    "detector_active",
    "dynamic_active",
    "derive_seed",
    "make_generator",
    "base_seed",
    "plate_stacks",
    "sample_draw",
    "draw_summary",
    "dac_levels",
    "apply_dac",
    "quantize_midrise",
    "DetectorNoise",
    "monte_carlo",
    "severity_sweep",
    "PLAN_SWEEPS",
    "PRESETS",
    "preset",
]

Gain = Union[float, Tensor]
DeviceLike = Union[str, torch.device]

STATIC_FIELDS: Tuple[str, ...] = (
    "etch_sigma", "level_offset", "shift_px", "rotation_mrad", "gap_rel", "wavelength_drift",
    "edge_rounding", "enc_amp_sigma", "enc_phase_sigma", "ref_phase_sigma",
)
DYNAMIC_FIELDS: Tuple[str, ...] = ("enc_bits", "photons", "read_noise", "adc_bits", "ref_phase_jitter")
RECALIBRATE_MODES: Tuple[str, ...] = ("none", "scale", "per_channel")
GAIN_MODES: Tuple[str, ...] = ("global", "per_channel")
EDGE_MODELS: Tuple[str, ...] = ("cell", "blur")
_MAX_ADC_BITS = 48            # (k + 1/2) Delta stays exact in float64 well beyond any real ADC


# ------------------------------------------------------------------------------------------------
# configuration helpers
# ------------------------------------------------------------------------------------------------

def _check_noise(noise: Optional[NoiseConfig]) -> NoiseConfig:
    """Validate a NoiseConfig (``None`` -> ideal) and return it."""
    if noise is None:
        return NoiseConfig()
    for name in STATIC_FIELDS + ("photons", "read_noise", "ref_phase_jitter", "adc_clip"):
        v = float(getattr(noise, name))
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"NoiseConfig.{name} must be finite and >= 0, got {v}")
    if int(noise.adc_bits) > _MAX_ADC_BITS:
        raise ValueError(f"NoiseConfig.adc_bits must be <= {_MAX_ADC_BITS}, got {noise.adc_bits}")
    if int(noise.adc_bits) > 0 and float(noise.adc_clip) <= 0.0:
        raise ValueError("NoiseConfig.adc_clip must be > 0 when adc_bits > 0")
    if noise.recalibrate not in RECALIBRATE_MODES:
        raise ValueError(f"NoiseConfig.recalibrate must be one of {RECALIBRATE_MODES}, got {noise.recalibrate!r}")
    if noise.edge_model not in EDGE_MODELS:
        raise ValueError(f"NoiseConfig.edge_model must be one of {EDGE_MODELS}, got {noise.edge_model!r}")
    return noise


def static_active(noise: Optional[NoiseConfig]) -> bool:
    """True if any per-device (static) source has a non-zero severity."""
    return noise is not None and any(float(getattr(noise, f)) > 0.0 for f in STATIC_FIELDS)


def detector_active(noise: Optional[NoiseConfig]) -> bool:
    """True if the readout is noisy: photons > 0 (shot + read noise), ADC bits > 0 or reference jitter > 0."""
    return noise is not None and (float(noise.photons) > 0.0 or int(noise.adc_bits) > 0
                                  or float(noise.ref_phase_jitter) > 0.0)


def dynamic_active(noise: Optional[NoiseConfig]) -> bool:
    """True if any per-inference source is on (input DAC or a noisy readout)."""
    return noise is not None and (int(noise.enc_bits) > 0 or detector_active(noise))


# ------------------------------------------------------------------------------------------------
# random-number protocol
# ------------------------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def derive_seed(*keys: Union[int, str]) -> int:
    """Deterministic 63-bit seed from a key path of ints and strings (SplitMix64 chain).

    Strings are mapped with CRC-32 (stable across processes, unlike ``hash``). Distinct key paths give
    statistically independent seeds; equal paths give equal seeds.
    """
    h = 0x243F6A8885A308D3
    for k in keys:
        v = zlib.crc32(k.encode("utf-8")) if isinstance(k, str) else operator.index(k) & _MASK64
        h = _splitmix64(h ^ v)
    return h >> 1


def make_generator(seed: int, device: DeviceLike = "cpu") -> torch.Generator:
    """A fresh ``torch.Generator`` on ``device`` seeded with ``seed``."""
    return torch.Generator(device=device).manual_seed(int(seed))


def base_seed(generator: Optional[torch.Generator]) -> int:
    """Draw one integer in [0, 2^62) from ``generator`` (the global RNG if ``None``)."""
    if generator is None:
        return int(torch.randint(0, 2 ** 62, (1,)).item())
    return int(torch.randint(0, 2 ** 62, (1,), generator=generator, device=generator.device).item())


def _randn(shape: Tuple[int, ...], gen: torch.Generator) -> Tensor:
    """Standard normal variates, float64, on the generator's device."""
    return torch.randn(shape, generator=gen, device=gen.device, dtype=torch.float64)


def _upm1(shape: Tuple[int, ...], gen: torch.Generator) -> Tensor:
    """U(-1, 1) variates, float64, on the generator's device."""
    return torch.rand(shape, generator=gen, device=gen.device, dtype=torch.float64).mul_(2.0).sub_(1.0)


# ------------------------------------------------------------------------------------------------
# pixel-edge rounding: exact cell averages (edge_model = "cell")
# ------------------------------------------------------------------------------------------------

def _reflect_pad(x: Tensor, r: int, dim: int) -> Tensor:
    """Reflect padding by r along ``dim`` (edge sample not repeated), from flips: deterministic adjoint."""
    n = x.shape[dim]
    return torch.cat([x.narrow(dim, 1, r).flip(dim), x, x.narrow(dim, n - 1 - r, r).flip(dim)], dim)


def _reflect_pad_adjoint(g: Tensor, r: int, dim: int) -> Tensor:
    """Adjoint of ``_reflect_pad``: fold the padded margins back onto the samples they copied."""
    n = g.shape[dim] - 2 * r
    out = g.narrow(dim, r, n).clone()
    out.narrow(dim, 1, r).add_(g.narrow(dim, 0, r).flip(dim))
    out.narrow(dim, n - 1 - r, r).add_(g.narrow(dim, r + n, r).flip(dim))
    return out


def _xpass(pad: Tensor, kern: Tensor, P: int) -> Tensor:
    """``B[q, i, j] = sum_b kern[q, b] pad[i, j + b]``: (P+2R, P+2R) -> (nq, P+2R, P)."""
    B = kern[:, 0, None, None] * pad[None, :, 0:P]
    for b in range(1, kern.shape[1]):
        B = B + kern[:, b, None, None] * pad[None, :, b:b + P]
    return B


def _ypass(B: Tensor, krow: Tensor, P: int) -> Tensor:
    """``ph[q, i, j] = sum_a krow[a] B[q, i + a, j]``: (nq, P+2R, P) -> (nq, P, P)."""
    ph = krow[0] * B[:, 0:P, :]
    for a in range(1, krow.shape[0]):
        ph = ph + krow[a] * B[:, a:a + P, :]
    return ph


class _RoundedCellAverage(torch.autograd.Function):
    """``t[cell] = sum_{q in cell} w_qy w_qx exp(i phi_b(q))``, ``phi_b(q) = sum_ab k[qy, a] k[qx, b] pad(phi)[i+a, j+b]``.

    Input: pixel depth map (P, P) real. Output: (P*os, P*os) complex cell averages, sample (i*os + cy, j*os + cx)
    = cell (cy, cx) of pixel (i, j). The backward recomputes the blurred phases node row by node row instead of
    saving (os Q)^2 maps, so memory stays O(os Q P^2); it uses slices only (deterministic on every device).
    """

    @staticmethod
    def forward(ctx, pix: Tensor, kern: Tensor, wq: Tensor, os_: int, Q: int) -> Tensor:
        P = pix.shape[-1]
        R = (kern.shape[1] - 1) // 2
        cdt = torch.complex128 if pix.dtype == torch.float64 else torch.complex64
        B = _xpass(_reflect_pad(_reflect_pad(pix, R, 0), R, 1), kern, P)
        out = torch.zeros((os_, os_, P, P), dtype=cdt, device=pix.device)
        wx = wq[:, None, None]
        for qy in range(os_ * Q):
            ph = _ypass(B, kern[qy], P)
            e = torch.complex(wx * torch.cos(ph), wx * torch.sin(ph)).view(os_, Q, P, P).sum(1)
            out[qy // Q] += wq[qy] * e
        ctx.save_for_backward(pix, kern, wq)
        ctx.os_, ctx.Q = os_, Q
        return out.permute(2, 0, 3, 1).reshape(P * os_, P * os_)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gout: Tensor):
        pix, kern, wq = ctx.saved_tensors
        os_, Q = ctx.os_, ctx.Q
        P = pix.shape[-1]
        R = (kern.shape[1] - 1) // 2
        G = gout.reshape(P, os_, P, os_).permute(1, 3, 0, 2)                # (cy, cx, P, P)
        B = _xpass(_reflect_pad(_reflect_pad(pix, R, 0), R, 1), kern, P)
        gB = torch.zeros_like(B)
        cx = torch.arange(os_ * Q, device=pix.device) // Q
        wx = wq[:, None, None]
        for qy in range(os_ * Q):
            ph = _ypass(B, kern[qy], P)
            Gc = G[qy // Q].index_select(0, cx)                                 # grad of the cell holding node q
            # d/d ph of Re(conj(G) w e^{i ph}) = w (Im(G) cos ph - Re(G) sin ph)
            h = (Gc.imag * torch.cos(ph) - Gc.real * torch.sin(ph)) * (wx * wq[qy])
            for a in range(kern.shape[1]):
                gB[:, a:a + P, :] += kern[qy, a] * h
        gpad = torch.zeros((P + 2 * R, P + 2 * R), dtype=pix.dtype, device=pix.device)
        for b in range(kern.shape[1]):
            gpad[:, b:b + P] += (kern[:, b, None, None] * gB).sum(0)
        gpix = _reflect_pad_adjoint(_reflect_pad_adjoint(gpad, R, 1), R, 0)
        return gpix, None, None, None, None


class RoundedEdges:
    """``DeviceDraw.plate_fn`` for pixel-edge rounding, exact at any oversampling (``edge_model = "cell"``).

    Physical model (``NoiseConfig.edge_rounding``): the etch-depth map is low-passed by a Gaussian of std
    ``sigma_px`` plate pixels, ``phi_b = G_sigma * phi`` (the wrapped map: 2 pi wrap steps are real depth
    steps), and the plate transmits ``exp(i phi_b(x, y))``. On the field grid every sample stands for a cell of
    ``pitch / os`` per side. Each sample gets the exact cell average
    ``t = (1/A) integral_cell exp(i phi_b) dA``, the low-pass of the transmission that the band-limited
    propagation can represent. Point-sampling the blurred depth instead (DESIGN.md step 4) misses transitions
    narrower than a sample.

    Evaluation: separable 1-D weights ``k_a(u) = Phi((u - a)/sigma) - Phi((u - a - 1)/sigma)`` give ``phi_b`` at
    in-pixel position ``u`` from the pixels at offsets ``a = -R..R``, ``R = ceil(4 sigma) + 1``. Rows are
    normalised (constants are preserved exactly) and the map is reflect-padded at the plate edge, as in the
    core blur. The cell integral uses ``quad`` Gauss-Legendre nodes per cell and axis. The default is
    ``max(8, ceil(0.5 / rho) + 6)`` capped at 64, where ``rho = os * sigma`` is the edge width in cell units.
    Against adaptive quadrature of a 1-D step it keeps every cell average within 2.3e-6 for os = 1-8 and
    sigma = 0.005-0.5 pixel (measured). Cost per plate at P = 576, os = 2 on the shared RX 7900 XTX
    (float32, timings noisy): 15-70 ms forward and 30-100 ms backward for sigma >= 0.05, and about 0.25 s /
    0.4 s at sigma = 0.02 (Q = 19). The cost scales as ``(os Q)^2``.

    Validation (tests/test_noise.py): cell averages agree with adaptive quadrature of a 1-D step to < 1e-5.
    On a random 8-level K = 2 system on the same grid with the blur resolved (os = 8), the cell model and the
    blur agree within 0.2-0.7 %. At os = 2 the cell model reproduces the os = 8 rounding error within 5-7 %,
    which is the discretisation difference of the sharp-pixel systems themselves. The DESIGN.md sample blur
    at os = 2 reports no error for ``sigma <= 0.1`` pixel, against 0.28-0.33 relative matrix error when
    resolved.

    ``__call__(k, phi)`` takes the nearest-upsampled (P*os, P*os) depth map that ``PlateStack`` passes. It must be
    unblurred (``edge_sigma_px == 0``), which is checked. It returns the (P*os, P*os) complex transmission in the
    matching complex dtype and is differentiable w.r.t. the depth map.
    """

    def __init__(self, sigma_px: float, oversample: int, quad: Optional[int] = None):
        self.sigma_px = float(sigma_px)
        self.oversample = int(oversample)
        if not (math.isfinite(self.sigma_px) and self.sigma_px > 0.0):
            raise ValueError(f"sigma_px must be finite and > 0, got {sigma_px}")
        if self.oversample < 1:
            raise ValueError(f"oversample must be >= 1, got {oversample}")
        q = quad if quad is not None else math.ceil(0.5 / (self.oversample * self.sigma_px)) + 6
        self.quad = int(min(64, max(8, q))) if quad is None else int(quad)
        if self.quad < 1:
            raise ValueError(f"quad must be >= 1, got {quad}")
        self.radius = int(math.ceil(4.0 * self.sigma_px)) + 1
        self._cache: Dict[Tuple[int, str, torch.dtype], Tuple[Tensor, Tensor]] = {}

    def weights(self, P: int, device: Union[str, torch.device], dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """(kern (os*Q, 2R+1), w (os*Q,)) for a P-pixel plate (R clamped to P - 1 for the reflect padding)."""
        key = (int(P), str(device), dtype)
        if key not in self._cache:
            os_, Q = self.oversample, self.quad
            R = min(self.radius, int(P) - 1)
            x, wgl = (torch.as_tensor(v, dtype=torch.float64) for v in np.polynomial.legendre.leggauss(Q))
            u = ((torch.arange(os_, dtype=torch.float64)[:, None] + (x[None, :] + 1.0) / 2.0) / os_).reshape(-1)
            w = (wgl / 2.0).repeat(os_)
            a = torch.arange(-R, R + 1, dtype=torch.float64)
            s = self.sigma_px
            k = torch.special.ndtr((u[:, None] - a[None, :]) / s) - torch.special.ndtr((u[:, None] - a[None, :] - 1.0) / s)
            k = k / k.sum(1, keepdim=True)
            self._cache[key] = (k.to(device=device, dtype=dtype), w.to(device=device, dtype=dtype))
        return self._cache[key]

    def transmission(self, depth_px: Tensor) -> Tensor:
        """(P, P) pixel depth map (rad) -> (P*os, P*os) complex cell-averaged transmission."""
        if depth_px.dim() != 2 or depth_px.shape[0] != depth_px.shape[1]:
            raise ValueError(f"expected a square (P, P) depth map, got {tuple(depth_px.shape)}")
        P = depth_px.shape[-1]
        if P < 2:
            return torch.polar(torch.ones_like(depth_px), depth_px).repeat_interleave(
                self.oversample, 0).repeat_interleave(self.oversample, 1)
        kern, w = self.weights(P, depth_px.device, depth_px.dtype)
        return _RoundedCellAverage.apply(depth_px, kern, w, self.oversample, self.quad)

    def __call__(self, k: int, phi: Tensor) -> Tensor:
        os_ = self.oversample
        n = phi.shape[-1]
        if phi.dim() != 2 or phi.shape[0] != n or n % os_:
            raise ValueError(f"expected a (P*os, P*os) depth map with os={os_}, got {tuple(phi.shape)}")
        P = n // os_
        pix = phi[::os_, ::os_]
        if os_ > 1 and not torch.equal(phi.detach().reshape(P, os_, P, os_),
                                       pix.detach()[:, None, :, None].expand(P, os_, P, os_)):
            raise ValueError("RoundedEdges needs the unblurred, nearest-upsampled depth map: set "
                             "DeviceDraw.edge_sigma_px = 0 when using it as plate_fn")
        return self.transmission(pix)

    def __repr__(self) -> str:
        return f"RoundedEdges(sigma_px={self.sigma_px}, oversample={self.oversample}, quad={self.quad})"


# ------------------------------------------------------------------------------------------------
# static device draws
# ------------------------------------------------------------------------------------------------

def plate_stacks(system: Any) -> List[PlateStack]:
    """The PlateStacks of ``system`` in draw order (see "Multi-stack protocol" in the module docstring)."""
    if isinstance(system, PlateStack):
        return [system]
    fn = getattr(system, "plate_stacks", None)
    if callable(fn):
        stacks = list(fn())
    elif isinstance(system, nn.Module):
        stacks = [m for m in system.modules() if isinstance(m, PlateStack)]
    else:
        stacks = []
    for s in stacks:
        if not isinstance(s, PlateStack):
            raise TypeError(f"plate_stacks() must return PlateStack modules, got {type(s).__name__}")
    return stacks


def _n_lift(system: Any) -> int:
    n = getattr(system, "N_lift", None)
    if n is None:
        n = getattr(getattr(system, "encoder", None), "N_lift", None)
    if n is None:
        raise ValueError("encoder noise needs the system's lifted input count (system.N_lift or system.encoder.N_lift)")
    return int(n)


def _design_wavelength(system: Any, stacks: Sequence[PlateStack]) -> float:
    cfg = getattr(system, "cfg", None)
    if cfg is not None and getattr(cfg, "wavelength", None) is not None:
        return float(cfg.wavelength)
    if stacks:
        return float(stacks[0].cfg.wavelength)
    raise ValueError("cannot find the design wavelength (system.cfg.wavelength)")


def sample_draw(noise: Optional[NoiseConfig], system: Any, generator: Optional[torch.Generator],
                scale: float = 1.0) -> DeviceDraw:
    """Sample one fabricated / assembled device (static errors), every severity multiplied by ``scale``.

    Models: see the table in the module docstring. Fields of inactive sources stay ``None`` / 0, so an ideal
    config gives a draw that reproduces the noise-free system exactly. Consumes one value from ``generator``.
    ``phase_noise`` is placed on its stack's device and real dtype; the small tensors stay on the CPU in
    float64 (``enc_gain`` complex128).
    """
    noise = _check_noise(noise)
    scale = float(scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"scale must be finite and >= 0, got {scale}")
    sev = {f: float(getattr(noise, f)) * scale for f in STATIC_FIELDS}
    b = base_seed(generator)
    gdev = generator.device if generator is not None else torch.device("cpu")

    def sub(*keys: Union[int, str]) -> torch.Generator:
        return make_generator(derive_seed(b, *keys), gdev)

    stacks = plate_stacks(system)
    d_wl: Optional[float] = None
    if sev["wavelength_drift"] > 0.0:
        d_wl = sev["wavelength_drift"] * float(_upm1((1,), sub("wavelength"))[0])
    edge = sev["edge_rounding"]
    cell_edges = edge > 0.0 and noise.edge_model == "cell"
    edge_px = 0.0 if cell_edges else edge                   # "blur": the DESIGN step-4 sample blur

    level_cache: Dict[int, Tensor] = {}
    stack_draws: List[DeviceDraw] = []
    for i, st in enumerate(stacks):
        sd = DeviceDraw(edge_sigma_px=edge_px)
        if cell_edges:
            sd.plate_fn = RoundedEdges(edge, int(st.os))
        K, P, L = int(st.K), int(st.P), int(st.levels)
        if K > 0:
            if sev["etch_sigma"] > 0.0:
                pn = sev["etch_sigma"] * _randn((K, P, P), sub("etch", i))
                sd.phase_noise = pn.to(device=st.phases.device, dtype=st.phases.dtype)
            if sev["shift_px"] > 0.0:
                sd.shifts = (sev["shift_px"] * _upm1((K, 2), sub("shift", i))).cpu()
            if sev["rotation_mrad"] > 0.0:
                sd.rotations = (1e-3 * sev["rotation_mrad"] * _upm1((K,), sub("rotation", i))).cpu()
            if sev["level_offset"] > 0.0:
                if L > 0:
                    if L not in level_cache:
                        level_cache[L] = (sev["level_offset"] * _upm1((L,), sub("level", L))).cpu()
                    sd.level_offsets = level_cache[L]
                else:
                    warnings.warn("level_offset has no effect on continuous plates (levels == 0)", stacklevel=2)
        if sev["gap_rel"] > 0.0:
            sd.gap_scale = (1.0 + sev["gap_rel"] * _upm1((K + 1,), sub("gap", i))).cpu()
        if d_wl is not None:
            sd.wavelength = float(st.cfg.wavelength) + d_wl
        stack_draws.append(sd)

    enc_gain: Optional[Tensor] = None
    if sev["enc_amp_sigma"] > 0.0 or sev["enc_phase_sigma"] > 0.0:
        n_lift = _n_lift(system)
        amp = 1.0 + sev["enc_amp_sigma"] * _randn((n_lift,), sub("enc_amp"))
        ph = sev["enc_phase_sigma"] * _randn((n_lift,), sub("enc_phase"))
        enc_gain = torch.complex(amp * torch.cos(ph), amp * torch.sin(ph)).cpu()
    ref = 0.0
    if sev["ref_phase_sigma"] > 0.0:
        ref = sev["ref_phase_sigma"] * float(_randn((1,), sub("ref"))[0])

    if len(stack_draws) == 1:
        draw = stack_draws[0]
        draw.enc_gain = enc_gain
        draw.ref_offset = ref
        return draw
    top = DeviceDraw(edge_sigma_px=edge_px, enc_gain=enc_gain, ref_offset=ref, stack_draws=stack_draws or None)
    if d_wl is not None:
        top.wavelength = _design_wavelength(system, stacks) + d_wl
    return top


def _rms(ts: Sequence[Tensor]) -> float:
    x = torch.cat([t.detach().reshape(-1).to(device="cpu", dtype=torch.float64) for t in ts])
    return float(x.pow(2).mean().sqrt()) if x.numel() else 0.0


def draw_summary(draw: Optional[DeviceDraw], design_wavelength: Optional[float] = None) -> Dict[str, float]:
    """Scalar RMS summary of a draw's active fields (for per-draw Monte Carlo records)."""
    if draw is None:
        return {}
    parts = [draw] + list(draw.stack_draws or [])
    seen: set = set()

    def collect(attr: str) -> List[Tensor]:
        out = []
        for p in parts:
            t = getattr(p, attr)
            if t is not None and id(t) not in seen:
                seen.add(id(t))
                out.append(torch.as_tensor(t))
        return out

    out: Dict[str, float] = {}
    for attr, key, fn in (("phase_noise", "etch_rms_rad", None), ("level_offsets", "level_offset_rms_rad", None),
                          ("shifts", "shift_rms_px", None), ("rotations", "rotation_rms_mrad", 1e3),
                          ("gap_scale", "gap_dev_rms", "minus1")):
        ts = collect(attr)
        if not ts:
            continue
        if fn == "minus1":
            ts = [t.to(torch.float64) - 1.0 for t in ts]
        v = _rms(ts)
        out[key] = v * fn if isinstance(fn, float) else v
    wl = draw.wavelength
    if wl is None:
        wl = next((p.wavelength for p in parts if p.wavelength is not None), None)
    if wl is not None and design_wavelength is not None:
        out["wavelength_offset_nm"] = (float(wl) - float(design_wavelength)) * 1e9
    edge_fn = next((p.plate_fn for p in parts if isinstance(p.plate_fn, RoundedEdges)), None)
    if edge_fn is not None:
        out["edge_sigma_px"] = edge_fn.sigma_px
    elif float(draw.edge_sigma_px) > 0.0:
        out["edge_sigma_px"] = float(draw.edge_sigma_px)
    if draw.enc_gain is not None:
        g = torch.as_tensor(draw.enc_gain).to(device="cpu", dtype=torch.complex128)
        out["enc_amp_rms"] = _rms([g.abs() - 1.0])
        out["enc_phase_rms_rad"] = _rms([torch.angle(g)])
    if not torch.is_tensor(draw.ref_offset) and float(draw.ref_offset) != 0.0:
        out["ref_offset_rad"] = float(draw.ref_offset)
    return out


# ------------------------------------------------------------------------------------------------
# dynamic noise: input DAC, homodyne detector
# ------------------------------------------------------------------------------------------------

def dac_levels(bits: int, signed: bool) -> int:
    """Positive DAC levels Q: ``2^(b-1) - 1`` (signed, codes -Q..Q) or ``2^b - 1`` (non-negative, codes 0..Q)."""
    bits = int(bits)
    q = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    if q < 1:
        raise ValueError(f"a {'signed' if signed else 'non-negative'} DAC needs more than {bits} bit(s)")
    return q


def apply_dac(z: Tensor, bits: int, signed: Optional[bool] = None) -> Tensor:
    """Per-vector absmax DAC on the last axis: ``z_q = a round(Q z / a) / Q``, ``a = max_j |z_j|``.

    ``Q = dac_levels(bits, signed)``. ``signed=None`` infers the DAC type from the data (non-negative if no
    entry of the whole tensor is negative, e.g. pair rails). A non-negative DAC clips negative inputs to 0.
    All-zero vectors stay zero. ``bits <= 0`` returns ``z`` unchanged. Straight-through gradient (identity).
    """
    bits = int(bits)
    if bits <= 0:
        return z
    if torch.is_complex(z):
        raise TypeError("apply_dac expects real lifted inputs")
    zd = z.detach()
    if signed is None:
        signed = bool((zd < 0).any())
    Q = dac_levels(bits, bool(signed))
    a = zd.abs().amax(dim=-1, keepdim=True)
    lit = a > 0
    a_safe = torch.where(lit, a, torch.ones_like(a))
    k = torch.round(zd / a_safe * Q).clamp_(-Q if signed else 0, Q)
    zq = torch.where(lit, k * a_safe / Q, torch.zeros_like(zd))
    return zq + (z - zd)


def quantize_midrise(y: Tensor, full_scale: float, bits: int) -> Tensor:
    """Uniform mid-rise ADC with ``2^b`` codes on ``[-R, R]``.

    Clip to ``+-R``, ``Delta = 2 R / 2^b``, code ``k = clamp(floor(y / Delta), -2^(b-1), 2^(b-1) - 1)``, output
    ``(k + 1/2) Delta`` (no zero code; outputs symmetric). Without overload the error is ~uniform with variance
    ``Delta^2 / 12``. Straight-through gradient inside the range, zero outside (the clip). ``bits <= 0``:
    identity.
    """
    bits = int(bits)
    if bits <= 0:
        return y
    if bits > _MAX_ADC_BITS:
        raise ValueError(f"bits must be <= {_MAX_ADC_BITS}, got {bits}")
    R = float(full_scale)
    if not (math.isfinite(R) and R > 0.0):
        raise ValueError(f"ADC full scale must be finite and > 0, got {R}")
    half = 1 << (bits - 1)
    delta = 2.0 * R / float(1 << bits)
    yc = y.clamp(-R, R)
    k = torch.floor(yc.detach() / delta).clamp_(-half, half - 1)
    return (k + 0.5) * delta + (yc - yc.detach())


class DetectorNoise:
    """Dynamic homodyne readout noise, calibrated on clean complex mode amplitudes ``c_calib`` (…, M).

    ``__call__(c, generator)`` maps complex ``c`` (…, M) in optical units to the noisy in-phase readout (…, M) in
    the same units (equations and the shot-noise derivation in the module docstring). Calibration:
    ``g = photons / mean|c_calib|^2`` (1 if ``photons == 0``) and the ADC full scale
    ``R = adc_clip * RMS(Re(sqrt(g) c_calib))`` in sqrt-photon units. Without photons, ADC or jitter the call
    returns ``Re(c)`` exactly. Each call takes one value from ``generator`` and draws the jitter and the
    shot+read noise from separate derived streams (common random numbers across configs).

    Attributes: ``g``, ``sqrt_g``, ``calib_power`` (``mean|c_calib|^2``), ``rms_clean`` (sqrt-photon units),
    ``full_scale`` / ``delta`` (ADC, sqrt-photon units, ``None`` without ADC), ``sigma`` (std of shot + read
    noise in sqrt-photon units), ``active``.
    """

    def __init__(self, noise: Optional[NoiseConfig], c_calib: Tensor):
        noise = _check_noise(noise)
        c = torch.as_tensor(c_calib).detach()
        c = c.to(torch.complex128) if torch.is_complex(c) else torch.complex(
            c.to(torch.float64), torch.zeros_like(c, dtype=torch.float64))
        if c.numel() == 0:
            raise ValueError("DetectorNoise needs a non-empty calibration batch")
        self.photons = float(noise.photons)
        self.read_noise = float(noise.read_noise) if self.photons > 0.0 else 0.0
        self.jitter = float(noise.ref_phase_jitter)
        self.adc_bits = max(0, int(noise.adc_bits))
        self.adc_clip = float(noise.adc_clip)
        self.calib_power = float((c.real.square() + c.imag.square()).mean())
        if self.photons > 0.0:
            if not self.calib_power > 0.0:
                raise ValueError("the calibration outputs carry no power: cannot set the photon scale")
            self.g = self.photons / self.calib_power
        else:
            self.g = 1.0
        self.sqrt_g = math.sqrt(self.g)
        self.rms_clean = math.sqrt(float(c.real.square().mean())) * self.sqrt_g
        self.full_scale: Optional[float] = None
        self.delta: Optional[float] = None
        if self.adc_bits > 0:
            if not self.rms_clean > 0.0:
                raise ValueError("the clean calibration readout is zero: cannot set the ADC full scale")
            self.full_scale = self.adc_clip * self.rms_clean
            self.delta = 2.0 * self.full_scale / float(1 << self.adc_bits)
        self.sigma = math.sqrt(0.25 + self.read_noise ** 2) if self.photons > 0.0 else 0.0
        self.active = self.photons > 0.0 or self.jitter > 0.0 or self.adc_bits > 0

    def __call__(self, c: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
        if not torch.is_complex(c):
            c = torch.complex(c, torch.zeros_like(c))
        if not self.active:
            return c.real.contiguous()
        rdt = c.real.dtype
        b = base_seed(generator)
        gdev = generator.device if generator is not None else c.device
        a_re = c.real * self.sqrt_g
        if self.jitter > 0.0:
            th = self.jitter * _randn(tuple(c.shape[:-1]) + (1,), make_generator(derive_seed(b, "jitter"), gdev))
            th = th.to(device=c.device, dtype=rdt)
            y = a_re * torch.cos(th) + (c.imag * self.sqrt_g) * torch.sin(th)      # Re(alpha e^{-i theta})
        else:
            y = a_re
        if self.sigma > 0.0:
            n = _randn(tuple(c.shape), make_generator(derive_seed(b, "shot_read"), gdev))
            y = y + self.sigma * n.to(device=c.device, dtype=rdt)
        if self.adc_bits > 0:
            y = quantize_midrise(y, self.full_scale, self.adc_bits)
        return y / self.sqrt_g

    def __repr__(self) -> str:
        return (f"DetectorNoise(photons={self.photons}, g={self.g:.4g}, read_noise={self.read_noise}, "
                f"jitter={self.jitter}, adc_bits={self.adc_bits}, full_scale={self.full_scale})")


# ------------------------------------------------------------------------------------------------
# Monte Carlo
# ------------------------------------------------------------------------------------------------

@dataclass
class _EvalSet:
    """Lifted inputs and targets of one metric, split into calibration and held-out parts (float64)."""

    z_cal: Tensor
    z_ev: Tensor
    t_cal: Tensor
    t_ev: Tensor


def _split(B: int, frac: float, seed: int, device: torch.device) -> Tuple[Tensor, Tensor]:
    n_cal = int(round(B * float(frac)))
    if n_cal < 1 or n_cal > B - 1:
        raise ValueError(f"cannot split {B} vectors with calib_frac={frac}: need >= 1 calibration and >= 1 "
                         f"held-out vector")
    perm = torch.randperm(B, generator=make_generator(seed)).to(device)
    return perm[:n_cal], perm[n_cal:]


def _make_set(system: Any, X: Tensor, W: Tensor, frac: float, seed: int) -> _EvalSet:
    cal, ev = _split(X.shape[0], frac, seed, X.device)
    Xc, Xe = X[cal], X[ev]
    zc = system.lift(Xc).to(torch.float64)
    ze = system.lift(Xe).to(torch.float64)
    return _EvalSet(zc, ze, Xc @ W.T, Xe @ W.T)


def _effective(system: Any, draw: Optional[DeviceDraw], chunk: int) -> Tensor:
    """``system.effective_matrix(draw, complex=True[, chunk])`` (M, N_lift), detached."""
    fn = system.effective_matrix
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    takes_chunk = "chunk" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    C = fn(draw, complex=True, chunk=chunk) if takes_chunk else fn(draw, complex=True)
    if not torch.is_complex(C):
        raise TypeError("system.effective_matrix(complex=True) must return a complex tensor")
    return C.detach()


def _readout(z: Tensor, Cr: Tensor, Ci: Tensor) -> Tensor:
    """Fast path ``c = z C^T`` (complex128) for real lifted inputs z (B, N_lift)."""
    return torch.complex(z @ Cr.T, z @ Ci.T)


def _fit_gain(y: Tensor, t: Tensor, mode: str, s0: Optional[Gain]) -> Gain:
    """Detector gains for readout ``y`` and target ``t`` (B, M) under a recalibration ``mode``.

    ``"none"`` -> ``s0``; ``"scale"`` -> ``alpha * s0`` with the LS ``alpha`` (global LS scale if ``s0`` is a float
    or None); ``"per_channel"`` -> per-output LS gains (M,).
    """
    if mode == "none":
        if s0 is None:
            raise ValueError("recalibrate='none' needs the design gains")
        return s0
    if mode == "per_channel":
        return per_channel_scale(y, t)
    if mode != "scale":
        raise ValueError(f"unknown recalibration mode {mode!r}")
    per = torch.is_tensor(s0)
    p = y * s0 if per else y
    den = float((p * p).sum())
    alpha = float((p * t).sum()) / den if den > 0.0 else 0.0
    return alpha * s0 if per else alpha


def _rel_err(y: Tensor, t: Tensor, s: Gain) -> float:
    den = float(torch.linalg.norm(t))
    if den == 0.0:
        return float("inf")
    return float(torch.linalg.norm(y * s - t)) / den


def _gain_value(s: Gain) -> Union[float, List[float]]:
    return s.tolist() if torch.is_tensor(s) else float(s)


def _gain_scalar(s: Gain) -> float:
    return float(s.mean()) if torch.is_tensor(s) else float(s)


def _dac_signed(system: Any) -> Optional[bool]:
    enc = getattr(system, "encoder", None)
    encoding = getattr(enc, "encoding", None) or getattr(getattr(system, "cfg", None), "encoding", None)
    return {"signed": True, "pair": False}.get(encoding)


def _efficiency(z: Tensor, c: Tensor, enc_gain: Optional[Tensor]) -> Tuple[float, float]:
    """``eta = sum|c|^2 / ||u0||^2`` and ``eta_signal = sum Re(c)^2 / ||u0||^2`` with ``||u0||^2 = sum |g_j z_j|^2``."""
    w = z.square()
    if enc_gain is not None:
        g = torch.as_tensor(enc_gain).to(device=z.device, dtype=torch.complex128)
        w = w * (g.real.square() + g.imag.square())
    p_in = float(w.sum())
    if p_in <= 0.0:
        return float("nan"), float("nan")
    return float((c.real.square() + c.imag.square()).sum()) / p_in, float(c.real.square().sum()) / p_in


def _fast_path_deviation(system: Any, draw: Optional[DeviceDraw], z: Tensor, Cr: Tensor, Ci: Tensor) -> float:
    """max |c_field - c_fast| / max |c_fast| for inputs z through ``system.forward`` and the fast path."""
    c_fast = _readout(z, Cr, Ci)
    c_field = system.forward(z, draw=draw, return_complex=True).to(torch.complex128)
    ref = float(c_fast.abs().max())
    dev = float((c_field - c_fast).abs().max())
    return dev / ref if ref > 0.0 else dev


@torch.no_grad()
def monte_carlo(system: Any, W: Tensor, X_eval: Optional[Tensor], noise: Optional[NoiseConfig], draws: int,
                generator: Optional[torch.Generator], gain: str = "global", calib_frac: float = 0.5,
                chunk: int = 64, n_probe: int = 2048, first_draw: int = 0, validate: int = 0,
                log: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
    """Monte Carlo over device draws with dynamic noise (procedure in the module docstring).

    Args:
        system: optical system (OpticalSystem or any architecture following its protocol: ``lift``,
            ``target_lift``, ``effective_matrix(draw, complex=True)``, ``forward(z, draw, return_complex)``).
        W: target (M, N). X_eval: activations (B, N) or ``None`` (only Gaussian probes).
        noise: severities (``None`` = ideal). draws: number of device draws (>= 32 for G2).
        generator: seeds everything (one value is drawn from it).
        gain: design detector gains, "global" or "per_channel" (the compiler's ``CompileConfig.gain``).
        calib_frac: fraction of each evaluation set used to calibrate the detector and refit gains.
        chunk: unit-vector probes per batch in ``effective_matrix``. n_probe: Gaussian probe vectors.
        first_draw: index of the first draw (draw d is reproducible on its own: resume / split runs).
        validate: per draw, check the fast path against ``system.forward`` on this many held-out vectors
            (record ``fastpath_rel_dev``).
        log: optional progress callback.

    Returns:
        ``{"per_draw": [record, ...], "act": summarize_mc, "matrix": summarize_mc, "static_fro": summarize_mc,
        "noise_free": {...}, "settings": {...}}``. A record holds ``draw``, ``seed`` (of the draw's static
        generator), ``act_err`` (None without X_eval), ``matrix_err``, ``static_fro``, ``scale_*`` (gain; mean
        gain when per-channel), ``eta`` / ``eta_signal`` (clean, DAC'd held-out inputs of the main set),
        ``photon_scale`` and ``adc_full_scale`` (main set; sqrt-photon units), a ``draw_summary``, ``seconds``.
        ``noise_free`` holds the ideal system's errors and design gains in the same metrics (on the same
        held-out halves, so they can differ slightly from the compiler's full-set numbers).

    Cost: one effective-matrix extraction for the reference plus one per draw if any static source is
    active. Measured on an idle RX 7900 XTX at arch A, P = 576, K = 4, 576 x 576, complex64, X_eval
    2048 x 576: 2.5 s set-up, 2.8 s per ``glass_nominal`` draw, 0.08 s per dynamic-only draw, 5.0 GB peak.
    """
    noise = _check_noise(noise)
    if gain not in GAIN_MODES:
        raise ValueError(f"gain must be one of {GAIN_MODES}, got {gain!r}")
    draws, first_draw, validate, n_probe = int(draws), int(first_draw), int(validate), int(n_probe)
    if draws < 0 or first_draw < 0 or validate < 0:
        raise ValueError("draws, first_draw and validate must be >= 0")
    if not 0.0 < float(calib_frac) < 1.0:
        raise ValueError(f"calib_frac must be in (0, 1), got {calib_frac}")
    t_start = time.perf_counter()
    b = base_seed(generator)
    f64 = torch.float64

    C0 = _effective(system, None, chunk)
    dev = C0.device
    M, N_lift = C0.shape
    W64 = torch.as_tensor(W).detach().to(device=dev, dtype=f64)
    if W64.dim() != 2 or W64.shape[0] != M:
        raise ValueError(f"W must be (M={M}, N), got {tuple(W64.shape)}")
    N = W64.shape[1]
    W_lift = system.target_lift(W64).to(device=dev, dtype=f64)
    if tuple(W_lift.shape) != (M, N_lift):
        raise ValueError(f"target_lift(W) is {tuple(W_lift.shape)}, the effective matrix is {(M, N_lift)}")
    signed = _dac_signed(system)
    design_mode = "scale" if gain == "global" else "per_channel"

    sets: Dict[str, _EvalSet] = {}
    if X_eval is not None:
        X = torch.as_tensor(X_eval).detach().to(device=dev, dtype=f64)
        if X.dim() != 2 or X.shape[1] != N:
            raise ValueError(f"X_eval must be (B, N={N}), got {tuple(X.shape)}")
        sets["act"] = _make_set(system, X, W64, calib_frac, derive_seed(b, "split", "act"))
    Xp = _randn((n_probe, N), make_generator(derive_seed(b, "probes"))).to(dev)
    sets["matrix"] = _make_set(system, Xp, W64, calib_frac, derive_seed(b, "split", "matrix"))
    main = "act" if "act" in sets else "matrix"
    bits = int(noise.enc_bits)
    dac = {k: (apply_dac(es.z_cal, bits, signed), apply_dac(es.z_ev, bits, signed)) for k, es in sets.items()}

    # ---- noise-free reference: design gains s_0 and errors of the ideal system --------------------
    Cr0, Ci0 = C0.real.to(f64), C0.imag.to(f64)
    s0: Dict[str, Gain] = {}
    noise_free: Dict[str, Any] = {"act_err": None}
    for k, es in sets.items():
        s0[k] = _fit_gain(es.z_cal @ Cr0.T, es.t_cal, design_mode, None)
        noise_free[f"{k}_err"] = _rel_err(es.z_ev @ Cr0.T, es.t_ev, s0[k])
        noise_free[f"scale_{k}"] = _gain_value(s0[k])
    s0["fro"] = _fit_gain(Cr0.T, W_lift.T, design_mode, None)
    noise_free["static_fro"] = _rel_err(Cr0.T, W_lift.T, s0["fro"])
    noise_free["scale_fro"] = _gain_value(s0["fro"])
    eta0 = _efficiency(sets[main].z_ev, _readout(sets[main].z_ev, Cr0, Ci0), None)
    noise_free["eta"], noise_free["eta_signal"] = eta0
    noise_free["imag_frac"] = 1.0 - eta0[1] / eta0[0] if eta0[0] > 0.0 else float("nan")

    # ---- device draws ------------------------------------------------------------------------------
    static_on = static_active(noise)
    wl0 = _design_wavelength(system, plate_stacks(system))
    per_draw: List[Dict[str, Any]] = []
    for d in range(first_draw, first_draw + draws):
        t0 = time.perf_counter()
        seed_d = derive_seed(b, "static", d)
        draw = sample_draw(noise, system, make_generator(seed_d)) if static_on else None
        C = _effective(system, draw, chunk) if static_on else C0
        Cr, Ci = C.real.to(f64), C.imag.to(f64)
        rec: Dict[str, Any] = {"draw": d, "seed": seed_d, "act_err": None}
        for k, es in sets.items():
            zc, ze = dac[k]
            cc, ce = _readout(zc, Cr, Ci), _readout(ze, Cr, Ci)
            det = DetectorNoise(noise, cc)
            yc = det(cc, make_generator(derive_seed(b, "detector", d, k, "cal")))
            ye = det(ce, make_generator(derive_seed(b, "detector", d, k, "eval")))
            s = _fit_gain(yc, es.t_cal, noise.recalibrate, s0[k])
            rec[f"{k}_err"] = _rel_err(ye, es.t_ev, s)
            rec[f"scale_{k}"] = _gain_scalar(s)
            if k == main:
                rec["eta"], rec["eta_signal"] = _efficiency(ze, ce, None if draw is None else draw.enc_gain)
                rec["photon_scale"] = det.g
                rec["adc_full_scale"] = det.full_scale
                if validate > 0:
                    rec["fastpath_rel_dev"] = _fast_path_deviation(system, draw, ze[:validate], Cr, Ci)
        sf = _fit_gain(Cr.T, W_lift.T, noise.recalibrate, s0["fro"])
        rec["static_fro"] = _rel_err(Cr.T, W_lift.T, sf)
        rec["scale_fro"] = _gain_scalar(sf)
        rec.update(draw_summary(draw, wl0))
        rec["seconds"] = time.perf_counter() - t0
        per_draw.append(rec)
        if log is not None:
            act = "-" if rec["act_err"] is None else f"{rec['act_err']:.4g}"
            log(f"mc draw {d} ({d - first_draw + 1}/{draws}): act {act}, matrix {rec['matrix_err']:.4g}, "
                f"static_fro {rec['static_fro']:.4g} ({rec['seconds']:.1f} s)")

    def col(key: str) -> List[float]:
        return [r[key] for r in per_draw if r.get(key) is not None]

    return {
        "per_draw": per_draw,
        "act": summarize_mc(col("act_err")),
        "matrix": summarize_mc(col("matrix_err")),
        "static_fro": summarize_mc(col("static_fro")),
        "noise_free": noise_free,
        "settings": {
            "draws": draws, "first_draw": first_draw, "base_seed": b, "gain": gain,
            "recalibrate": noise.recalibrate, "calib_frac": float(calib_frac), "n_probe": n_probe,
            "n_calib_act": int(sets["act"].z_cal.shape[0]) if "act" in sets else 0,
            "n_eval_act": int(sets["act"].z_ev.shape[0]) if "act" in sets else 0,
            "static_active": static_on, "dynamic_active": dynamic_active(noise),
            "dac_signed": signed, "seconds": time.perf_counter() - t_start,
        },
    }


# ------------------------------------------------------------------------------------------------
# sweeps and presets
# ------------------------------------------------------------------------------------------------

def severity_sweep(field: str, values: Sequence[Any], base: Optional[NoiseConfig] = None) -> List[NoiseConfig]:
    """One-at-a-time sweep: copies of ``base`` (default ideal) with ``field`` set to each value (type-checked)."""
    spec = {f.name: f for f in fields(NoiseConfig)}
    if field not in spec:
        raise KeyError(f"unknown NoiseConfig field {field!r}; expected one of {sorted(spec)}")
    base = NoiseConfig() if base is None else base
    default = spec[field].default
    out: List[NoiseConfig] = []
    for v in values:
        if isinstance(default, bool):
            v = bool(v)
        elif isinstance(default, int):
            iv = int(v)
            if iv != v:
                raise ValueError(f"NoiseConfig.{field} is an integer field, got {v!r}")
            v = iv
        elif isinstance(default, float):
            v = float(v)
        elif isinstance(default, str):
            v = str(v)
        out.append(_check_noise(dataclasses.replace(base, **{field: v})))
    return out


#: Severity grid per source over the plan section 7 ranges (as in configs/noise_g2.yaml).
PLAN_SWEEPS: Dict[str, List[Any]] = {
    "etch_sigma": [0.01, 0.02, 0.05, 0.1, 0.2],
    "level_offset": [0.05, 0.1, 0.2, 0.3],
    "shift_px": [0.1, 0.25, 0.5, 1.0],
    "rotation_mrad": [0.25, 0.5, 1.0, 2.0],
    "gap_rel": [0.0025, 0.005, 0.01, 0.02],
    "wavelength_drift": [0.05e-9, 0.1e-9, 0.25e-9, 0.5e-9],
    "edge_rounding": [0.05, 0.1, 0.2, 0.3],
    "enc_amp_sigma": [0.005, 0.01, 0.02, 0.05],
    "enc_phase_sigma": [0.01, 0.02, 0.05, 0.1],
    "enc_bits": [8, 6, 4],
    "photons": [1e4, 1e3, 1e2],
    "read_noise": [0.5, 1.0, 2.0],
    "adc_bits": [8, 6, 4],
    "ref_phase_sigma": [0.02, 0.05, 0.1, 0.2],
    "ref_phase_jitter": [0.02, 0.05, 0.1, 0.2],
}

_GLASS_STATIC = dict(etch_sigma=0.05, level_offset=0.05, shift_px=0.2, rotation_mrad=0.5, gap_rel=0.005,
                     wavelength_drift=0.2e-9, edge_rounding=0.1, enc_amp_sigma=0.01, enc_phase_sigma=0.02,
                     ref_phase_sigma=0.05)
_GLASS_DYNAMIC = dict(enc_bits=6, photons=1000.0, read_noise=0.3, adc_bits=8, ref_phase_jitter=0.02)

#: Named noise corners. Treat as read-only; ``preset(name, **overrides)`` returns a private copy.
#:
#: Assumptions for ``glass_nominal`` (multi-level etched fused silica, n = 1.4507 at 940 nm, so a 2 pi step is
#: lam / (n - 1) = 2.09 um deep; pitch 4 lam = 3.76 um; P = 576 plate, 2.17 mm wide):
#:
#: * etch 0.05 rad: 17 nm RMS random depth error per pixel (about 1-2 % RIE depth non-uniformity).
#: * level offset 0.05 rad: 17 nm systematic depth error per level (about 2 % calibration error on the
#:   1.04 um deepest binary step).
#: * shift 0.2 px: 0.75 um, active alignment to under 1 um.
#: * rotation 0.5 mrad: the plate corner moves 0.77 um (about 0.2 px), consistent with the shift.
#: * gap 0.5 %: about 43 um at d_unit = 8.7 mm (precision spacers).
#: * lambda drift 0.2 nm: a DFB laser held to about +-2 K without wavelength locking.
#: * edge 10 % of pitch: 0.38 um rounding (lithography plus RIE).
#: * encoder: 6-bit effective modulator resolution, 1 % amplitude and 0.02 rad phase residuals after a
#:   static calibration.
#: * readout: 1000 photons per detection; read noise 0.3 (0.6x the shot noise), a good balanced
#:   transimpedance receiver; 8-bit ADC.
#: * reference: static LO phase residual 0.05 rad and dynamic jitter 0.02 rad (a locked interferometer).
#:
#: The other presets:
#:
#: * ``glass_static`` / ``glass_dynamic`` split ``glass_nominal`` into its per-device and per-inference parts.
#: * ``g2_corner`` is the realistic corner of configs/noise_g2.yaml (the G2 evidence run); keep the two in
#:   sync.
#: * ``plan_upper`` takes the upper end of every plan section 7 range, as a stress corner.
PRESETS: Dict[str, NoiseConfig] = {
    "ideal": NoiseConfig(),
    "glass_nominal": NoiseConfig(**_GLASS_STATIC, **_GLASS_DYNAMIC),
    "glass_static": NoiseConfig(**_GLASS_STATIC),
    "glass_dynamic": NoiseConfig(**_GLASS_DYNAMIC),
    "g2_corner": NoiseConfig(etch_sigma=0.05, level_offset=0.05, shift_px=0.25, rotation_mrad=0.5, gap_rel=0.005,
                             wavelength_drift=1.0e-10, edge_rounding=0.1, enc_bits=8, enc_amp_sigma=0.01,
                             enc_phase_sigma=0.02, ref_phase_sigma=0.05, photons=1000.0, read_noise=0.5,
                             adc_bits=8, ref_phase_jitter=0.02),
    "plan_upper": NoiseConfig(etch_sigma=0.2, level_offset=0.3, shift_px=1.0, rotation_mrad=2.0, gap_rel=0.02,
                              wavelength_drift=0.5e-9, edge_rounding=0.3, enc_bits=4, enc_amp_sigma=0.05,
                              enc_phase_sigma=0.1, ref_phase_sigma=0.2, photons=100.0, read_noise=2.0,
                              adc_bits=4, ref_phase_jitter=0.2),
}


def preset(name: str, **overrides: Any) -> NoiseConfig:
    """A copy of ``PRESETS[name]`` with optional field overrides."""
    if name not in PRESETS:
        raise KeyError(f"unknown noise preset {name!r}; expected one of {sorted(PRESETS)}")
    return _check_noise(dataclasses.replace(PRESETS[name], **overrides))
