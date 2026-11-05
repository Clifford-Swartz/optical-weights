"""Phase-plate stack and the full optical block, architecture A (DESIGN.md sections 1 and 3; plan 3, 5.2, 7).

Model
-----
::

    u0    = E_g z                       encoder: unit-energy disjoint top-hats, per-input gain g
    v_k   = P(d_{k-1}) u_{k-1}          field incident on plate k (k = 1..K), angular spectrum
    u_k   = t_k * v_k                   t_k = exp(i phi_fab,k) inside the plate region, 0 outside
    u_out = P(d_K) u_K                  field at the detector plane
    c     = D u_out,   y = Re(c)        homodyne readout (orthonormal reference modes r_k)

so ``C = D T E`` with ``T = P(d_K) prod_k diag(t_k) P(d_{k-1})`` and ``W_opt = Re(C)`` (M x N_lift).
The map is linear in z, so ``system(z) == z @ W_opt.T`` (tests/test_linearity.py).

Plate transmission: DeviceDraw application order (``PlateStack.transmission``)
-----------------------------------------------------------------------------
1. ``phi_q = quantize_phase(phi_k, L, beta)`` wrapped to [0, 2 pi): the etch depth in phase units.
   For ``beta == 1`` the value is exactly ``l * Delta`` (``l`` = level index, ``Delta = 2 pi / L``) with a
   straight-through gradient of 1; ``levels == 0`` or ``beta == 0`` gives the continuous wrapped phase.
2. ``+ level_offsets[l]`` (levels > 0 only) ``+ phase_noise[k]``.
3. ``* lambda_design / lambda_operating`` (etch depth fixed, phase ~ 1/lambda, dispersion ignored).
4. Nearest-neighbour upsampling to os x os samples per plate pixel; Gaussian blur of the depth map with
   ``sigma = edge_sigma_px * os`` samples (separable, truncated at ~4 sigma, reflect padding at the plate
   boundary). The wrapped map is blurred on purpose: the 2 pi wrap steps are real etch-depth steps.
5. ``t = plate_fn(k, phi) if plate_fn else exp(i phi)``; embedded in the n x n grid, zero outside the
   plate (opaque aperture).
6. Shift ``(dy, dx)`` plate pixels and rotation ``theta`` about the plate centre by bilinear resampling of
   the real and imaginary parts (``torch.nn.functional.grid_sample``, ``align_corners=False``, zeros
   outside), so the aperture moves with the plate.

Gaps are multiplied by ``gap_scale``, propagation uses the operating wavelength, ``enc_gain`` multiplies
the z columns before encoding and ``ref_offset`` is applied by the detector.

Geometry conventions: sample (row i, col j) is centred at (y, x) = (i, j) in sample units; the plate
centre is at ``off + Ps/2 - 1/2`` on both axes (``Ps = P * os``). A positive shift moves the pattern towards
larger indices (an integer-sample shift equals ``torch.roll``). A positive rotation turns the +x (column)
axis towards +y (row): ``(x, y) -> (x cos th - y sin th, x sin th + y cos th)`` about the centre (on screen,
with row 0 on top, that is clockwise; ``theta = pi/2`` equals ``torch.rot90(t, -1)``).

Memory layout: the input field and the field behind every plate vanish outside the plate's support box,
so the stack carries only that crop between planes (``Encoder.forward_box``, ``PlateStack.apply_plates``).
Each gap is one ``propagate_segment`` (pad into an owned buffer, propagate in place, crop; its backward is
the same operation with ``conj(H)``) and the last gap is fused with the readout
(``Detector.read_propagated``). Autograd therefore saves one (B, Ps, Ps) crop per plate (``pad_factor**2`` =
4x smaller than a field) and a training step peaks at ~3.1 (B, n, n) fields for K = 4 (measured, P = 576),
against ~7.6 for the naive composition. Per-plate gradient checkpointing (``grad_checkpoint``) is
supported as specified, but a checkpointed segment must keep its input crop, which is exactly what
autograd saves without it, so it only adds recomputation time (see reports/fft_benchmark.md).

Extensions beyond DESIGN.md section 3 (additive): ``wrap_quantized``, ``gaussian_blur2d``,
``default_gaps``, ``DeviceDraw.for_stack``, ``PlateStack.fab_phase/prepare/apply/apply_plates/describe``,
``OpticalSystem.plate_stacks`` and the ``chunk`` keyword of ``efficiency``. ``init="wfm"`` starts from zero
phases (the compiler's wavefront-matching routine then overwrites them).

Determinism: forward passes and phase gradients are bitwise reproducible given the seeds, on CPU and
GPU. The shift/rotation resampling uses ATen's ``grid_sample`` forward with a deterministic custom
backward, and the edge-blur padding is built from flips (the stock CUDA/ROCm backwards of both
accumulate with atomics). Two documented exceptions remain on the GPU, both differing only in the last
bits: gradients w.r.t. the inputs z (encoder gather backward), and the ATen fallback that the
resampling backward uses when a plate moves by more than ~20 samples (never for realistic draws).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import OpticsConfig
from .detect import Detector
from .encode import Encoder
from .propagate import Propagator, band_limit_frequency, propagate_segment
from .utils import complex_dtype, real_dtype

__all__ = [
    "TWO_PI",
    "quantize_phase",
    "level_indices",
    "wrap_quantized",
    "gaussian_blur2d",
    "default_gaps",
    "DeviceDraw",
    "Plate",
    "PreparedStack",
    "PlateStack",
    "OpticalSystem",
]

TWO_PI = 2.0 * math.pi
DeviceLike = Union[str, torch.device, None]
INITS = ("random", "zeros", "wfm")


# ------------------------------------------------------------------------------------------------
# phase quantisation
# ------------------------------------------------------------------------------------------------

def quantize_phase(phi: Tensor, levels: int, beta: float) -> Tensor:
    """Straight-through quantisation blend ``phi + beta * (q(phi) - phi).detach()``, ``q = Delta round(phi/Delta)``.

    ``Delta = 2 pi / levels``; ``levels == 0`` returns ``phi`` unchanged. The gradient is 1 for every
    ``beta`` (STE). The value is not wrapped. At the endpoints the value is exact: ``beta == 0`` gives
    ``phi`` and ``beta == 1`` gives exactly ``q(phi)`` (computed as ``q + (phi - phi.detach())``, which avoids
    the 1-ulp error of ``phi + (q - phi)``).
    """
    levels = int(levels)
    beta = float(beta)
    if levels <= 0 or beta == 0.0:
        return phi
    delta = TWO_PI / levels
    q = delta * torch.round(phi.detach() / delta)
    if beta == 1.0:
        return q + (phi - phi.detach())
    return phi + beta * (q - phi.detach())


def level_indices(phi: Tensor, levels: int) -> Tensor:
    """Level index ``l = round(phi / Delta) mod L`` in [0, L): uint8 for L <= 256, else int64."""
    levels = int(levels)
    if levels <= 0:
        raise ValueError(f"level_indices needs levels > 0, got {levels}")
    delta = TWO_PI / levels
    lvl = torch.remainder(torch.round(phi.detach() / delta), levels)
    return lvl.to(torch.uint8 if levels <= 256 else torch.int64)


def wrap_quantized(phi: Tensor, levels: int, beta: float) -> Tensor:
    """Step 1 of the DeviceDraw order: ``quantize_phase`` wrapped to [0, 2 pi), gradient 1.

    For ``levels > 0`` and ``beta == 1`` the value is exactly ``level_indices(phi) * Delta``, so a quantised
    plate takes exactly L distinct phase values.
    """
    levels = int(levels)
    beta = float(beta)
    if levels <= 0 or beta == 0.0:
        return torch.remainder(phi, TWO_PI)
    delta = TWO_PI / levels
    k = torch.round(phi.detach() / delta)
    if beta == 1.0:
        return torch.remainder(k, levels) * delta + (phi - phi.detach())
    return torch.remainder(phi + beta * (k * delta - phi.detach()), TWO_PI)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def _reflect_pad(x: Tensor, r: int, dim: int) -> Tensor:
    """Reflect padding (edge sample not repeated, like ``F.pad(mode="reflect")``) along ``dim``.

    Built from flips and a concatenation so that its backward is a deterministic sum (the CUDA/ROCm
    ``reflection_pad2d`` backward accumulates with atomics).
    """
    n = x.shape[dim]
    left = x.narrow(dim, 1, r).flip(dim)
    right = x.narrow(dim, n - 1 - r, r).flip(dim)
    return torch.cat([left, x, right], dim)


def gaussian_blur2d(x: Tensor, sigma: float, truncate: float = 4.0) -> Tensor:
    """Separable Gaussian blur of the last two axes, ``sigma`` in samples, reflect padding.

    Discrete kernel ``k_t ~ exp(-t^2 / (2 sigma^2))``, ``|t| <= int(truncate * sigma + 0.5)`` (scipy.ndimage's
    radius rule; identical to ``gaussian_filter(mode="mirror")``), normalised to sum 1 so constants are
    preserved. Implemented as a weighted sum of shifted slices (no convolution library call:
    deterministic forward and backward, any float dtype, no MIOpen kernel compilation on ROCm).
    """
    sigma = float(sigma)
    if sigma <= 0.0:
        return x
    H, W = x.shape[-2:]
    if H < 2 or W < 2:
        return x
    r = max(1, min(int(truncate * sigma + 0.5), H - 1, W - 1))
    t = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).tolist()
    yp = _reflect_pad(x, r, x.dim() - 1)
    y = sum(k[i] * yp[..., :, i:i + W] for i in range(2 * r + 1))
    yp = _reflect_pad(y, r, x.dim() - 2)
    return sum(k[i] * yp[..., i:i + H, :] for i in range(2 * r + 1))


class _BilinearResample(torch.autograd.Function):
    """``grid_sample(bilinear, zeros, align_corners=False)`` with a deterministic input gradient.

    Forward is ATen's ``grid_sample``. Its CUDA/ROCm backward scatters with atomic adds, so gradients
    would differ in the last bits between runs. Here the adjoint (bilinear splatting) is computed as a
    sum over the integer offsets ``(u, v)`` between each output sample p and the input samples it reads:
    ``grad_in[p + (u, v)] += w_uv(p) * grad_out[p]``, using slices and products only. The weights are
    rebuilt from the grid with ATen's unnormalisation ``ix = ((gx + 1) W - 1) / 2``. When the offsets span
    more than ``_MAX_OFFSETS`` pairs (displacements of many samples, e.g. a 90 degree rotation) the ATen
    backward is used instead. The grid receives no gradient.
    """

    _MAX_OFFSETS = 400

    @staticmethod
    def forward(ctx, inp: Tensor, grid: Tensor) -> Tensor:          # inp (N, C, H, W), grid (N, Ho, Wo, 2)
        ctx.save_for_backward(inp, grid)
        return F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    @staticmethod
    def backward(ctx, gout: Tensor):
        inp, grid = ctx.saved_tensors
        H, W = inp.shape[-2:]
        Ho, Wo = gout.shape[-2:]
        ix = ((grid[..., 0] + 1) * W - 1) / 2
        iy = ((grid[..., 1] + 1) * H - 1) / 2
        x0, y0 = torch.floor(ix), torch.floor(iy)
        fx, fy = (ix - x0)[:, None], (iy - y0)[:, None]                 # (N, 1, Ho, Wo)
        rows = torch.arange(Ho, device=grid.device, dtype=grid.dtype)[:, None]
        cols = torch.arange(Wo, device=grid.device, dtype=grid.dtype)[None, :]
        a = (y0 - rows)[:, None]                                         # top-left corner offsets
        b = (x0 - cols)[:, None]
        amin, amax, bmin, bmax = (int(v) for v in torch.stack([a.min(), a.max(), b.min(), b.max()]).tolist())
        if (amax - amin + 2) * (bmax - bmin + 2) > _BilinearResample._MAX_OFFSETS:
            with torch.enable_grad():
                x = inp.detach().requires_grad_(True)
                out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                (g,) = torch.autograd.grad(out, x, gout)
            return g, None
        grad = gout.new_zeros(inp.shape)
        wxs = {v: (b == v) * (1 - fx) + (b == v - 1) * fx for v in range(bmin, bmax + 2)}
        for u in range(amin, amax + 2):
            wy = (a == u) * (1 - fy) + (a == u - 1) * fy
            gy = gout * wy
            r0, r1 = max(0, -u), min(Ho, H - u)
            if r1 <= r0:
                continue
            for v, wx in wxs.items():
                c0, c1 = max(0, -v), min(Wo, W - v)
                if c1 <= c0:
                    continue
                grad[..., r0 + u:r1 + u, c0 + v:c1 + v] += (gy * wx)[..., r0:r1, c0:c1]
        return grad, None


def _upsample(phi: Tensor, os_: int) -> Tensor:
    """Nearest-neighbour upsampling (P, P) -> (P*os, P*os): plate pixel (i, j) -> os x os samples."""
    if os_ == 1:
        return phi
    a, b = phi.shape[-2:]
    return phi[..., :, None, :, None].expand(*phi.shape[:-2], a, os_, b, os_).reshape(
        *phi.shape[:-2], a * os_, b * os_)


def default_gaps(cfg: OpticsConfig, K: int) -> List[float]:
    """K+1 gaps in metres: ``cfg.gaps()`` when ``K == cfg.K``, else the scalar ``d_rel`` (with the
    ``d0_rel``/``dK_rel`` overrides) applied to K+1 gaps."""
    K = int(K)
    if K == cfg.K:
        return [float(g) for g in cfg.gaps()]
    if isinstance(cfg.d_rel, (list, tuple)):
        raise ValueError(f"cfg.d_rel is a per-gap list for K={cfg.K}; pass gaps explicitly for K={K}")
    return [float(g) for g in dataclasses.replace(cfg, K=K).gaps()]


def _cpu64(x: Any) -> Tensor:
    return torch.as_tensor(x).detach().to(device="cpu", dtype=torch.float64)


# ------------------------------------------------------------------------------------------------
# device draws
# ------------------------------------------------------------------------------------------------

@dataclass
class DeviceDraw:
    """One fabricated/assembled device (static errors). ``None``/0 fields are ideal.

    Shapes: ``phase_noise`` (K, P, P) rad, added after quantisation; ``level_offsets`` (L,) rad, added by
    level index; ``shifts`` (K, 2) plate shift (dy, dx) in plate pixels; ``rotations`` (K,) rad about the
    plate centre; ``gap_scale`` (K+1,) multiplies each gap; ``wavelength`` operating wavelength (m);
    ``edge_sigma_px`` Gaussian blur of the etch-depth map (plate pixels); ``enc_gain`` (N_lift,) complex
    per-input gain; ``ref_offset`` static reference-phase error (rad; a float, or a real tensor
    broadcastable to the (B, M) output, e.g. (B, 1) for per-inference jitter); ``plate_fn(k, phi)`` maps
    the (P*os, P*os) depth map (rad) of plate k to its complex transmission (bench hook); ``stack_draws``:
    one DeviceDraw per PlateStack for multi-stack architectures (stack-level fields are then read from
    the per-stack draw; ``enc_gain`` and ``ref_offset`` always from the top-level draw).
    """

    phase_noise: Optional[Tensor] = None
    level_offsets: Optional[Tensor] = None
    shifts: Optional[Tensor] = None
    rotations: Optional[Tensor] = None
    gap_scale: Optional[Tensor] = None
    wavelength: Optional[float] = None
    edge_sigma_px: float = 0.0
    enc_gain: Optional[Tensor] = None
    ref_offset: Any = 0.0
    plate_fn: Optional[Callable] = None
    stack_draws: Optional[list] = None

    def for_stack(self, i: int) -> "DeviceDraw":
        """The draw that stack ``i`` should use (``stack_draws[i]`` if given, else this draw)."""
        return self.stack_draws[i] if self.stack_draws else self


class Plate(NamedTuple):
    """Transmission ``t`` of one plate on its support box ``[r0, r1) x [c0, c1)`` of the n x n grid."""

    t: Tensor
    r0: int
    r1: int
    c0: int
    c1: int

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.r0, self.r1, self.c0, self.c1)


class PreparedStack(NamedTuple):
    """Everything a forward pass needs for one draw: plate transmissions, gaps (m), wavelength (m)."""

    plates: List[Plate]
    gaps: List[float]
    wavelength: float


# ------------------------------------------------------------------------------------------------
# PlateStack
# ------------------------------------------------------------------------------------------------

class PlateStack(nn.Module):
    """K phase plates separated by K+1 free-space gaps; maps a field (…, n, n) to a field (…, n, n).

    ``phases`` (K, P, P) is unconstrained (wrapped mod 2 pi when used); dtype float32 for complex64 and
    float64 for complex128 (``cfg.dtype``). Works standalone with any K >= 0 and any gaps (metres, zero
    and negative allowed), so other architectures can compose stacks.
    """

    def __init__(self, cfg: OpticsConfig, K: Optional[int] = None, gaps: Optional[Sequence[float]] = None,
                 device: DeviceLike = None, init: str = "random", init_scale: float = 1.0,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        if cfg.aperture != "opaque":
            raise ValueError(f"only aperture='opaque' is implemented, got {cfg.aperture!r}")
        self.cfg = cfg
        self.K = int(cfg.K if K is None else K)
        if self.K < 0:
            raise ValueError(f"K must be >= 0, got {self.K}")
        g = default_gaps(cfg, self.K) if gaps is None else [float(v) for v in gaps]
        if len(g) != self.K + 1:
            raise ValueError(f"need K+1={self.K + 1} gaps, got {len(g)}")
        self.gaps: List[float] = g
        self.P = int(cfg.P)
        self.os = int(cfg.oversample)
        self.n = int(cfg.n)
        self.Ps = int(cfg.plate_samples)
        self.off = int(cfg.plate_offset)
        self.levels = int(cfg.levels)
        self.beta = 1.0
        self.grad_checkpoint = False
        self.cdtype = complex_dtype(cfg.dtype)
        self.rdtype = real_dtype(self.cdtype)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.phases = nn.Parameter(self._init_phases(init, init_scale, generator, dev))
        self.prop = Propagator(self.n, cfg.dx, cfg.wavelength, cfg.band_limit, dev, self.cdtype)

    def _init_phases(self, init: str, init_scale: float, generator: Optional[torch.Generator],
                     device: torch.device) -> Tensor:
        shape = (self.K, self.P, self.P)
        if init == "random":
            gdev = generator.device if generator is not None else torch.device("cpu")
            x = torch.rand(shape, generator=generator, dtype=torch.float64, device=gdev)
            x = x * (TWO_PI * float(init_scale))
        elif init in ("zeros", "wfm"):
            x = torch.zeros(shape, dtype=torch.float64)
        else:
            raise ValueError(f"unknown init {init!r}; expected one of {INITS}")
        return x.to(device=device, dtype=self.rdtype)

    # ---- plates ----------------------------------------------------------------------------
    def fab_phase(self, k: int, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Steps 1-3: fabricated etch-depth phase of plate k on the P x P pixel grid (rad)."""
        phi = self.phases[k]
        L = self.levels
        out = wrap_quantized(phi, L, self.beta)
        if draw is None:
            return out
        if draw.level_offsets is not None and L > 0:
            lo = torch.as_tensor(draw.level_offsets).reshape(-1).to(device=phi.device, dtype=phi.dtype)
            if lo.numel() != L:
                raise ValueError(f"level_offsets must have L={L} entries, got {lo.numel()}")
            out = out + lo[level_indices(phi, L).long()]
        if draw.phase_noise is not None:
            pn = torch.as_tensor(draw.phase_noise)
            if tuple(pn.shape) != (self.K, self.P, self.P):
                raise ValueError(f"phase_noise must be {(self.K, self.P, self.P)}, got {tuple(pn.shape)}")
            out = out + pn[k].to(device=phi.device, dtype=phi.dtype)
        if draw.wavelength is not None:
            out = out * (float(self.cfg.wavelength) / float(draw.wavelength))
        return out

    def _geometry(self, draw: Optional[DeviceDraw]) -> Tuple[List[Tuple[float, float]], List[float]]:
        shifts = [(0.0, 0.0)] * self.K
        rots = [0.0] * self.K
        if draw is not None and draw.shifts is not None:
            s = _cpu64(draw.shifts)
            if tuple(s.shape) != (self.K, 2):
                raise ValueError(f"shifts must be ({self.K}, 2), got {tuple(s.shape)}")
            shifts = [(float(a), float(b)) for a, b in s.tolist()]
        if draw is not None and draw.rotations is not None:
            r = _cpu64(draw.rotations).reshape(-1)
            if r.numel() != self.K:
                raise ValueError(f"rotations must have K={self.K} entries, got {r.numel()}")
            rots = [float(v) for v in r.tolist()]
        return shifts, rots

    def _plate(self, k: int, draw: Optional[DeviceDraw], shift: Tuple[float, float], rot: float) -> Plate:
        phi = _upsample(self.fab_phase(k, draw), self.os)                     # step 4a
        sigma = float(draw.edge_sigma_px) * self.os if draw is not None else 0.0
        if sigma > 0.0:
            phi = gaussian_blur2d(phi, sigma)                                   # step 4b
        if draw is not None and draw.plate_fn is not None:                      # step 5
            t = draw.plate_fn(k, phi)
            if not torch.is_tensor(t) or tuple(t.shape) != tuple(phi.shape):
                raise ValueError(f"plate_fn must return a {tuple(phi.shape)} tensor")
            t = t.to(device=phi.device, dtype=self.cdtype)
        else:
            t = torch.complex(torch.cos(phi), torch.sin(phi))
        if shift[0] != 0.0 or shift[1] != 0.0 or rot != 0.0:                    # step 6
            return self._move(t, shift, rot)
        lo, hi = self.off, self.off + self.Ps
        return Plate(t, lo, hi, lo, hi)

    def _move(self, t: Tensor, shift: Tuple[float, float], theta: float) -> Plate:
        """Bilinear shift/rotation of the plate transmission about the plate centre (step 6)."""
        os_, Ps, off, n = self.os, self.Ps, self.off, self.n
        sy, sx = float(shift[0]) * os_, float(shift[1]) * os_
        # support of the moved plate: |shift| + rotation chord of the corners + bilinear footprint
        reach = max(abs(sy), abs(sx)) + abs(theta) * Ps * (math.sqrt(0.5) + 1e-3)
        m = int(math.ceil(reach)) + 2
        R0, R1 = max(0, off - m), min(n, off + Ps + m)
        Hb = R1 - R0
        a = off - R0
        tb = F.pad(t, (a, Hb - a - Ps, a, Hb - a - Ps))
        pos = torch.arange(R0, R1, dtype=torch.float64, device=t.device)
        ctr = off + Ps / 2.0 - 0.5
        yo = (pos - ctr - sy)[:, None]                 # output displacement from the moved centre
        xo = (pos - ctr - sx)[None, :]
        cth, sth = math.cos(theta), math.sin(theta)
        x_in = ctr + xo * cth + yo * sth - R0          # inverse rotation, box-local input coordinates
        y_in = ctr - xo * sth + yo * cth - R0
        grid = torch.stack([(2.0 * x_in + 1.0) / Hb - 1.0, (2.0 * y_in + 1.0) / Hb - 1.0], dim=-1)
        grid = grid.to(self.rdtype)[None]
        inp = torch.stack([tb.real, tb.imag])[None]
        out = _BilinearResample.apply(inp, grid)[0]
        return Plate(torch.complex(out[0], out[1]), R0, R1, R0, R1)

    def transmission(self, k: int, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Complex transmission of plate k on the full (n, n) grid, aperture applied (steps 1-6)."""
        shifts, rots = self._geometry(draw)
        pl = self._plate(k, draw, shifts[k], rots[k])
        return self._embed(pl.t, pl.box)

    def prepare(self, draw: Optional[DeviceDraw] = None) -> PreparedStack:
        """Transmissions of all plates, gaps (gap_scale applied) and operating wavelength for one draw."""
        shifts, rots = self._geometry(draw)
        plates = [self._plate(k, draw, shifts[k], rots[k]) for k in range(self.K)]
        gaps = list(self.gaps)
        if draw is not None and draw.gap_scale is not None:
            gs = _cpu64(draw.gap_scale).reshape(-1)
            if gs.numel() != self.K + 1:
                raise ValueError(f"gap_scale must have K+1={self.K + 1} entries, got {gs.numel()}")
            gaps = [g * s for g, s in zip(gaps, gs.tolist())]
        wl = float(self.cfg.wavelength) if (draw is None or draw.wavelength is None) else float(draw.wavelength)
        return PreparedStack(plates, gaps, wl)

    # ---- propagation -----------------------------------------------------------------------
    def _embed(self, u: Tensor, box: Optional[Tuple[int, int, int, int]]) -> Tensor:
        """Zero-pad a crop living on ``box`` back to the full (…, n, n) grid (``None`` = already full)."""
        if box is None:
            return u
        r0, r1, c0, c1 = box
        n = self.n
        if (r0, r1, c0, c1) == (0, n, 0, n):
            return u
        return F.pad(u, (c0, n - c1, r0, n - r1))

    def _propagate_boxed(self, u: Tensor, in_box: Optional[Tuple[int, int, int, int]],
                         out_box: Optional[Tuple[int, int, int, int]], d: float, wl: float) -> Tensor:
        """Propagate a field living on ``in_box`` by ``d`` and return it on ``out_box`` (None = full grid)."""
        n = self.n
        if float(d) == 0.0:                            # zero gap: no propagation, just re-box
            full = self._embed(u, in_box)
            if out_box is None or tuple(out_box) == (0, n, 0, n):
                return full
            r0, r1, c0, c1 = out_box
            return full[..., r0:r1, c0:c1].contiguous()
        return propagate_segment(u, self.prop.H_like(u, d, wl), n, in_box, out_box)

    def _step(self, u: Tensor, in_box: Optional[Tuple[int, int, int, int]], t: Tensor,
              out_box: Tuple[int, int, int, int], d: float, wl: float) -> Tensor:
        """One plate: propagate the (cropped) field by d onto the plate's support box, multiply by t.

        Autograd keeps only the plate-sized crop ``v`` (for the phase gradient) per plate.
        """
        return self._propagate_boxed(u, in_box, out_box, d, wl) * t

    def apply_plates(self, u0: Tensor, prep: PreparedStack,
                     in_box: Optional[Tuple[int, int, int, int]] = None) -> Tuple[Tensor, Optional[Tuple[int, int, int, int]]]:
        """Run the gaps and plates up to and including plate K; returns ``(u_K, box)``.

        ``u0`` lives on ``in_box`` of the grid (``None``: full (…, n, n) field). The result is the field just
        after plate K on that plate's support box (for K = 0: ``u0`` and ``in_box`` unchanged). The input is
        released after the first plate when the caller holds no other reference to it.
        """
        u: Tensor = u0
        del u0
        box = None if in_box is None or tuple(in_box) == (0, self.n, 0, self.n) else tuple(in_box)
        ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        for k, pl in enumerate(prep.plates):
            args = (u, box, pl.t, pl.box, prep.gaps[k], prep.wavelength)
            u = checkpoint(self._step, *args, use_reentrant=False) if ckpt else self._step(*args)
            box = pl.box
        return u, box

    def apply(self, u0: Tensor, prep: PreparedStack,
              in_box: Optional[Tuple[int, int, int, int]] = None) -> Tensor:
        """Run the stack on ``u0`` (on ``in_box``, default full grid) with precomputed plates; returns the
        output-plane field (…, n, n)."""
        u, box = self.apply_plates(u0, prep, in_box)
        return self._propagate_boxed(u, box, None, prep.gaps[-1], prep.wavelength)

    def forward(self, u0: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Field at the input plane (…, n, n) -> field at the output plane (…, n, n)."""
        return self.apply(u0, self.prepare(draw))

    def forward_planes(self, u0: Tensor, draw: Optional[DeviceDraw] = None) -> List[Tensor]:
        """K fields incident on each plate (before t_k, full grid) followed by the output-plane field."""
        prep = self.prepare(draw)
        planes: List[Tensor] = []
        u: Tensor = u0
        box: Optional[Tuple[int, int, int, int]] = None
        for k, pl in enumerate(prep.plates):
            v = self.prop(self._embed(u, box), prep.gaps[k], prep.wavelength)
            planes.append(v)
            u = v[..., pl.r0:pl.r1, pl.c0:pl.c1] * pl.t
            box = pl.box
        planes.append(self.prop(self._embed(u, box), prep.gaps[-1], prep.wavelength))
        return planes

    def backward_planes(self, v_out: Tensor, draw: Optional[DeviceDraw] = None) -> List[Tensor]:
        """Adjoint fields ``g_k`` just after each plate k (list of K full-grid fields).

        ``g_K = P(d_K)^dagger v_out`` and ``g_{k-1} = P(d_{k-1})^dagger (conj(t_k) g_k)``, so that for any input
        ``<v_out, u_out> = <g_k, u_k>`` for every k, where ``u_k = t_k v_k`` is the field just after plate k
        and ``<a, b> = sum(conj(a) b)``. This is what wavefront matching needs.
        """
        if self.K == 0:
            return []
        prep = self.prepare(draw)
        out: List[Tensor] = [v_out] * self.K
        g = self.prop.adjoint(v_out, prep.gaps[self.K], prep.wavelength)
        for k in range(self.K - 1, -1, -1):
            out[k] = g
            if k == 0:
                break
            pl = prep.plates[k]
            a = g[..., pl.r0:pl.r1, pl.c0:pl.c1] * pl.t.conj()
            g = self.prop.adjoint(self._embed(a, pl.box), prep.gaps[k], prep.wavelength)
        return out

    # ---- inspection ------------------------------------------------------------------------
    @torch.no_grad()
    def quantized_levels(self) -> Tensor:
        """(K, P, P) uint8 level indices (L = ``levels``; continuous plates are reported with 256 levels)."""
        L = self.levels if self.levels > 0 else 256
        return level_indices(self.phases, L)

    def describe(self) -> Dict[str, Any]:
        cfg = self.cfg
        wl = float(cfg.wavelength)
        f_nyq = 1.0 / (2.0 * float(cfg.dx))
        ulim = [band_limit_frequency(self.n, cfg.dx, d, wl) if cfg.band_limit else 1.0 / wl for d in self.gaps]
        return {
            "K": self.K,
            "P": self.P,
            "levels": self.levels,
            "gaps": [float(g) for g in self.gaps],
            "gaps_rel": [float(g) / float(cfg.d_unit) for g in self.gaps],
            "u_lim_over_nyquist": [min(u, 1.0 / wl) / f_nyq for u in ulim],
        }

    def extra_repr(self) -> str:
        return (f"K={self.K}, P={self.P}, os={self.os}, n={self.n}, levels={self.levels}, "
                f"gaps_rel={[round(g / self.cfg.d_unit, 4) for g in self.gaps]}, dtype={self.cdtype}")


# ------------------------------------------------------------------------------------------------
# OpticalSystem (architecture A)
# ------------------------------------------------------------------------------------------------

class OpticalSystem(nn.Module):
    """Encoder -> K-plate stack -> homodyne detector (architecture A; the protocol every arch follows)."""

    arch = "A"

    def __init__(self, cfg: OpticsConfig, N: int, M: int, device: DeviceLike = None,
                 generator: Optional[torch.Generator] = None, init: str = "random", init_scale: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.N = int(N)
        self.M = int(M)
        self.encoder = Encoder(cfg, self.N, device)
        self.stack = PlateStack(cfg, device=device, init=init, init_scale=init_scale, generator=generator)
        self.detector = Detector(cfg, self.M, device)
        self.N_lift = self.encoder.N_lift

    # ---- protocol --------------------------------------------------------------------------
    def plate_stacks(self) -> List[PlateStack]:
        return [self.stack]

    @staticmethod
    def _parts(draw: Optional[DeviceDraw]) -> Tuple[Optional[Tensor], Optional[DeviceDraw], Any]:
        if draw is None:
            return None, None, 0.0
        return draw.enc_gain, draw.for_stack(0), draw.ref_offset

    def lift(self, x: Tensor) -> Tensor:
        return self.encoder.lift(x)

    def target_lift(self, W: Tensor) -> Tensor:
        return self.encoder.target_lift(W)

    def _read(self, z: Tensor, gain: Optional[Tensor], prep: PreparedStack, ref: Any,
              return_complex: bool) -> Tensor:
        """Encoder -> plates -> (last gap + readout fused). Memory-lean equivalent of
        ``detector(stack.apply(encoder(z)))``: the input starts as a plate-sized crop and the
        detector-plane field never stays alive (see ``Detector.read_propagated``)."""
        u, box = self.encoder.forward_box(z, gain)
        u, box = self.stack.apply_plates(u, prep, box)
        d = prep.gaps[-1]
        H = None if float(d) == 0.0 else self.stack.prop.H_like(u, d, prep.wavelength)
        return self.detector.read_propagated(u, box, H, ref_offset=ref, return_complex=return_complex)

    def forward(self, z: Tensor, draw: Optional[DeviceDraw] = None, return_complex: bool = False) -> Tensor:
        """Lifted inputs z (…, N_lift) -> outputs (…, M): ``Re(c)`` or ``c`` if ``return_complex``."""
        gain, sd, ref = self._parts(draw)
        return self._read(z, gain, self.stack.prepare(sd), ref, return_complex)

    def field_out(self, z: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Field at the detector plane (…, n, n)."""
        gain, sd, _ = self._parts(draw)
        u, box = self.encoder.forward_box(z, gain)
        return self.stack.apply(u, self.stack.prepare(sd), box)

    @torch.no_grad()
    def effective_matrix(self, draw: Optional[DeviceDraw] = None, complex: bool = False,
                         chunk: int = 64) -> Tensor:
        """``W_opt`` (M, N_lift) real, or ``C`` complex, from batched unit-vector probes ``z = e_j``.

        Column j is the readout for ``z = e_j`` (scaled by ``draw.enc_gain[j]`` if given); plates are
        computed once per call and probes are processed ``chunk`` at a time.
        """
        gain, sd, ref = self._parts(draw)
        prep = self.stack.prepare(sd)
        dev = self.stack.phases.device
        C = torch.empty(self.M, self.N_lift, dtype=self.stack.cdtype, device=dev)
        chunk = max(1, int(chunk))
        for j0 in range(0, self.N_lift, chunk):
            j1 = min(self.N_lift, j0 + chunk)
            z = torch.zeros(j1 - j0, self.N_lift, dtype=self.stack.rdtype, device=dev)
            z[torch.arange(j1 - j0, device=dev), torch.arange(j0, j1, device=dev)] = 1.0
            C[:, j0:j1] = self._read(z, gain, prep, ref, True).transpose(0, 1)
        return C if complex else C.real.contiguous()

    @torch.no_grad()
    def efficiency(self, z: Tensor, draw: Optional[DeviceDraw] = None, chunk: int = 64) -> Dict[str, float]:
        """Optical efficiencies over the input batch z (B, N_lift) (DESIGN.md section 1):

        ``eta = E||c||^2 / E||u0||^2`` (power coupled into the detected modes), ``eta_signal = E||y||^2 /
        E||u0||^2`` (the measured quadrature), ``eta_plane = E||u_out||^2 / E||u0||^2`` (power reaching the
        detector plane). ``0 <= eta_signal <= eta <= eta_plane <= 1``.
        """
        if z.dim() == 1:
            z = z[None]
        gain, sd, ref = self._parts(draw)
        prep = self.stack.prepare(sd)
        acc = torch.zeros(4, dtype=torch.float64, device=self.stack.phases.device)
        chunk = max(1, int(chunk))
        for i in range(0, z.shape[0], chunk):
            u0, box = self.encoder.forward_box(z[i:i + chunk], gain)
            e0 = u0.abs().pow(2).sum()                 # the input field vanishes outside the plate box
            u = self.stack.apply(u0, prep, box)
            c = self.detector(u, ref_offset=ref, return_complex=True)
            acc += torch.stack([e0, u.abs().pow(2).sum(), c.abs().pow(2).sum(),
                                c.real.pow(2).sum()]).to(torch.float64)
        e_in, e_plane, e_c, e_y = acc.tolist()
        if e_in <= 0.0:
            nan = float("nan")
            return {"eta": nan, "eta_signal": nan, "eta_plane": nan}
        return {"eta": e_c / e_in, "eta_signal": e_y / e_in, "eta_plane": e_plane / e_in}

    def phase_parameters(self) -> List[nn.Parameter]:
        return [s.phases for s in self.plate_stacks()]

    def set_quant_beta(self, beta: float) -> None:
        for s in self.plate_stacks():
            s.beta = float(beta)

    def set_grad_checkpoint(self, on: bool) -> None:
        for s in self.plate_stacks():
            s.grad_checkpoint = bool(on)

    def quantized_levels(self) -> List[Tensor]:
        return [s.quantized_levels() for s in self.plate_stacks()]

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable layout and geometry (written to layout.json by the runner)."""
        cfg = self.cfg
        enc, det, st = self.encoder, self.detector, self.stack
        d = {
            "arch": self.arch,
            "n": int(cfg.n),
            "dx": float(cfg.dx),
            "pitch": float(cfg.pitch),
            "pitch_wl": float(cfg.pitch_wl),
            "wavelength": float(cfg.wavelength),
            "P": int(cfg.P),
            "K": int(st.K),
            "oversample": int(cfg.oversample),
            "pad_factor": int(cfg.pad_factor),
            "plate_offset": int(cfg.plate_offset),
            "plate_samples": int(cfg.plate_samples),
            "d_unit": float(cfg.d_unit),
            "band_limit": bool(cfg.band_limit),
            "aperture": cfg.aperture,
            "dtype": cfg.dtype,
            "N": self.N,
            "M": self.M,
            "N_lift": self.N_lift,
            "levels": int(cfg.levels),
            "encoding": cfg.encoding,
            "pair_layout": cfg.pair_layout if cfg.encoding == "pair" else None,
            "in_arrangement": cfg.in_arrangement,
            "out_arrangement": cfg.out_arrangement,
            "in_fill": float(cfg.in_fill),
            "out_fill": float(cfg.out_fill),
            "ref_phase": float(cfg.ref_phase),
            "macro_px": int(enc.macro_hw[0]),
            "macro_px_w": int(enc.macro_hw[1]),
            "cell_px": int(enc.cell),
            "det_px": int(det.side),
            "det_cell_px": int(det.cell),
            "free_phases_per_weight": float(st.K * cfg.P ** 2) / float(self.M * self.N),
            "enc_rects": [r.as_list() for r in enc.rects],
            "det_rects": [r.as_list() for r in det.rects],
        }
        d.update({k: v for k, v in st.describe().items() if k not in ("K", "P", "levels")})
        return d
