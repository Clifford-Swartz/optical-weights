"""Architecture D: lens chain with Fourier-plane phase masks (plan section 4, option D; 4f baseline).

Model
-----
::

    u0    = E_g z                       encoder (the Encoder of architecture A)
    u_k   = t_k * F u_{k-1}             k = 1..K; t_k = phase mask k on the P x P plate region, 0 outside
    u_out = F u_K                       last lens onto the detector plane
    c     = D u_out,   y = Re(c)        homodyne readout (the Detector of architecture A)

so ``C = D F T_K F ... T_1 F E`` (K + 1 lenses) and ``W_opt = Re(C)`` (M x N_lift).

Lens model. Each F is an ideal thin lens in a 2f arrangement (object at the front focal plane, image at the
back focal plane), which maps the field to its scaled Fourier transform
``U(x') = 1/(i lambda f) * integral u(x) exp(-i 2 pi x . x' / (lambda f)) dx`` (Goodman, *Introduction to
Fourier Optics*, 3rd ed., eq. 5-19; time convention exp(-i w t) as in DESIGN.md section 1). On the n x n
grid this is the centred unitary DFT

    F = fftshift o fft2(norm="ortho") o ifftshift,       F[m, k] = exp(-2 pi i (m - c)(k - c) / n) / sqrt(n)

per axis, with ``c = n // 2``. The constant ``-i exp(2 i k f)`` of every lens is dropped (a global phase,
equivalent to a homodyne reference offset). Sampling: output sample m sits at ``x' = lambda f (m - c) /
(n dx)``, so the focal length

    f = n dx^2 / lambda        (= d_unit * pad_factor / oversample)

maps the sample spacing dx onto itself: every Fourier plane uses the input grid, plate region and pixel
pitch, and the masks are ordinary P x P plates with the opaque aperture of architecture A. For
pad_factor = oversample = 2 this is f = d_unit (8.7 mm for P = 576 at pitch 4 lambda, lambda = 940 nm); a
K-mask system is 2 f (K + 1) long. The mask region passes the spatial frequencies
``|nu| <= P os / (2 n dx)`` per axis, i.e. ``NA = lambda P os / (2 n dx)`` (0.125 for pitch 4 lambda, os 2,
pad 2), so each mask is also a low-pass pupil. The optical axis (DFT centre) is sample ``n // 2`` while the
plate region is centred at ``n/2 - 1/2`` (DESIGN.md geometry): the plates sit half a sample off axis, which
only adds fixed linear phase ramps across the Fourier planes that the trainable masks absorb.

The DFT is the exact Fourier transform of the sampled, periodised field: a paraxial, aberration-free lens
that accepts the whole grid band (no vignetting, no obliquity factor). Its periodicity is harmless because
every mask aperture lies inside the window.

K = 1 is the classical 4f correlator. With ``h = F t_1`` (centred DFT of the mask, a point-spread function)

    u_out[m] = (1/n) sum_k h[m + k - c] u0[k]           (indices mod n per axis, 2-D: 1/n = (1/sqrt n)^2)

a circular convolution of the point-reflected input with h: shifting the input by s shifts the output by
-s, so K = 1 realises only shift-invariant maps (tests/test_archs.py checks both statements). Lenses between
K >= 2 masks break shift invariance (a Fourier-plane multi-plane light converter). D is the baseline that
is expected to lose on dense matrices (plan section 4).

Device draws (``owc.system.DeviceDraw``; applied to the masks by ``PlateStack.prepare``)
--------------------------------------------------------------------------------------
* Phase noise, level offsets, edge rounding, shifts and rotations act on the masks exactly as on A's plates
  (a shift of a Fourier-plane mask is a misalignment of the mask relative to the optical axis).
* ``gap_scale`` does not apply: there are no free-space gaps in the model. A focal-distance error dz would
  add a Fresnel defocus by dz at the affected plane; it is not modelled.
* ``wavelength``: the mask phases scale by lambda_design / lambda (fixed etch depth, dispersion ignored) and
  nothing else. This is an approximation. In a real lens chain lambda also sets the Fourier-plane scale
  ``x' = lambda f nu``, so the spectrum is magnified by lambda / lambda_design at each Fourier plane and a
  feature at radius rho moves by ``rho dlambda / lambda``: at most (P / 2) dlambda / lambda plate pixels at
  the plate edge, 0.15 pixel for P = 576 and dlambda = 0.5 nm at 940 nm. That misregistration is not
  modelled.
* ``enc_gain`` and ``ref_offset`` act as in A; ``stack_draws[0]`` (if given) is the masks' draw.

Implementation: like A, the field after every mask lives on the mask's support box, so each lens is a
custom autograd Function (``dft_segment``: pad -> centred DFT -> crop; its backward is the inverse centred
DFT with the boxes swapped, i.e. the exact adjoint) that saves nothing, and autograd keeps one (B, P os,
P os) crop per mask. FFT calls are chunked like ``owc.propagate`` (``FFT_CHUNK_ELEMS``). For even n the
shifts are replaced by the identity ``F = chi * fft2(chi * u)``, chi = (-1)^(i + j) (exact for even n:
the per-axis factor (-1)^(n/2) appears once per axis and squares to 1).

Initialisation: ``init="random"`` / ``"zeros"`` as for A. For ``init="wfm"`` the compiler calls
``FourierSystem.wfm_init``, the wavefront-matching rule of ``owc.compile.wavefront_matching`` with lenses in
place of gaps.

Extensions beyond DESIGN.md section 3 (additive): ``centred_dft``, ``dft_segment``, ``dft_matrix``;
``FourierSystem.propagate_field`` (input-plane field -> output-plane field), ``forward_planes`` /
``backward_planes`` (as for ``PlateStack``), ``wfm_init`` (compiler hook), ``focal_length``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .. import propagate as _propagate
from ..config import CompileConfig, OpticsConfig
from ..detect import Detector
from ..encode import Encoder
from ..system import DeviceDraw, PlateStack, PreparedStack
from .multiplate import ArchBase, Box, common_describe, wfm_sweeps

__all__ = ["PARAM_KEYS", "centred_dft", "dft_segment", "dft_matrix", "FourierSystem"]

DeviceLike = Union[str, torch.device, None]

#: ``arch_params`` keys understood by architecture D: ``K`` overrides ``OpticsConfig.K`` (number of masks).
PARAM_KEYS = frozenset({"K"})

_CHI_CACHE: Dict[tuple, Tensor] = {}


def _checkerboard(n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """(n, n) real checkerboard ``chi[i, j] = (-1)^(i + j)`` (cached per n, device, dtype)."""
    key = (int(n), str(device), dtype)
    chi = _CHI_CACHE.get(key)
    if chi is None:
        i = torch.arange(int(n), device=device)
        chi = (1 - 2 * ((i[:, None] + i[None, :]) % 2)).to(dtype)
        if len(_CHI_CACHE) > 16:
            _CHI_CACHE.clear()
        _CHI_CACHE[key] = chi
    return chi


def _real_of(cdtype: torch.dtype) -> torch.dtype:
    return torch.float64 if cdtype == torch.complex128 else torch.float32


def _centred_fft_into(x: Tensor, out: Tensor, inverse: bool) -> None:
    """``out[i] = F x[i]`` (``F^H`` if ``inverse``) for a flat (B, n, n) batch, chunked; ``x`` may alias ``out``.

    No autograd (called from ``_DFTSegment``). One transform per call on a 2-D view when a single
    transform exceeds the chunk budget (rocFFT plans (1, n, n) inputs slowly; see owc.propagate).
    """
    nb, n, n2 = x.shape
    if n != n2:
        raise ValueError(f"fields must be square, got {tuple(x.shape[-2:])}")
    fn = torch.fft.ifft2 if inverse else torch.fft.fft2
    even = n % 2 == 0
    chi = _checkerboard(n, x.device, _real_of(x.dtype)) if even else None

    def one(xs: Tensor, dst: Tensor) -> None:
        if even:
            y = fn(xs * chi, norm="ortho")
            y.mul_(chi)
        else:
            y = torch.fft.fftshift(fn(torch.fft.ifftshift(xs, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        dst.copy_(y)

    b = max(1, int(_propagate.FFT_CHUNK_ELEMS) // (n * n))
    if b == 1:
        for i in range(nb):
            one(x[i], out[i])
    else:
        for i in range(0, nb, b):
            one(x[i:i + b], out[i:i + b])


def _norm_box(box: Optional[Box], n: int) -> Optional[Box]:
    if box is None:
        return None
    b = tuple(int(v) for v in box)
    return None if b == (0, n, 0, n) else b  # type: ignore[return-value]


class _DFTSegment(torch.autograd.Function):
    """``crop_out( F pad_in(u) )`` (``F^H`` if ``inverse``) for a field living on ``in_box``.

    A linear map, so the vector-Jacobian product is its adjoint ``crop_in( F^H pad_out(g) )`` (pad and crop are
    mutual adjoints): the same Function with the boxes swapped and the direction flipped, since F is unitary
    and ``F^H = F^{-1}`` is the inverse centred DFT. The backward calls this Function again, so double
    backward works. Nothing is saved.
    """

    @staticmethod
    def forward(ctx, u: Tensor, n: int, in_box: Optional[Box], out_box: Optional[Box],
                inverse: bool) -> Tensor:
        ctx.n, ctx.in_box, ctx.out_box, ctx.inverse = n, in_box, out_box, inverse
        lead = u.shape[:-2]
        if in_box is None:
            flat = u.reshape(-1, n, n)
            full = torch.empty_like(flat)
            _centred_fft_into(flat, full, inverse)
        else:
            r0, r1, c0, c1 = in_box
            full = F.pad(u, (c0, n - c1, r0, n - r1)).reshape(-1, n, n)    # our own buffer: in place
            _centred_fft_into(full, full, inverse)
        full = full.view(*lead, n, n)
        if out_box is None:
            return full
        r0, r1, c0, c1 = out_box
        return full[..., r0:r1, c0:c1].contiguous()

    @staticmethod
    def backward(ctx, g: Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        grad = _DFTSegment.apply(g.contiguous(), ctx.n, ctx.out_box, ctx.in_box, not ctx.inverse)
        return grad, None, None, None, None


def dft_segment(u: Tensor, n: Optional[int] = None, in_box: Optional[Box] = None,
                out_box: Optional[Box] = None, inverse: bool = False) -> Tensor:
    """Centred unitary DFT of a field living on ``in_box`` of the n x n grid, returned on ``out_box``.

    ``u`` (..., h, w) is the crop on ``in_box`` (``None``: the full (..., n, n) field); the result is
    ``crop_out(F pad_in(u))`` with ``F = fftshift o fft2(ortho) o ifftshift`` (``inverse``: ``F^H``, the inverse
    centred DFT). Differentiable and memory-lean (see ``_DFTSegment``). Real inputs are promoted to complex.
    """
    if n is None:
        if in_box is not None:
            raise ValueError("n is required when in_box is given")
        n = int(u.shape[-1])
    n = int(n)
    in_box, out_box = _norm_box(in_box, n), _norm_box(out_box, n)
    if in_box is None and tuple(u.shape[-2:]) != (n, n):
        raise ValueError(f"full field must end in ({n}, {n}), got {tuple(u.shape)}")
    if not u.is_complex():
        u = u.to(torch.complex128 if u.dtype == torch.float64 else torch.complex64)
    return _DFTSegment.apply(u, n, in_box, out_box, bool(inverse))


def centred_dft(u: Tensor, inverse: bool = False) -> Tensor:
    """``F u`` (or ``F^H u``) over the last two axes of a full (..., n, n) field."""
    return dft_segment(u, int(u.shape[-1]), None, None, inverse)


def dft_matrix(n: int, inverse: bool = False, dtype: torch.dtype = torch.complex128,
               device: DeviceLike = None) -> Tensor:
    """Dense 1-D centred unitary DFT ``F[m, k] = exp(-2 pi i (m - c)(k - c) / n) / sqrt(n)``, ``c = n // 2``.

    F is symmetric, so ``F^H = conj(F)`` (returned for ``inverse``). The 2-D operator on row-major
    flattened fields is ``kron(F, F)``. For tests and documentation (independent of torch.fft).
    """
    n = int(n)
    k = torch.arange(n, dtype=torch.float64, device=device) - (n // 2)
    ang = (-2.0 * math.pi / n) * torch.outer(k, k)
    Fm = torch.polar(torch.full_like(ang, 1.0 / math.sqrt(n)), ang)
    return (Fm.conj() if inverse else Fm).to(dtype)


# ------------------------------------------------------------------------------------------------
# FourierSystem
# ------------------------------------------------------------------------------------------------

class FourierSystem(ArchBase):
    """Encoder -> (lens, mask) x K -> lens -> homodyne detector (architecture D). See module docstring.

    ``masks`` is a ``PlateStack`` with K plates and (unused) zero gaps, so quantisation, the STE blend,
    ``quantized_levels`` and every per-plate device error behave exactly as for architecture A.
    """

    arch = "D"
    #: The lens is a centred DFT of the field grid, i.e. focal length ``f = n dx^2 / lambda = d_unit * pad_factor /
    #: oversample``: the same masks on another grid are a different physical device (owc.transfer and the
    #: compiler's grid refinement check this flag and skip such systems).
    grid_dependent_optics = True

    def __init__(self, cfg: OpticsConfig, N: int, M: int, device: DeviceLike = None,
                 generator: Optional[torch.Generator] = None, init: str = "random", init_scale: float = 1.0,
                 K: Optional[int] = None):
        super().__init__()
        K = int(cfg.K if K is None else K)
        if K < 0:
            raise ValueError(f"K must be >= 0, got {K}")
        self.cfg = cfg
        self.N = int(N)
        self.M = int(M)
        self.K = K
        self.n = int(cfg.n)
        self.encoder = Encoder(cfg, self.N, device)
        # Gaps are meaningless in the lens model; zeros keep PlateStack's gap_scale validation happy.
        self.masks = PlateStack(cfg, K, [0.0] * (K + 1), device=device, init=init, init_scale=init_scale,
                                generator=generator)
        self.detector = Detector(cfg, self.M, device)
        self.N_lift = self.encoder.N_lift

    # ---- geometry ----------------------------------------------------------------------------------
    @property
    def focal_length(self) -> float:
        """Lens focal length ``f = n dx^2 / lambda`` (m) that maps the grid spacing onto itself."""
        cfg = self.cfg
        return float(cfg.n) * float(cfg.dx) ** 2 / float(cfg.wavelength)

    # ---- protocol hooks ----------------------------------------------------------------------------
    def plate_stacks(self) -> List[PlateStack]:
        return [self.masks]

    def _prepared(self, draw: Optional[DeviceDraw]) -> PreparedStack:
        return self.masks.prepare(self._stack_draw(draw, 0))

    def _mask_step(self, u: Tensor, in_box: Optional[Box], t: Tensor, out_box: Box) -> Tensor:
        """One lens onto mask k's support box, times the mask transmission (autograd keeps the crop)."""
        return dft_segment(u, self.n, in_box, out_box) * t

    def _apply_masks(self, u: Tensor, box: Optional[Box], prep: PreparedStack) -> Tuple[Tensor, Optional[Box]]:
        ckpt = self.masks.grad_checkpoint and torch.is_grad_enabled()
        for pl in prep.plates:
            if ckpt:
                u = checkpoint(self._mask_step, u, box, pl.t, pl.box, use_reentrant=False)
            else:
                u = self._mask_step(u, box, pl.t, pl.box)
            box = pl.box
        return u, box

    def _out_field(self, z: Tensor, gain: Optional[Tensor], prep: PreparedStack) -> Tensor:
        u, box = self.encoder.forward_box(z, gain)
        u, box = self._apply_masks(u, box, prep)
        return dft_segment(u, self.n, box, None)

    def _read(self, z: Tensor, gain: Optional[Tensor], prep: PreparedStack, ref: Any,
              return_complex: bool) -> Tensor:
        return self.detector(self._out_field(z, gain, prep), ref_offset=ref, return_complex=return_complex)

    def _trace(self, z: Tensor, gain: Optional[Tensor], prep: PreparedStack, ref: Any) -> Dict[str, Tensor]:
        u0, box = self.encoder.forward_box(z, gain)
        e_in = u0.abs().pow(2).sum()
        u, box = self._apply_masks(u0, box, prep)
        u_out = dft_segment(u, self.n, box, None)
        c = self.detector(u_out, ref_offset=ref, return_complex=True)
        return {"in": e_in, "plane": u_out.abs().pow(2).sum(), "c2": c.abs().pow(2).sum(),
                "y2": c.real.pow(2).sum()}

    # ---- protocol ----------------------------------------------------------------------------------
    def field_out(self, z: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Field at the detector plane (..., n, n)."""
        gain, _ = self._enc_ref(draw)
        return self._out_field(z, gain, self._prepared(draw))

    def propagate_field(self, u0: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Input-plane field (..., n, n) -> detector-plane field (..., n, n) (the optics without encoder or
        detector: ``F T_K F ... T_1 F u0``)."""
        if not u0.is_complex():
            u0 = u0.to(self._cdtype)
        u, box = self._apply_masks(u0, None, self._prepared(draw))
        return dft_segment(u, self.n, box, None)

    def forward_planes(self, u0: Tensor, draw: Optional[DeviceDraw] = None) -> List[Tensor]:
        """K fields incident on each mask (``F u_{k-1}``, full grid) followed by the output-plane field."""
        prep = self._prepared(draw)
        planes: List[Tensor] = []
        u: Tensor = u0 if u0.is_complex() else u0.to(self._cdtype)
        box: Optional[Box] = None
        for pl in prep.plates:
            v = dft_segment(u, self.n, box, None)
            planes.append(v)
            u = v[..., pl.r0:pl.r1, pl.c0:pl.c1] * pl.t
            box = pl.box
        planes.append(dft_segment(u, self.n, box, None))
        return planes

    def backward_planes(self, v_out: Tensor, draw: Optional[DeviceDraw] = None) -> List[Tensor]:
        """Adjoint fields ``g_k`` just after each mask (K full-grid fields): ``g_K = F^H v_out`` and
        ``g_{k-1} = F^H (conj(t_k) g_k)``, so ``<v_out, u_out> = <g_k, u_k>`` for every k, where
        ``u_k = t_k F u_{k-1}`` and ``<a, b> = sum(conj(a) b)`` (as ``PlateStack.backward_planes``)."""
        if self.K == 0:
            return []
        prep = self._prepared(draw)
        out: List[Tensor] = [v_out] * self.K
        g = centred_dft(v_out if v_out.is_complex() else v_out.to(self._cdtype), inverse=True)
        for k in range(self.K - 1, -1, -1):
            out[k] = g
            if k == 0:
                break
            pl = prep.plates[k]
            a = g[..., pl.r0:pl.r1, pl.c0:pl.c1] * pl.t.conj()
            g = dft_segment(a, self.n, pl.box, None, inverse=True)
        return out

    @torch.no_grad()
    def wfm_init(self, W_target: Any, ccfg: Optional[CompileConfig] = None,
                 generator: Optional[torch.Generator] = None,
                 log: Optional[Callable[..., Any]] = print) -> List[Dict[str, Any]]:
        """``owc.compile`` hook for ``init="wfm"``: wavefront matching of the masks, in place.

        The rule of ``owc.compile.wavefront_matching`` ("common" phase) with lenses instead of gaps
        (``multiplate.wfm_sweeps``). Modes are the input basis functions ``b_j``; targets are
        ``o_j = sum_k (W_target)_kj r_k / s0``, with ``s0`` the largest column norm and ``r_k`` the detector
        reference modes. ``ccfg.wfm_iters`` sweeps of at most 256 modes each (random subsets from
        ``generator`` when ``N_lift > 256``). Quantisation is off during the sweeps and restored afterwards.
        Returns one record per sweep (``objective``, ``fidelity``).
        """
        ccfg = ccfg if ccfg is not None else CompileConfig()
        dev, rdt, cdt = self._device, self._rdtype, self._cdtype
        Wt = torch.as_tensor(W_target).detach().to(dev, torch.float64)
        if Wt.dim() == 2 and Wt.shape[1] == self.N and self.N != self.N_lift:
            Wt = self.encoder.target_lift(Wt)
        if tuple(Wt.shape) != (self.M, self.N_lift):
            raise ValueError(f"W_target must be (M={self.M}, N_lift={self.N_lift}) or (M, N), got {tuple(Wt.shape)}")
        s0 = float(torch.linalg.vector_norm(Wt, dim=0).max())
        if s0 == 0.0 or self.K == 0:
            return []
        n, off, Ps = self.n, int(self.cfg.plate_offset), int(self.cfg.plate_samples)
        box = (off, off + Ps, off, off + Ps)

        def inputs(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            e = torch.zeros(idx.numel(), self.N_lift, dtype=rdt, device=dev)
            e[torch.arange(idx.numel(), device=dev), idx.to(dev)] = 1.0
            return self.encoder.forward_box(e)

        def targets(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            coef = (Wt[:, idx.to(dev)] / s0).T.to(cdt)
            full = self.detector.adjoint(coef)                  # detector regions lie inside the plate region
            return full[..., box[0]:box[1], box[2]:box[3]].contiguous(), box

        def seg(u: Tensor, a: Optional[Box], b: Optional[Box], i: int, adjoint: bool) -> Tensor:
            return dft_segment(u, n, a, b, inverse=adjoint)

        betas = self.masks.beta
        self.masks.beta = 0.0
        try:
            recs = wfm_sweeps(self.masks.phases, self.masks.P, self.masks.os, lambda: self.masks.prepare(None).plates,
                              seg, inputs, targets, self.N_lift, int(ccfg.wfm_iters), int(ccfg.probe_chunk),
                              max_modes=256, generator=generator)
        finally:
            self.masks.beta = betas
        if log is not None and recs:
            log(f"arch D wfm: {len(recs)} sweeps, fidelity {recs[0]['fidelity']:.4f} -> {recs[-1]['fidelity']:.4f}")
        return [{"sweep": s + 1, **r} for s, r in enumerate(recs)]

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable layout: the common keys plus the lens geometry."""
        cfg = self.cfg
        d = common_describe(self)
        f = self.focal_length
        nu_edge = float(cfg.plate_samples) / (2.0 * float(cfg.n) * float(cfg.dx))
        d.update({
            "K": int(self.K),
            "lenses": int(self.K + 1),
            "focal_length": f,
            "focal_length_rel": f / float(cfg.d_unit),
            "system_length": 2.0 * f * (self.K + 1),
            "fourier_dx": float(cfg.dx),
            "mask_na": float(cfg.wavelength) * nu_edge,
            "optical_axis_sample": int(cfg.n // 2),
            "plate_centre_sample": float(cfg.plate_offset + cfg.plate_samples / 2.0 - 0.5),
            "free_phases_per_weight": float(self.K * cfg.P ** 2) / float(self.M * self.N),
            "wavelength_model": "mask phase scales by lambda_design/lambda; Fourier-plane magnification "
                                "lambda/lambda_design not modelled",
        })
        return d

    def extra_repr(self) -> str:
        return f"K={self.K}, P={self.cfg.P}, n={self.n}, f={self.focal_length:.4g} m"
