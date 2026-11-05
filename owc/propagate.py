"""Band-limited angular-spectrum propagation (DESIGN.md section 1; plan section 3.2).

Physics and conventions
-----------------------
Time dependence ``exp(-i w t)``: a forward-travelling plane wave is ``exp(+i k z)``. A scalar field
``u(x, y)`` sampled on an ``n x n`` grid with spacing ``dx`` (arrays indexed ``[..., row(y), col(x)]``)
is carried a distance ``d`` along +z by the angular-spectrum operator

    P(d) u = IFFT2( H(fx, fy; d, lam) * FFT2(u) )

    H = exp( i 2 pi d [ sqrt(1/lam^2 - fx^2 - fy^2) - 1/lam ] )   propagating and in band
    H = 0                                                          otherwise

* **Carrier dropped.** The factor ``exp(i 2 pi d / lam)`` is a global phase (equivalent to a homodyne
  reference-phase offset). Removing it keeps the exponent small, so complex64 stays accurate.
* **Float64 exponent.** The exponent is evaluated in float64 with the cancellation-free identity
  ``sqrt(1/lam^2 - f^2) - 1/lam = -f^2 / (sqrt(1/lam^2 - f^2) + 1/lam)`` and only the final
  ``exp(i phase)`` is cast to the requested complex dtype. For d ~ 10^4 lam the phase reaches ~10^3 rad,
  which float32 could only resolve to ~1e-4 rad.
* **Evanescent waves** (``fx^2 + fy^2 >= 1/lam^2``) are zeroed (they have decayed by e^-2pi per
  wavelength of travel and would grow without bound for negative d).
* **Band limit** (Matsushima & Shimobaba, Opt. Express 17, 19662 (2009)), when ``band_limit``:
  ``|fx| <= u_lim`` and ``|fy| <= u_lim`` with ``u_lim = 1 / (lam sqrt((2 d / L)^2 + 1))``,
  ``L = n dx`` (the full, padded window). Beyond ``u_lim`` the sampled transfer function's chirp is
  undersampled in frequency: exactly at ``u_lim`` a plane wave walks ``d tan(theta) = L/2`` sideways, so
  anything steeper would wrap around the periodic FFT window (aliasing). With ``pad_factor = 2`` the
  plate occupies the central half of the window, so (geometrically) light at those angles would miss
  the next plate or detector region anyway: band limiting removes only light that the apertures remove
  too, and no wrapped light can land on a plate region. ``pad_factor = 1`` would be a periodic system.
* **Nyquist row/column.** For even ``n`` the fftfreq index ``n // 2`` (frequency ``-1/(2 dx)``) stands for
  both ``+f_N`` and ``-f_N`` and has no definite propagation direction. It is zeroed, which keeps
  ``H(k) = H(-k mod n)`` unambiguous, i.e. ``P(d)`` is complex-symmetric (``P^T = P``, reciprocity).
* **Unitary FFTs.** ``norm="ortho"``, so ``P(d)`` is unitary on its pass band and a contraction overall:
  ``||P u|| <= ||u||`` with equality for in-band fields.
* **Memory and speed.** ``propagate`` is a custom autograd Function (a linear operator: its backward is
  the adjoint propagation; nothing but ``H`` is saved) that feeds the batch to the FFT in chunks of at
  most ``FFT_CHUNK_ELEMS`` elements. On ROCm every fft2/ifft2 call allocates ~3 operand-sized buffers
  (output + hipFFT input clone + work area) and rocFFT's batched plans for n >= 1024 are up to 2x
  slower than single transforms, so chunking is both leaner and faster (reports/fft_benchmark.md).
  ``propagate_segment`` additionally works on fields that vanish outside a box (pad, propagate in place,
  crop), which is what ``owc.system.PlateStack`` uses between apertured plates. On import, ROCm builds
  get a persistent rocFFT kernel cache (``ROCFFT_RTC_CACHE_PATH``, default ``~/.cache/rocFFT/``) unless one
  is configured: otherwise each process spends 4-7 s compiling kernels per new FFT size.
* **Adjoint.** ``P(d)^dagger = IFFT2(conj(H) FFT2(.))``; on the pass band ``conj(H(d)) = H(-d)``, so
  negative ``d`` back-propagates.

Verified in ``tests/test_propagation.py``: energy conservation, Fresnel (slit) and lens analytics,
Rayleigh-Sommerfeld (non-paraxial) agreement, reciprocity ``sum(a P b) = sum(P(a) b)``, the adjoint
identity, the semigroup ``P(d1) P(d2) = P(d1 + d2)`` on fields band-limited to ``u_lim(d1 + d2)``, and
``P(-d) P(d) = 1`` on in-band fields.

Extensions beyond DESIGN.md section 3 (additive only): ``pass_band_mask``, ``propagate_segment``,
``FFT_CHUNK_ELEMS``, ``Propagator.cache_size``, ``Propagator.H_like``, ``Propagator.u_lim``,
``Propagator.clear_cache``; ``Propagator.__call__``/``adjoint`` build ``H`` on the input's device and
dtype, and treat ``d == 0`` as the exact identity (no propagation, no band projection).
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "band_limit_frequency",
    "pass_band_mask",
    "transfer_function",
    "propagate",
    "propagate_adjoint",
    "propagate_segment",
    "Propagator",
    "FFT_CHUNK_ELEMS",
]

_TWO_PI = 2.0 * math.pi
DeviceLike = Union[str, torch.device, None]


def _enable_rocfft_kernel_cache() -> None:
    """Persist rocFFT's runtime-compiled FFT kernels across processes (ROCm builds only).

    Without a cache path every new process recompiles the kernels of each transform size on first use:
    4-7 s per (size, dtype) on the RX 7900 XTX (measured); with the on-disk cache later processes need
    ~30 ms. rocFFT reads ``ROCFFT_RTC_CACHE_PATH`` when it initialises, i.e. at the first FFT, so this runs
    at import time; an existing setting is respected and failures (read-only home) are ignored.
    """
    if getattr(torch.version, "hip", None) is None or "ROCFFT_RTC_CACHE_PATH" in os.environ:
        return
    try:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        path = os.path.join(base, "rocFFT")
        os.makedirs(path, exist_ok=True)
        os.environ["ROCFFT_RTC_CACHE_PATH"] = os.path.join(path, "rocfft_kernel_cache.db")
    except OSError:
        pass


_enable_rocfft_kernel_cache()


def band_limit_frequency(n: int, dx: float, d: float, wavelength: float) -> float:
    """Matsushima-Shimobaba band limit ``u_lim = 1 / (lam sqrt((2 d / L)^2 + 1))`` in 1/m, ``L = n dx``.

    Even in ``d``. At ``d = 0`` it equals ``1/lam`` (the evanescent cut-off).
    """
    L = float(n) * float(dx)
    return 1.0 / (float(wavelength) * math.sqrt((2.0 * float(d) / L) ** 2 + 1.0))


def _freqs(n: int, dx: float, device: DeviceLike) -> Tensor:
    """Unshifted (fftfreq-order) spatial frequencies in 1/m, float64."""
    return torch.fft.fftfreq(int(n), d=float(dx), dtype=torch.float64, device=device)


def _pass_band(f: Tensor, n: int, dx: float, d: float, wavelength: float, band_limit: bool) -> Tensor:
    fy, fx = f[:, None], f[None, :]
    f2 = fx * fx + fy * fy
    mask = f2 < 1.0 / float(wavelength) ** 2                    # propagating (not evanescent)
    if band_limit:
        ul = band_limit_frequency(n, dx, d, wavelength)
        mask = mask & (fx.abs() <= ul) & (fy.abs() <= ul)
    if n % 2 == 0:                                              # ambiguous +-Nyquist sample
        mask[n // 2, :] = False
        mask[:, n // 2] = False
    return mask


def pass_band_mask(n: int, dx: float, d: float, wavelength: float, band_limit: bool = True,
                   device: DeviceLike = None) -> Tensor:
    """Boolean (n, n) mask (fftfreq order) of the spatial frequencies that ``transfer_function`` passes."""
    return _pass_band(_freqs(n, dx, device), n, dx, d, wavelength, band_limit)


def transfer_function(n: int, dx: float, d: float, wavelength: float, band_limit: bool = True,
                      device: DeviceLike = None, dtype: torch.dtype = torch.complex64) -> Tensor:
    """Angular-spectrum transfer function ``H`` (n, n), fftfreq order, carrier dropped.

    ``H = exp(i 2 pi d (sqrt(1/lam^2 - f^2) - 1/lam))`` on the pass band (propagating, ``|fx|, |fy| <=
    u_lim`` if ``band_limit``, Nyquist row/column excluded for even ``n``), 0 elsewhere. The exponent is
    computed in float64 and the result cast to ``dtype`` (complex64 or complex128). Negative ``d`` gives
    ``conj`` of the positive-``d`` function on the pass band.
    """
    if not dtype.is_complex:
        raise TypeError(f"transfer_function dtype must be complex, got {dtype}")
    n = int(n)
    d = float(d)
    inv_wl = 1.0 / float(wavelength)
    f = _freqs(n, dx, device)
    fy, fx = f[:, None], f[None, :]
    f2 = fx * fx + fy * fy
    mask = _pass_band(f, n, dx, d, wavelength, band_limit).to(torch.float64)
    kz = torch.sqrt(torch.clamp(inv_wl * inv_wl - f2, min=0.0))
    # 2 pi d (kz - 1/lam), cancellation-free: kz - 1/lam = -f^2 / (kz + 1/lam)
    phase = (-_TWO_PI * d) * f2 / (kz + inv_wl)
    H = torch.complex(torch.cos(phase) * mask, torch.sin(phase) * mask)
    return H.to(dtype)


#: Maximum number of complex elements per FFT call (at least one 2-D transform per call).
#: Measured on the RX 7900 XTX (ROCm 6.4, reports/fft_benchmark.md): (1) every fft2/ifft2 call needs ~3
#: extra operand-sized buffers (hipFFT input clone + work area + output), so one call on a (B, n, n) batch
#: peaks at ~4 fields; (2) rocFFT's batched plans for n >= 1152 are up to 2x slower per transform than
#: calls on a few transforms, while small grids need batching to amortise launches. ~4M elements per
#: call is the measured optimum for n = 256 ... 4096 (n = 256: 64 transforms per call, 512: 16,
#: 1152: 3, 2304 and 4096: 1) and makes the FFT memory overhead negligible. Override with the
#: environment variable OWC_FFT_CHUNK_ELEMS or by assigning this attribute.
FFT_CHUNK_ELEMS: int = int(os.environ.get("OWC_FFT_CHUNK_ELEMS", str(2 ** 22)))


def _spectral_chunks(u: Tensor, H: Tensor, out: Optional[Tensor] = None) -> Tensor:
    """``IFFT2(H * FFT2(u))`` over the last two axes, batch processed in chunks into one output buffer.

    ``u`` and ``H`` must share a complex dtype; ``H`` is (n, n) (it may be a lazy conjugate view). ``out``
    may be ``u`` itself (in place: each chunk is transformed into a temporary before being written back).
    No autograd inside (called from the autograd Functions below).
    """
    shape = u.shape
    flat = u.reshape(-1, shape[-2], shape[-1])
    o = torch.empty(flat.shape, dtype=u.dtype, device=u.device) if out is None else out.view(flat.shape)
    per = shape[-2] * shape[-1]
    b = max(1, int(FFT_CHUNK_ELEMS) // per)
    if b == 1:
        # one transform per call on a 2-D (n, n) view: rocFFT plans a (1, n, n) input up to 3x slower
        for i in range(flat.shape[0]):
            U = torch.fft.fft2(flat[i], norm="ortho")
            U.mul_(H)
            torch.fft.ifft2(U, norm="ortho", out=o[i])
            del U
        return o.view(shape)
    for i in range(0, flat.shape[0], b):
        U = torch.fft.fft2(flat[i:i + b], norm="ortho")
        U.mul_(H)
        torch.fft.ifft2(U, norm="ortho", out=o[i:i + b])
        del U
    return o.view(shape)


Box = Tuple[int, int, int, int]          # (r0, r1, c0, c1): rows [r0, r1), cols [c0, c1) of the n x n grid


def _norm_box(box: Optional[Box], n: int) -> Optional[Box]:
    if box is None:
        return None
    box = tuple(int(v) for v in box)
    return None if box == (0, n, 0, n) else box  # type: ignore[return-value]


class _Segment(torch.autograd.Function):
    """``crop_out( P_H( pad_in(u) ) )``: a field living on ``in_box`` is zero-padded to the n x n grid,
    propagated, and cropped to ``out_box`` (``None`` = the full grid on either side).

    When the input is padded, the padded buffer belongs to this Function and is propagated in place, so
    a step costs one full field plus the FFT chunk overhead. ``pad`` and ``crop`` are mutual adjoints,
    so the vector-Jacobian product is the same operation with the boxes swapped and ``conj(H)``; the
    backward calls this Function again, so double backward works too. Only ``H`` is saved.
    """

    @staticmethod
    def forward(ctx, u: Tensor, H: Tensor, n: int, in_box: Optional[Box], out_box: Optional[Box]) -> Tensor:
        ctx.save_for_backward(H)
        ctx.n, ctx.in_box, ctx.out_box = n, in_box, out_box
        if in_box is None:
            full = _spectral_chunks(u, H)                     # caller's tensor: out of place
        else:
            r0, r1, c0, c1 = in_box
            full = F.pad(u, (c0, n - c1, r0, n - r1))         # our own buffer: propagate in place
            _spectral_chunks(full, H, out=full)
        if out_box is None:
            return full
        r0, r1, c0, c1 = out_box
        return full[..., r0:r1, c0:c1].contiguous()

    @staticmethod
    def backward(ctx, g: Tensor):
        (H,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        grad = _Segment.apply(g.to(H.dtype), H.conj(), ctx.n, ctx.out_box, ctx.in_box)
        return grad, None, None, None, None


def propagate_segment(u: Tensor, H: Tensor, n: int, in_box: Optional[Box] = None,
                      out_box: Optional[Box] = None) -> Tensor:
    """Memory-lean ``crop(propagate(pad(u)))`` for fields that are zero outside a box.

    ``u`` (…, h, w) lives on ``in_box`` of the n x n grid (``None``: ``u`` is the full (…, n, n) field);
    the result is the propagated field on ``out_box`` (``None``: full grid). ``H`` is (n, n). Used by
    ``PlateStack`` between apertured plates (the field after a plate vanishes outside the plate).
    """
    in_box, out_box = _norm_box(in_box, n), _norm_box(out_box, n)
    dtype = torch.promote_types(u.dtype, H.dtype)
    if not dtype.is_complex:
        dtype = torch.complex64 if dtype != torch.float64 else torch.complex128
    if u.dtype != dtype:
        u = u.to(dtype)
    if H.dtype != dtype:
        H = H.to(dtype)
    if H.requires_grad:
        full = u if in_box is None else F.pad(u, (in_box[2], n - in_box[3], in_box[0], n - in_box[1]))
        v = torch.fft.ifft2(torch.fft.fft2(full, norm="ortho") * H, norm="ortho")
        return v if out_box is None else v[..., out_box[0]:out_box[1], out_box[2]:out_box[3]]
    return _Segment.apply(u, H, int(n), in_box, out_box)


class _Propagate(torch.autograd.Function):
    """Linear operator ``u -> IFFT2(H FFT2(u))`` with constant ``H``.

    The vector-Jacobian product of a linear map ``A`` is ``A^H g`` (PyTorch's conjugate-Wirtinger
    convention), here ``IFFT2(conj(H) FFT2(g))``, applied with the same Function so double backward works.
    Only ``H`` is saved, and both directions run in batch chunks (see ``FFT_CHUNK_ELEMS``), which keeps
    the peak memory of a propagation near input + output instead of ~4 fields.
    """

    @staticmethod
    def forward(ctx, u: Tensor, H: Tensor) -> Tensor:
        ctx.save_for_backward(H)
        return _spectral_chunks(u, H)

    @staticmethod
    def backward(ctx, g: Tensor):
        (H,) = ctx.saved_tensors
        return _Propagate.apply(g.to(H.dtype), H.conj()), None


def _apply_spectral(u: Tensor, H: Tensor) -> Tensor:
    """IFFT2(H * FFT2(u)) with unitary FFTs over the last two axes; H broadcasts over leading axes."""
    dtype = torch.promote_types(u.dtype, H.dtype)
    if not dtype.is_complex:
        dtype = torch.complex64 if dtype != torch.float64 else torch.complex128
    if u.dtype != dtype:
        u = u.to(dtype)
    if H.dtype != dtype:
        H = H.to(dtype)
    if H.dim() == 2 and tuple(H.shape) == tuple(u.shape[-2:]) and not H.requires_grad:
        return _Propagate.apply(u, H)
    # general broadcasting / differentiable-H fallback (plain autograd through the FFTs)
    return torch.fft.ifft2(torch.fft.fft2(u, norm="ortho") * H, norm="ortho")


def propagate(u: Tensor, H: Tensor) -> Tensor:
    """Propagate ``u`` (..., n, n) with transfer function ``H`` (n, n): ``IFFT2(H * FFT2(u))``."""
    return _apply_spectral(u, H)


def propagate_adjoint(u: Tensor, H: Tensor) -> Tensor:
    """Adjoint of ``propagate(., H)``: ``IFFT2(conj(H) * FFT2(u))`` (= back-propagation on the pass band)."""
    return _apply_spectral(u, H.conj())


class Propagator:
    """Angular-spectrum propagator for one grid ``(n, dx, band_limit)`` with an LRU cache of ``H``.

    ``H`` is cached per ``(d, wavelength, device, dtype)``; ``H(d)`` returns the propagator's own
    device/dtype, while ``__call__``/``adjoint`` build ``H`` on the input field's device and complex
    dtype (so a module moved with ``.to()`` keeps working). The cache is bounded (``cache_size``
    entries, least recently used evicted) because Monte Carlo draws with gap or wavelength errors create
    new distances every draw; at n = 4096 one complex64 ``H`` is 128 MB.

    ``d == 0`` is treated as no propagation at all (exact identity, the input tensor is returned), not as
    a band projection. Negative ``d`` back-propagates.
    """

    def __init__(self, n: int, dx: float, wavelength: float, band_limit: bool = True,
                 device: DeviceLike = None, dtype: torch.dtype = torch.complex64, cache_size: int = 8):
        if not dtype.is_complex:
            raise TypeError(f"Propagator dtype must be complex, got {dtype}")
        self.n = int(n)
        self.dx = float(dx)
        self.wavelength = float(wavelength)
        self.band_limit = bool(band_limit)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype
        self.cache_size = max(1, int(cache_size))
        self._cache: "OrderedDict[tuple, Tensor]" = OrderedDict()

    def _lookup(self, d: float, wavelength: Optional[float], device: torch.device,
                dtype: torch.dtype) -> Tensor:
        wl = self.wavelength if wavelength is None else float(wavelength)
        key = (float(d), wl, torch.device(device), dtype)
        H = self._cache.get(key)
        if H is not None:
            self._cache.move_to_end(key)
            return H
        H = transfer_function(self.n, self.dx, float(d), wl, self.band_limit, device=device, dtype=dtype)
        self._cache[key] = H
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return H

    def H(self, d: float, wavelength: Optional[float] = None) -> Tensor:
        """Cached transfer function on the propagator's device and dtype."""
        return self._lookup(d, wavelength, self.device, self.dtype)

    def u_lim(self, d: float, wavelength: Optional[float] = None) -> float:
        """Band-limit frequency (1/m) used for distance ``d`` (``1/lam`` if band limiting is off)."""
        wl = self.wavelength if wavelength is None else float(wavelength)
        return band_limit_frequency(self.n, self.dx, d, wl) if self.band_limit else 1.0 / wl

    def H_like(self, u: Tensor, d: float, wavelength: Optional[float] = None) -> Tensor:
        """Cached transfer function on ``u``'s device in ``u``'s complex dtype (propagator dtype if real)."""
        dtype = u.dtype if u.is_complex() else self.dtype
        return self._lookup(d, wavelength, u.device, dtype)

    def _H_for(self, u: Tensor, d: float, wavelength: Optional[float]) -> Tensor:
        if u.shape[-2:] != (self.n, self.n):
            raise ValueError(f"field must end in ({self.n}, {self.n}), got {tuple(u.shape)}")
        return self.H_like(u, d, wavelength)

    def __call__(self, u: Tensor, d: float, wavelength: Optional[float] = None) -> Tensor:
        """Propagate ``u`` (..., n, n) by ``d`` metres (identity for ``d == 0``)."""
        if float(d) == 0.0:
            return u
        return propagate(u, self._H_for(u, d, wavelength))

    def adjoint(self, u: Tensor, d: float, wavelength: Optional[float] = None) -> Tensor:
        """Adjoint propagation ``P(d)^dagger u`` (identity for ``d == 0``)."""
        if float(d) == 0.0:
            return u
        return propagate_adjoint(u, self._H_for(u, d, wavelength))

    def clear_cache(self) -> None:
        self._cache.clear()

    def __repr__(self) -> str:
        return (f"Propagator(n={self.n}, dx={self.dx:.4g}, wavelength={self.wavelength:.4g}, "
                f"band_limit={self.band_limit}, device={self.device}, dtype={self.dtype}, "
                f"cached={len(self._cache)})")
