"""Rigorous-corrected pixel model of an etched phase plate, and TEA-vs-RCWA order comparisons (plan 8.3).

The scalar system (owc.system) treats a plate as a thin element (TEA): the field behind the plate is
``exp(i phi(x)) u_in(x)`` with ``phi = l Delta`` on a pixel of level l. ``owc.rigorous.rcwa`` gives the true
(vector, normal-incidence) response of periodic relief cells. This module compares the two order by order
and fits a compact correction that the scalar system can use through ``DeviceDraw.plate_fn``.

Order amplitudes and the comparison metric
-----------------------------------------
A cell of ``Ny x Nx`` pixels (pitch p) with period ``(Ny p, Nx p)`` diffracts into orders ``(qy, qx)`` at
spatial frequencies ``f = (qy / (Ny p), qx / (Nx p))``. For a piecewise-constant map ``v`` the exact Fourier
coefficient is ``c(q) = sum_ij v_ij Fy[qy, i] Fx[qx, j]`` with ``F[q, j] = (1/N) sinc(q/N) e^{-i 2 pi q (j+1/2)/N}``
(``rcwa.pixel_fourier_coefficients``). TEA predicts ``c_TEA = coefficients of exp(i l Delta)``; RCWA gives
``a(q)``, the co-polarised transverse amplitudes normalised by the bare-substrate transmission
(``ReliefResult.t``). Only orders that reach the next plate matter, so comparisons use the in-band mask
``|f| < 1/lambda`` (propagating in the output medium) and ``|fx|, |fy| <= f_band`` (the scalar system's
band limit, ``owc.propagate.band_limit_frequency`` of the following gap; None = no extra limit). The
discrepancy of a prediction ``b`` over a set of cells is

    D = sqrt( sum_cells sum_{q in band} |b(q) - a(q)|^2 / sum_cells sum_{q in band} |c_TEA(q)|^2 ),

i.e. the in-band RMS error relative to the in-band TEA amplitude (the light the scalar model routes).

Reference plane. RCWA amplitudes refer to the output face of the relief; the thin element has no
thickness. Referring them to a plane ``delta`` below the face (``a e^{-i 2 pi (kz - n_out) delta}``, free
propagation in the output medium) changes high orders by up to ``2 pi (1 - cos theta) delta``. For normal
incidence this is the same as placing the thin element at depth ``delta`` inside the relief. Every plate of
a stack has the same offset, so it is an assembly calibration, not a model error: only the input and
output gaps move by ~delta (the matrix error is insensitive to it, see ``pitch_check``'s calibration
scan). ``best_reference_plane`` picks the delta that minimises the TEA discrepancy (where the thin-element
picture is best); the linear models below are fitted at that plane.

Pixel model (``PixelModel``)
----------------------------
On the field-sample grid of the scalar system (``os`` samples per pixel, spacing ``ds = p / os``)::

    t(x) = sum_{delta in taps} G_delta(x - delta ds),      G_delta(y) = g[l(y), delta]

a sum of shifted copies of per-level responses (linear in the one-hot level maps: no neighbour-dependent
nonlinearity). Its Fourier coefficients are ``T(q) = sum_delta sum_l g[l, delta] Phi_delta(q) F_l(q)`` with
``Phi_delta(q) = exp(-i 2 pi (qy dy / (Ny os) + qx dx / (Nx os)))`` and ``F_l`` the coefficients of the
indicator of level l, so the same parameters are fitted in the Fourier domain (least squares on RCWA
order amplitudes) and applied in the sample domain (``apply``, exact: sample shifts commute with
sampling a pixelated map). Kinds:

* ``"identity"``: ``g[l, 0] = exp(i l Delta)``: the scalar TEA plate (exactly ``exp(i phi)``).
* ``"tau"``: ``g[l, 0] = tau_l``, the uniform-slab transmission of level l (``rcwa.uniform_level_transmission``;
  equal to TEA for relief etched into the substrate, Fabry-Perot ripple for TiO2/Si films on glass).
* ``"kernel"``: ``g[l, delta] = tau_l k_delta``: per-level slab transmission followed by a small complex
  low-pass/coupling kernel ``k`` (mirror symmetric in x and in y; ``sum k = 1`` so uniform slabs stay exact),
  fitted to RCWA cells. ``"separable"``: ``k = k_y (x) k_x`` fitted from 1-D gratings (TE -> k_y, TM -> k_x).
* ``"per_level"``: free ``g[l, delta]`` per level (each level's own pixel response), ``sum_delta g = tau_l``.

Taps are sample offsets ``|dy|, |dx| <= radius`` (default ``os``: +-1 pixel). The model refers to
x-polarised illumination; y-polarised illumination is the transpose (exact mirror symmetry of Maxwell's
equations), so y-polarised RCWA data enter fits as transposed cells and ``plate_fn(pol="y")`` transposes
the taps. Continuous phases (noise, blur, wavelength drift) are handled by writing
``g[l, delta] = exp(i l Delta) ghat[l, delta]`` and interpolating ``ghat`` linearly in ``phi / Delta``
(periodic in L): ``G_delta(x) = exp(i phi(x)) ghat(phi(x), delta)``. For the identity model ``ghat = 1``, so
``apply`` returns exactly ``exp(i phi)`` for any phi.

Multislice model (``MultisliceModel``)
--------------------------------------
Measured on RCWA cells cut from compiled 16-level fused-silica plates (2.08 lambda deep relief;
reports/rigorous_pitch.md), the linear models above recover none of the TEA error (in-band ``D`` at the best
plane vs cross-validated tau + kernel: 0.132 vs 0.132 at pitch 4 lambda, 0.317 vs 0.325 at 2 lambda, 0.638 vs
0.629 at lambda): the error is not a blur of the TEA field but diffraction *inside* the relief while the phase
accumulates. ``MultisliceModel`` propagates a plane wave through the L-1 slices of the staircase with the
angular spectrum (split-step, ``multislice``), has no fitted parameters, and removes most of it (2-D cells:
D 0.132 -> 0.052 at 4 lambda, 0.317 -> 0.063 at 2 lambda, 0.638 -> 0.176 at lambda, 1.11 -> 0.33 at
lambda/2; converged 1-D gratings at 4 lambda: 0.097 -> 0.017 (TE) / 0.029 (TM)). Its residual (reflections,
polarisation, waveguiding) grows below lambda. It is applied on the system grid by tiled fine-grid
propagation and box averaging (exactly ``exp(i phi)`` for zero thickness), optionally followed by a fitted
residual kernel (``fit_residual_kernel``; measured to add nothing above lambda/2).

Thick plates and the gaps
-------------------------
A multislice (or RCWA) plate maps the field at the bottom of its relief to the field at the top, i.e. it
contains the propagation through its own thickness H. A scalar design with plate planes d apart is then
realised with relief-to-relief gaps ``d - H`` and end gaps ``d_0 - (H - z)``, ``d_K - z`` (``z``: depth of the
effective thin-element plane below the relief top). ``rigorous_draw`` builds such a ``DeviceDraw``
(``plate_fn`` + ``gap_scale``); without the gap correction every gap would grow by H, a geometry error the
scalar system is very sensitive to at small pitch.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from .rcwa import (Material, ReliefResult, get_material, pixel_fourier_coefficients, slice_thickness,
                   uniform_level_transmission)

__all__ = [
    "OrderSample",
    "band_mask",
    "samples_from_result",
    "tea_orders",
    "level_indicator_orders",
    "pooled_error",
    "tea_discrepancy",
    "best_reference_plane",
    "make_taps",
    "tap_phases",
    "PixelModel",
    "multislice_reference",
    "multislice",
    "MultisliceModel",
    "fit_residual_kernel",
    "fit_pixel_model",
    "fit_separable_1d",
    "cross_validate",
    "tea_vs_rcwa",
    "build_model",
    "make_plate_fn",
    "relief_height_wl",
    "rigorous_draw",
]

TWO_PI = 2.0 * math.pi
KINDS = ("identity", "tau", "kernel", "separable", "per_level")


# ------------------------------------------------------------------------------------------------
# samples (RCWA cells in the x-polarised frame)
# ------------------------------------------------------------------------------------------------

def band_mask(fy: np.ndarray, fx: np.ndarray, n_out: float = 1.0, f_band: Optional[float] = None) -> np.ndarray:
    """Orders ``(fy, fx)`` (1/lambda) that propagate in the output medium and lie in ``|fx|, |fy| <= f_band``."""
    FY, FX = np.meshgrid(np.asarray(fy, dtype=np.float64), np.asarray(fx, dtype=np.float64), indexing="ij")
    m = FY ** 2 + FX ** 2 < float(np.real(n_out)) ** 2
    if f_band is not None:
        tol = 1e-12 * max(1.0, float(f_band))
        m &= (np.abs(FX) <= f_band + tol) & (np.abs(FY) <= f_band + tol)
    return m


@dataclass
class OrderSample:
    """RCWA order amplitudes of one periodic cell, expressed for x-polarised illumination.

    ``amp[qy + My, qx + Mx]``: normalised co-polarised amplitudes at the output face; ``kz``: normalised
    longitudinal wave number in the output medium; ``mask``: orders used in comparisons and fits.
    y-polarised results are stored transposed (map and orders), which is exact by mirror symmetry.
    """

    level_map: np.ndarray
    amp: np.ndarray
    kz: np.ndarray
    n_out: float
    mask: np.ndarray
    pitch_wl: float
    levels: int
    tag: str = ""
    group: str = ""

    @property
    def My(self) -> int:
        return (self.amp.shape[0] - 1) // 2

    @property
    def Mx(self) -> int:
        return (self.amp.shape[1] - 1) // 2

    def at_plane(self, delta: float) -> np.ndarray:
        """Amplitudes referred to a plane ``delta`` wavelengths below the output face (masked orders only)."""
        if delta == 0.0:
            return self.amp
        ph = np.exp(-1j * TWO_PI * (self.kz - self.n_out) * float(delta))
        return np.where(self.mask, self.amp * ph, self.amp)

    def tea(self) -> np.ndarray:
        return tea_orders(self.level_map, self.levels, self.My, self.Mx)


def samples_from_result(res: ReliefResult, f_band: Optional[float] = None, pols: Sequence[str] = ("x", "y"),
                        tag: str = "", group: Optional[str] = None) -> List[OrderSample]:
    """``OrderSample`` per polarisation of a ``ReliefResult`` (y-polarised data transposed into the x frame)."""
    kz = res.kz_out()
    mask = band_mask(res.fy, res.fx, complex(res.n_out).real, f_band)
    out = []
    for pol in pols:
        if pol not in ("x", "y"):
            raise ValueError(f"pol must be 'x' or 'y', got {pol!r}")
        if pol == "x":
            lm, amp, k, mk = res.level_map, res.t["x"], kz, mask
        else:
            lm, amp, k, mk = res.level_map.T, res.t["y"].T, kz.T, mask.T
        out.append(OrderSample(np.ascontiguousarray(lm), np.ascontiguousarray(amp), np.ascontiguousarray(k),
                               float(complex(res.n_out).real), np.ascontiguousarray(mk), float(res.pitch_wl),
                               int(res.levels), tag=f"{tag}/{pol}" if tag else pol,
                               group=group if group is not None else tag))
    return out


# ------------------------------------------------------------------------------------------------
# Fourier coefficients of level maps
# ------------------------------------------------------------------------------------------------

def level_indicator_orders(level_map: np.ndarray, levels: int, My: int, Mx: int) -> np.ndarray:
    """(L, 2My+1, 2Mx+1) exact Fourier coefficients of the indicator map of every level."""
    lv = torch.as_tensor(np.asarray(level_map, dtype=np.int64))
    onehot = torch.nn.functional.one_hot(lv, int(levels)).permute(2, 0, 1).to(torch.complex128)
    return pixel_fourier_coefficients(onehot, int(My), int(Mx)).numpy()


def tea_orders(level_map: np.ndarray, levels: int, My: int, Mx: int) -> np.ndarray:
    """Thin-element prediction: exact Fourier coefficients of ``exp(i l Delta)`` (2My+1, 2Mx+1)."""
    lv = torch.as_tensor(np.asarray(level_map, dtype=np.int64)).to(torch.float64)
    v = torch.polar(torch.ones_like(lv), lv * (TWO_PI / int(levels)))
    return pixel_fourier_coefficients(v, int(My), int(Mx)).numpy()


def tap_phases(taps: np.ndarray, Ny: int, Nx: int, os_: int, My: int, Mx: int) -> np.ndarray:
    """(Q, 2My+1, 2Mx+1) ``Phi_delta(q) = exp(-i 2 pi (qy dy / (Ny os) + qx dx / (Nx os)))``."""
    qy = np.arange(-My, My + 1, dtype=np.float64)
    qx = np.arange(-Mx, Mx + 1, dtype=np.float64)
    dy = taps[:, 0].astype(np.float64)[:, None, None]
    dx = taps[:, 1].astype(np.float64)[:, None, None]
    return np.exp(-1j * TWO_PI * (qy[None, :, None] * dy / (Ny * os_) + qx[None, None, :] * dx / (Nx * os_)))


# ------------------------------------------------------------------------------------------------
# discrepancy metrics
# ------------------------------------------------------------------------------------------------

def pooled_error(preds: Sequence[np.ndarray], samples: Sequence[OrderSample], delta: float = 0.0) -> float:
    """``sqrt(sum |pred - a|^2 / sum |c_TEA|^2)`` over the masked orders of all samples (a at plane delta)."""
    num = 0.0
    den = 0.0
    for b, s in zip(preds, samples):
        a = s.at_plane(delta)
        c = s.tea()
        num += float(np.sum(np.abs(b - a)[s.mask] ** 2))
        den += float(np.sum(np.abs(c)[s.mask] ** 2))
    return math.sqrt(num / den) if den > 0 else float("nan")


def tea_discrepancy(samples: Sequence[OrderSample], delta: float = 0.0) -> Dict[str, Any]:
    """TEA-vs-RCWA discrepancy: pooled ``D`` and per-sample values (same normalisation)."""
    preds = [s.tea() for s in samples]
    per = [pooled_error([b], [s], delta) for b, s in zip(preds, samples)]
    return {"pooled": pooled_error(preds, samples, delta), "per_sample": per,
            "tags": [s.tag for s in samples]}


def best_reference_plane(samples: Sequence[OrderSample], lo: float = -1.0, hi: float = 3.0,
                         n: int = 81) -> Tuple[float, Dict[str, Any]]:
    """Plane offset ``delta`` (wavelengths below the output face) that minimises the pooled TEA discrepancy.

    Grid search on [lo, hi] followed by a parabolic refinement around the best grid point.
    """
    grid = np.linspace(lo, hi, int(n))
    vals = np.array([tea_discrepancy(samples, float(d))["pooled"] for d in grid])
    i = int(np.argmin(vals))
    best = float(grid[i])
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            best = float(grid[i] + 0.5 * (y0 - y2) / den * (grid[1] - grid[0]))
    return best, {"grid": grid.tolist(), "D": vals.tolist(), "D_at_best": tea_discrepancy(samples, best)["pooled"],
                  "D_at_face": tea_discrepancy(samples, 0.0)["pooled"]}


# ------------------------------------------------------------------------------------------------
# the pixel model
# ------------------------------------------------------------------------------------------------

def make_taps(radius: int) -> np.ndarray:
    """(Q, 2) integer sample offsets (dy, dx), ``|dy|, |dx| <= radius``, the zero tap first."""
    r = int(radius)
    taps = [(0, 0)] + [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if (a, b) != (0, 0)]
    return np.asarray(taps, dtype=np.int64)


def _orbits(taps: np.ndarray) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Mirror-symmetry orbits (|dy|, |dx|) of the taps; returns (orbit keys, orbit index per tap)."""
    keys: List[Tuple[int, int]] = []
    idx = np.empty(len(taps), dtype=np.int64)
    for i, (a, b) in enumerate(taps):
        k = (abs(int(a)), abs(int(b)))
        if k not in keys:
            keys.append(k)
        idx[i] = keys.index(k)
    return keys, idx


def _ste(phi: Tensor, t: Tensor) -> Tensor:
    """Value ``t``, gradient of the thin element ``exp(i phi)`` (straight-through)."""
    if not phi.requires_grad:
        return t
    base = torch.complex(torch.cos(phi), torch.sin(phi)).to(t.dtype)
    return base + (t - base).detach()


def _shift_add(out: Tensor, v: Tensor, dy: int, dx: int, periodic: bool) -> Tensor:
    """``out[..., i, j] += v[..., i - dy, j - dx]`` with zero fill (or circular shift if ``periodic``)."""
    if periodic:
        return out + torch.roll(v, shifts=(dy, dx), dims=(-2, -1))
    H, W = v.shape[-2:]
    if abs(dy) >= H or abs(dx) >= W:
        return out
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = out[..., yd, xd] + v[..., ys, xs]     # in-place slice add (autograd: CopySlices)
    return out


def _cplx(a: np.ndarray) -> list:
    a = np.asarray(a, dtype=np.complex128)
    return np.stack([a.real, a.imag], axis=-1).tolist()


def _uncplx(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a[..., 0] + 1j * a[..., 1]


@dataclass
class PixelModel:
    """Linear pixel-response model ``t = sum_delta shift_delta(g[l(.), delta])`` (see module docstring).

    ``ghat[l, q] = g[l, q] exp(-i l Delta)`` is stored (the correction relative to TEA), ``taps[q] = (dy, dx)``
    in field samples (``os`` per pixel), for x-polarised illumination.
    """

    levels: int
    os: int
    kind: str
    taps: np.ndarray
    ghat: np.ndarray
    tau: np.ndarray
    pitch_wl: Optional[float] = None
    material: Optional[dict] = None
    z_ref: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.taps = np.asarray(self.taps, dtype=np.int64).reshape(-1, 2)
        self.ghat = np.asarray(self.ghat, dtype=np.complex128).reshape(int(self.levels), len(self.taps))
        self.tau = np.asarray(self.tau, dtype=np.complex128).reshape(int(self.levels))
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        self._cache: Dict[Any, Tensor] = {}

    # ---- constructors ------------------------------------------------------------------------
    @classmethod
    def identity(cls, levels: int, os: int = 2) -> "PixelModel":
        """The scalar TEA plate: ``t = exp(i phi)``."""
        L = int(levels)
        return cls(L, int(os), "identity", make_taps(0), np.ones((L, 1)), np.exp(1j * TWO_PI * np.arange(L) / L))

    @classmethod
    def from_tau(cls, tau: np.ndarray, os: int = 2, **kw: Any) -> "PixelModel":
        """Per-level transmission only (no coupling): ``g[l, 0] = tau_l``."""
        tau = np.asarray(tau, dtype=np.complex128)
        L = tau.size
        ghat = (tau * np.exp(-1j * TWO_PI * np.arange(L) / L))[:, None]
        return cls(L, int(os), "tau", make_taps(0), ghat, tau, **kw)

    @property
    def is_identity(self) -> bool:
        return len(self.taps) == 1 and bool(np.all(self.ghat == 1.0))

    @property
    def delta(self) -> float:
        return TWO_PI / self.levels

    def g(self) -> np.ndarray:
        """(L, Q) per-level tap responses ``g[l, q] = ghat[l, q] exp(i l Delta)``."""
        return self.ghat * np.exp(1j * self.delta * np.arange(self.levels))[:, None]

    def kernel(self) -> np.ndarray:
        """(2r+1, 2r+1) tap weights for the kernel kinds (``g[l] = tau_l k``), ``None`` otherwise."""
        r = int(np.abs(self.taps).max()) if len(self.taps) else 0
        k = np.zeros((2 * r + 1, 2 * r + 1), dtype=np.complex128)
        g = self.g()
        with np.errstate(divide="ignore", invalid="ignore"):
            row = g[0] / self.tau[0]
        for (a, b), v in zip(self.taps, row):
            k[a + r, b + r] = v
        return k

    # ---- Fourier domain ----------------------------------------------------------------------
    def orders(self, level_map: np.ndarray, My: int, Mx: int) -> np.ndarray:
        """Exact Fourier coefficients (2My+1, 2Mx+1) of the model transmission of a periodic cell."""
        lm = np.asarray(level_map, dtype=np.int64)
        Ny, Nx = lm.shape
        F = level_indicator_orders(lm, self.levels, My, Mx)                  # (L, a, b)
        Phi = tap_phases(self.taps, Ny, Nx, self.os, My, Mx)                 # (Q, a, b)
        return np.einsum("lq,qab,lab->ab", self.g(), Phi, F)

    # ---- sample domain -----------------------------------------------------------------------
    def _tables(self, device: torch.device, cdtype: torch.dtype) -> Tensor:
        key = (str(device), cdtype)
        t = self._cache.get(key)
        if t is None:
            t = torch.as_tensor(self.ghat, dtype=torch.complex128).to(device=device, dtype=cdtype)
            self._cache[key] = t
        return t

    def apply(self, phi: Tensor, periodic: bool = False, pol: str = "x") -> Tensor:
        """Complex transmission on the sample grid from the depth map ``phi`` (..., H, W) in phase units.

        ``t = sum_q S_q[ exp(i phi) ghat(phi, q) ]`` where ``S_q`` shifts by the tap offset (zero fill: the
        opaque mount outside the plate; ``periodic`` uses circular shifts) and ``ghat(phi, q)`` interpolates
        the per-level corrections linearly in ``phi / Delta`` (exact table look-up for quantised phases).
        ``pol="y"`` transposes the taps (y-polarised illumination).
        """
        if pol not in ("x", "y"):
            raise ValueError(f"pol must be 'x' or 'y', got {pol!r}")
        if not torch.is_floating_point(phi):
            raise TypeError(f"phi must be a real floating tensor, got {phi.dtype}")
        cdtype = torch.complex128 if phi.dtype == torch.float64 else torch.complex64
        base = torch.complex(torch.cos(phi), torch.sin(phi))
        if self.is_identity:
            return base
        L = self.levels
        u = torch.remainder(phi.detach() / self.delta, L)
        near = torch.round(u)
        snap = (u - near).abs() < 1e-5
        l0f = torch.where(snap, near, torch.floor(u))
        w = torch.where(snap, torch.zeros_like(u), u - l0f).to(phi.dtype)
        l0 = torch.remainder(l0f, L).long()
        l1 = torch.remainder(l0 + 1, L)
        tab = self._tables(phi.device, cdtype)                                # (L, Q)
        interp = bool(torch.any(w != 0))
        out = torch.zeros(phi.shape, dtype=cdtype, device=phi.device)
        for q, (dy, dx) in enumerate(self.taps.tolist()):
            if pol == "y":
                dy, dx = dx, dy
            col = tab[:, q]
            if not bool(torch.any(col != 0)):
                continue
            gq = col[l0]
            if interp:
                gq = gq + w.to(cdtype) * (col[l1] - gq)
            out = _shift_add(out, base * gq, int(dy), int(dx), periodic)
        return out

    def plate_fn(self, pol: str = "x") -> Callable[[int, Tensor], Tensor]:
        """``DeviceDraw.plate_fn``: ``(k, phi (P*os, P*os)) -> complex transmission`` (same for every plate)."""
        def fn(k: int, phi: Tensor) -> Tensor:
            return self.apply(phi, periodic=False, pol=pol)
        fn.model = self  # type: ignore[attr-defined]
        return fn

    # ---- (de)serialisation -------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"levels": self.levels, "os": self.os, "kind": self.kind, "taps": self.taps.tolist(),
                "ghat": _cplx(self.ghat), "tau": _cplx(self.tau), "pitch_wl": self.pitch_wl,
                "material": self.material, "z_ref": self.z_ref, "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "PixelModel":
        return cls(int(d["levels"]), int(d["os"]), d["kind"], np.asarray(d["taps"]), _uncplx(d["ghat"]),
                   _uncplx(d["tau"]), d.get("pitch_wl"), d.get("material"), float(d.get("z_ref", 0.0)),
                   dict(d.get("info", {})))

    def save(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PixelModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------------------------------------
# multislice (split-step angular spectrum) model of the relief
# ------------------------------------------------------------------------------------------------

def multislice_reference(levels: int, material: Union[str, Material, float, complex]) -> np.ndarray:
    """(L-1,) reference indices ``n0_m = 1 + (Re n - 1)(L - m)/L`` (slices m = 1..L-1): the mean index of
    slice m when the levels are uniformly distributed (independent of the map, so tiling does not matter)."""
    mat = get_material(material)
    L = int(levels)
    m = np.arange(1, L, dtype=np.float64)
    return 1.0 + (complex(mat.n).real - 1.0) * (L - m) / L


def multislice(level: Tensor, start: Tensor, dx_wl: float, levels: int,
               material: Union[str, Material, float, complex] = "fused_silica") -> Tensor:
    """Scalar split-step propagation of ``start`` through the relief staircase (periodic FFT grid).

    ``level`` (..., H, W) integer-valued levels (0..L-1) on a grid of spacing ``dx_wl`` wavelengths,
    ``start`` (..., H, W) complex field entering the relief from the substrate. Slice m (m = 1..L-1,
    thickness ``s``, substrate first) is a thin screen ``exp(i 2 pi (n_m(x) - n0_m) s)`` (``n_m = n`` where
    ``level >= m``, else 1) between half steps of the angular-spectrum propagator of the reference medium
    ``n0_m`` (``multislice_reference``): ``H_m = exp(i pi s (kz_m - 1))``, ``kz_m = sqrt(n0_m^2 - f^2)``
    (``Im kz >= 0``: evanescent components decay). The carrier is taken relative to air, so a uniform level-l
    region gives exactly the TEA phase ``2 pi (n - 1) l s = l Delta`` and an all-air relief is the identity.
    Strang splitting; consecutive half steps are merged (L FFT pairs in total). Ignores reflections and
    polarisation (RCWA captures those); exact in the thin limit, where it reduces to TEA.
    """
    mat = get_material(material)
    L = int(levels)
    s = 1.0 / ((complex(mat.n).real - 1.0) * L)
    n = complex(mat.n)
    n0 = multislice_reference(L, mat)
    H, W = level.shape[-2:]
    dev = start.device
    cdt = start.dtype
    fy = torch.fft.fftfreq(H, d=float(dx_wl), dtype=torch.float64, device=dev)
    fx = torch.fft.fftfreq(W, d=float(dx_wl), dtype=torch.float64, device=dev)
    F2 = (fy[:, None] ** 2 + fx[None, :] ** 2).to(torch.complex128)

    def half(m: int) -> Tensor:
        kz = torch.sqrt(complex(n0[m - 1]) ** 2 - F2)
        kz = torch.where(kz.imag < 0, -kz, kz)
        return torch.exp(1j * math.pi * s * (kz - 1.0))

    u = start
    Hstep = half(1)
    for m in range(1, L):
        u = torch.fft.ifft2(torch.fft.fft2(u) * Hstep.to(cdt))
        # screen factors computed as complex128 scalars (torch.where on Python scalars would round them to
        # the default complex64 dtype: ~1e-7 phase errors per slice)
        e_in = complex(np.exp(1j * TWO_PI * s * (n - complex(n0[m - 1]))))
        e_out = complex(np.exp(1j * TWO_PI * s * (1.0 - complex(n0[m - 1]))))
        scr = torch.where(level >= m, torch.tensor(e_in, dtype=torch.complex128, device=dev),
                          torch.tensor(e_out, dtype=torch.complex128, device=dev))
        u = u * scr.to(cdt)
        Hstep = half(m) * half(m + 1) if m < L - 1 else half(L - 1)
    if L > 1:
        u = torch.fft.ifft2(torch.fft.fft2(u) * Hstep.to(cdt))
    return u


def _kernel_phases_cell(taps: np.ndarray, Ny: int, Nx: int, os_: int, My: int, Mx: int, k: np.ndarray) -> np.ndarray:
    """Fourier multiplier ``K(q) = sum_t k_t Phi_t(q)`` of a sample-grid kernel on a periodic cell."""
    return np.einsum("q,qab->ab", k, tap_phases(taps, Ny, Nx, os_, My, Mx))


@dataclass
class MultisliceModel:
    """Rigorous-corrected pixel model: multislice propagation through the etched staircase + optional
    fitted residual kernel (see ``multislice``; plan 8.3).

    * ``orders(level_map, My, Mx)``: Fourier coefficients of the model field of a periodic cell (fine grid of
      spacing <= ``dx_wl``; compared with RCWA at the output face).
    * ``apply(phi)``: transmission on the scalar system's sample grid (``os`` samples per pixel): the depth
      map is snapped to the staircase (``q = clamp(round(phi / Delta), 0, L-1)``; any remainder
      ``phi - q Delta``, e.g. etch noise, is applied as a thin screen at the top), upsampled by ``r`` to the
      fine grid, propagated tile by tile (tiles with a halo of ``halo_wl`` wavelengths, zero field outside
      the plate: the opaque mount), and box-averaged back over each system sample. The scalar system
      represents TEA as ``exp(i phi)`` constant over each sample, which is exactly the box average of the
      thin-element field, so the model reduces to the scalar plate for zero relief thickness and the
      rigorous correction is represented consistently with the TEA it replaces.
    * ``tau``: per-level slab transmissions (Fabry-Perot of a relief film on a different substrate); the
      start field is ``tau_l exp(-i l Delta)`` (1 for relief etched into the substrate).
    * ``kernel_taps``/``kernel``: residual kernel (sample offsets, weights summing to 1) applied after the
      box average, fitted to RCWA (``fit_residual_kernel``); ``None`` = pure multislice.
    """

    pitch_wl: float
    levels: int
    material: Material
    os: int = 2
    dx_wl: float = 1.0 / 16.0
    halo_wl: float = 8.0                 # tile halo; in-band tiling error 0.2 % at lambda/2, 0.06 % at lambda
    tau: Optional[np.ndarray] = None
    kernel_taps: Optional[np.ndarray] = None
    kernel: Optional[np.ndarray] = None
    info: Dict[str, Any] = field(default_factory=dict)
    kind: str = "multislice"
    max_fine: int = 1536

    def __post_init__(self) -> None:
        self.material = get_material(self.material)
        if self.tau is not None:
            self.tau = np.asarray(self.tau, dtype=np.complex128).reshape(int(self.levels))
        if self.kernel is not None:
            self.kernel_taps = np.asarray(self.kernel_taps, dtype=np.int64).reshape(-1, 2)
            self.kernel = np.asarray(self.kernel, dtype=np.complex128).reshape(-1)

    @property
    def delta(self) -> float:
        return TWO_PI / int(self.levels)

    def fine_factor(self) -> int:
        """Fine samples per system sample, ``r = ceil(p / (os dx_wl))``."""
        return max(1, int(math.ceil(float(self.pitch_wl) / (int(self.os) * float(self.dx_wl)) - 1e-9)))

    def _tau_hat(self) -> Optional[np.ndarray]:
        if self.tau is None:
            return None
        th = self.tau * np.exp(-1j * self.delta * np.arange(int(self.levels)))
        return None if np.allclose(th, 1.0, atol=1e-14, rtol=0) else th

    # ---- periodic cells (Fourier domain) ----------------------------------------------------------
    def cell_field(self, level_map: np.ndarray) -> Tuple[Tensor, int, int]:
        """Model field on the fine grid of a periodic cell; returns (field, samples per pixel y, x)."""
        lm = torch.as_tensor(np.asarray(level_map, dtype=np.int64))
        Ny, Nx = lm.shape
        spp = int(self.os) * self.fine_factor()
        sy = 1 if Ny == 1 else spp
        sx = 1 if Nx == 1 else spp
        lf = lm.repeat_interleave(sy, 0).repeat_interleave(sx, 1)
        th = self._tau_hat()
        start = (torch.ones(lf.shape, dtype=torch.complex128) if th is None
                 else torch.as_tensor(th, dtype=torch.complex128)[lf])
        u = multislice(lf, start, float(self.pitch_wl) / spp, self.levels, self.material)
        return u, sy, sx

    def orders(self, level_map: np.ndarray, My: int, Mx: int) -> np.ndarray:
        """Fourier coefficients (2My+1, 2Mx+1) of the model field of a periodic cell.

        Fine sample i holds the field on ``[i dx, (i+1) dx)`` (the level map is upsampled by repetition, so
        pixel edges fall on sample edges), hence the exact coefficients of that piecewise-constant field are
        ``DFT(q) / N_f * sinc(q / N_f) exp(-i pi q / N_f)`` per axis: the same convention as
        ``pixel_fourier_coefficients`` (and RCWA), so the zero-thickness limit equals ``tea_orders`` exactly.
        """
        u, _, _ = self.cell_field(level_map)
        Hf, Wf = u.shape
        U = (torch.fft.fft2(u) / (Hf * Wf)).numpy()
        qy = np.arange(-My, My + 1)
        qx = np.arange(-Mx, Mx + 1)
        T = U[np.ix_(qy % Hf, qx % Wf)]
        cy = np.sinc(qy / Hf) * np.exp(-1j * math.pi * qy / Hf)
        cx = np.sinc(qx / Wf) * np.exp(-1j * math.pi * qx / Wf)
        T = T * cy[:, None] * cx[None, :]
        if self.kernel is not None:
            lm = np.asarray(level_map)
            T = T * _kernel_phases_cell(self.kernel_taps, lm.shape[0], lm.shape[1], int(self.os), My, Mx,
                                        self.kernel)
        return T

    # ---- system grid --------------------------------------------------------------------------------
    def apply(self, phi: Tensor, pol: str = "x", tile: Optional[int] = None) -> Tensor:
        """Transmission (H, W) complex on the system grid from the depth map ``phi`` (H, W) (see class doc)."""
        if pol not in ("x", "y"):
            raise ValueError(f"pol must be 'x' or 'y', got {pol!r}")
        if phi.dim() != 2:
            raise ValueError(f"phi must be (H, W), got {tuple(phi.shape)}")
        L = int(self.levels)
        dev = phi.device
        cdt = torch.complex128 if phi.dtype == torch.float64 else torch.complex64
        p = phi.detach().to(torch.float64)
        q = torch.clamp(torch.round(p / self.delta), 0, L - 1)
        resid = p - q * self.delta                                       # sub-level remainder (noise)
        H, W = p.shape
        r = self.fine_factor()
        dxs = float(self.pitch_wl) / int(self.os)                        # system sample spacing (wavelengths)
        h = max(1, int(math.ceil(float(self.halo_wl) / dxs)))           # halo in system samples
        if tile is None:
            tile = max(4, self.max_fine // r - 2 * h)
        T = int(min(tile, max(H, W)))
        nty, ntx = -(-H // T), -(-W // T)
        Hp, Wp = nty * T + 2 * h, ntx * T + 2 * h
        # padded system-grid maps: level index, start amplitude (0 outside the plate: opaque mount)
        lev = torch.zeros(Hp, Wp, dtype=torch.int64, device=dev)
        lev[h:h + H, h:h + W] = q.long()
        th = self._tau_hat()
        amp = torch.zeros(Hp, Wp, dtype=cdt, device=dev)
        if th is None:
            amp[h:h + H, h:h + W] = 1.0
        else:
            amp[h:h + H, h:h + W] = torch.as_tensor(th, dtype=torch.complex128, device=dev).to(cdt)[q.long()]
        S = T + 2 * h
        lt = lev.unfold(0, S, T).unfold(1, S, T).reshape(-1, S, S)            # (n_tiles, S, S)
        at = amp.unfold(0, S, T).unfold(1, S, T).reshape(-1, S, S)
        out = torch.empty(nty * ntx, T, T, dtype=cdt, device=dev)
        per = max(1, int(2 ** 24 // ((S * r) ** 2)))                        # tiles per batch (~16M samples)
        dx_f = dxs / r
        for b0 in range(0, lt.shape[0], per):
            lf = lt[b0:b0 + per].repeat_interleave(r, 1).repeat_interleave(r, 2)
            af = at[b0:b0 + per].repeat_interleave(r, 1).repeat_interleave(r, 2)
            u = multislice(lf, af, dx_f, L, self.material)
            u = u.reshape(u.shape[0], S, r, S, r).mean(dim=(2, 4))          # box average to system samples
            out[b0:b0 + per] = u[:, h:h + T, h:h + T]
        t = out.reshape(nty, ntx, T, T).permute(0, 2, 1, 3).reshape(nty * T, ntx * T)[:H, :W]
        t = t * torch.polar(torch.ones_like(resid), resid).to(cdt)
        if self.kernel is not None:
            acc = torch.zeros_like(t)
            for (dy, dx), kv in zip(self.kernel_taps.tolist(), self.kernel.tolist()):
                if pol == "y":
                    dy, dx = dx, dy
                acc = _shift_add(acc, t * complex(kv), int(dy), int(dx), False)
            t = acc
        return t

    def plate_fn(self, pol: str = "x", ste: bool = False) -> Callable[[int, Tensor], Tensor]:
        """``DeviceDraw.plate_fn``. The multislice field is a step function of the level map, so it has no
        useful phase gradient; with ``ste=True`` the value is the multislice field and the gradient is the
        thin-element one (``exp(i phi) + (t_ms - exp(i phi)).detach()``), for rigorous-in-the-loop training."""
        def fn(k: int, phi: Tensor) -> Tensor:
            with torch.no_grad():
                t = self.apply(phi, pol=pol)
            return _ste(phi, t) if ste else t
        fn.model = self  # type: ignore[attr-defined]
        return fn

    def to_dict(self) -> dict:
        return {"kind": self.kind, "pitch_wl": self.pitch_wl, "levels": self.levels,
                "material": {"name": self.material.name, "n": [complex(self.material.n).real,
                                                               complex(self.material.n).imag],
                             "n_substrate": [complex(self.material.n_substrate).real,
                                             complex(self.material.n_substrate).imag]},
                "os": self.os, "dx_wl": self.dx_wl, "halo_wl": self.halo_wl,
                "tau": None if self.tau is None else _cplx(self.tau),
                "kernel_taps": None if self.kernel is None else self.kernel_taps.tolist(),
                "kernel": None if self.kernel is None else _cplx(self.kernel), "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "MultisliceModel":
        m = d["material"]
        mat = Material(m["name"], complex(*m["n"]), complex(*m["n_substrate"]))
        return cls(float(d["pitch_wl"]), int(d["levels"]), mat, int(d["os"]), float(d["dx_wl"]),
                   float(d["halo_wl"]), None if d.get("tau") is None else _uncplx(d["tau"]),
                   None if d.get("kernel") is None else np.asarray(d["kernel_taps"]),
                   None if d.get("kernel") is None else _uncplx(d["kernel"]), dict(d.get("info", {})))


def fit_residual_kernel(samples: Sequence[OrderSample], base: Sequence[np.ndarray], os: int = 2,
                        radius: int = 1, ridge: float = 1e-3, z_ref: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror-symmetric kernel ``k`` (sum 1) with ``a(q) ~ K(q) base(q)`` (least squares, masked orders).

    Returns ``(taps, k)``: the tap offsets (system samples) and weights, for ``MultisliceModel.kernel``.
    """
    taps = make_taps(int(radius))
    _, oidx = _orbits(taps)
    n_orb = int(oidx.max()) + 1
    cnt = np.bincount(oidx, minlength=n_orb).astype(np.float64)
    rows_A, rows_b = [], []
    for s, bq in zip(samples, base):
        Ny, Nx = s.level_map.shape
        Phi = tap_phases(taps, Ny, Nx, int(os), s.My, s.Mx)
        orb = np.zeros((n_orb,) + Phi.shape[1:], dtype=np.complex128)
        for qi in range(len(taps)):
            orb[oidx[qi]] += Phi[qi]
        Psi = orb[1:] - cnt[1:, None, None]
        m = s.mask
        rows_A.append((bq[None] * Psi)[:, m].T)
        rows_b.append(s.at_plane(z_ref)[m] - bq[m])
    x = _ridge_solve(np.concatenate(rows_A), np.concatenate(rows_b), ridge)
    k_orb = np.empty(n_orb, dtype=np.complex128)
    k_orb[1:] = x
    k_orb[0] = 1.0 - np.sum(cnt[1:] * x)
    return taps, k_orb[oidx]


# ------------------------------------------------------------------------------------------------
# fitting
# ------------------------------------------------------------------------------------------------

def _design(samples: Sequence[OrderSample], taps: np.ndarray, orbit_idx: np.ndarray, n_orb: int,
            tau: np.ndarray, os_: int, kind: str, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linear system ``A x ~ b`` over the masked orders of all samples.

    With ``Psi_o = sum_{delta in orbit o} Phi_delta - |o|`` (zero at q = 0) and the zero tap eliminated
    through the sum rule:
    kernel:    T = tau_hat + sum_{o>0} k_o tau_hat Psi_o              (x = k_o, o > 0)
    per_level: T = tau_hat + sum_{l, o>0} g_lo F_l Psi_o              (x = g_lo)
    """
    L = tau.size
    rows_A, rows_b = [], []
    for s in samples:
        Ny, Nx = s.level_map.shape
        F = level_indicator_orders(s.level_map, L, s.My, s.Mx)               # (L, a, b)
        Phi = tap_phases(taps, Ny, Nx, os_, s.My, s.Mx)                      # (Q, a, b)
        orb = np.zeros((n_orb,) + Phi.shape[1:], dtype=np.complex128)
        cnt = np.zeros(n_orb)
        for q in range(len(taps)):
            orb[orbit_idx[q]] += Phi[q]
            cnt[orbit_idx[q]] += 1
        Psi = orb[1:] - cnt[1:, None, None]                                   # (n_orb-1, a, b)
        tau_hat = np.einsum("l,lab->ab", tau, F)
        m = s.mask
        b = s.at_plane(delta)[m] - tau_hat[m]
        if kind == "kernel":
            A = (tau_hat[None] * Psi)[:, m].T                                 # (n_q, n_orb-1)
        else:
            A = (F[:, None] * Psi[None]).reshape(L * (n_orb - 1), *Psi.shape[1:])[:, m].T
        rows_A.append(A)
        rows_b.append(b)
    return np.concatenate(rows_A, axis=0), np.concatenate(rows_b, axis=0)


def _ridge_solve(A: np.ndarray, b: np.ndarray, ridge: float) -> np.ndarray:
    """``argmin |A x - b|^2 + alpha |x|^2``, ``alpha = ridge * trace(A^H A) / n`` (complex, float64)."""
    G = A.conj().T @ A
    n = G.shape[0]
    alpha = float(ridge) * float(np.real(np.trace(G))) / max(n, 1)
    return np.linalg.solve(G + alpha * np.eye(n), A.conj().T @ b)


def fit_pixel_model(samples: Sequence[OrderSample], levels: int,
                    material: Union[str, Material, float, complex] = "fused_silica", *, os: int = 2,
                    radius: Optional[int] = None, kind: str = "kernel", z_ref: float = 0.0, ridge: float = 1e-8,
                    tau: Optional[np.ndarray] = None, incidence: str = "substrate",
                    pitch_wl: Optional[float] = None) -> PixelModel:
    """Least-squares fit of a ``PixelModel`` to RCWA order amplitudes (masked orders, plane ``z_ref``).

    ``kind``: ``"tau"`` (no fit), ``"kernel"`` (mirror-symmetric kernel shared by all levels) or
    ``"per_level"``. ``radius``: tap radius in samples (default ``os``, i.e. +-1 pixel). ``tau``: per-level
    slab transmissions (default: ``uniform_level_transmission``). Sum rules keep uniform slabs exact.
    The fit residual (in-sample) is stored in ``info["train_D"]``.
    """
    L = int(levels)
    mat = get_material(material)
    tau = uniform_level_transmission(L, mat, incidence) if tau is None else np.asarray(tau, dtype=np.complex128)
    if pitch_wl is None and samples:
        pitch_wl = samples[0].pitch_wl
    if kind == "tau":
        model = PixelModel.from_tau(tau, os, pitch_wl=pitch_wl, material=mat.describe(), z_ref=z_ref)
    elif kind in ("kernel", "per_level"):
        r = int(os if radius is None else radius)
        taps = make_taps(r)
        keys, oidx = _orbits(taps)
        n_orb = len(keys)
        A, b = _design(samples, taps, oidx, n_orb, tau, int(os), kind, z_ref)
        x = _ridge_solve(A, b, ridge)
        cnt = np.bincount(oidx, minlength=n_orb).astype(np.float64)          # taps per orbit
        if kind == "kernel":
            k_orb = np.empty(n_orb, dtype=np.complex128)
            k_orb[1:] = x
            k_orb[0] = 1.0 - np.sum(cnt[1:] * x)                              # sum rule: sum_q k_q = 1
            g = tau[:, None] * k_orb[oidx][None, :]
        else:
            X = x.reshape(L, n_orb - 1)
            g_orb = np.concatenate([(tau - X @ cnt[1:])[:, None], X], axis=1)  # sum rule per level
            g = g_orb[:, oidx]
        ghat = g * np.exp(-1j * TWO_PI * np.arange(L) / L)[:, None]
        model = PixelModel(L, int(os), kind, taps, ghat, tau, pitch_wl, mat.describe(), float(z_ref))
    else:
        raise ValueError(f"fit kind must be 'tau', 'kernel' or 'per_level', got {kind!r}")
    if samples:
        preds = [model.orders(s.level_map, s.My, s.Mx) for s in samples]
        model.info["train_D"] = pooled_error(preds, samples, z_ref)
        model.info["n_samples"] = len(samples)
        model.info["n_orders"] = int(sum(int(s.mask.sum()) for s in samples))
    model.info["radius"] = int(np.abs(model.taps).max())
    model.info["ridge"] = float(ridge)
    return model


def fit_separable_1d(samples_tm: Sequence[OrderSample], samples_te: Sequence[OrderSample], levels: int,
                     material: Union[str, Material, float, complex] = "fused_silica", *, os: int = 2,
                     radius: Optional[int] = None, z_ref: float = 0.0, ridge: float = 1e-8,
                     incidence: str = "substrate", pitch_wl: Optional[float] = None) -> PixelModel:
    """Separable kernel ``k(dy, dx) = k_y(dy) k_x(dx)`` from 1-D gratings.

    TM gratings (pixels along x, E across the grooves) fix ``k_x``; TE gratings, stored transposed in the
    x-polarised frame (``samples_from_result`` with pol "y"), fix ``k_y``. Each 1-D kernel is a symmetric
    kernel fit on its own data (maps of one pixel row/column only see the corresponding marginal).
    """
    r = int(os if radius is None else radius)
    kw = dict(os=os, radius=r, kind="kernel", z_ref=z_ref, ridge=ridge, incidence=incidence, pitch_wl=pitch_wl)
    mx = fit_pixel_model(samples_tm, levels, material, **kw)
    my = fit_pixel_model(samples_te, levels, material, **kw)
    kx, ky = mx.kernel(), my.kernel()
    # 1-D data only constrain the marginals: sum over the orthogonal axis
    kx1 = kx.sum(axis=0)
    ky1 = ky.sum(axis=1)
    k2 = np.outer(ky1, kx1)
    taps = make_taps(r)
    k = np.array([k2[a + r, b + r] for a, b in taps])
    tau = mx.tau
    L = int(levels)
    g = tau[:, None] * k[None, :]
    ghat = g * np.exp(-1j * TWO_PI * np.arange(L) / L)[:, None]
    model = PixelModel(L, int(os), "separable", taps, ghat, tau, pitch_wl if pitch_wl is not None else mx.pitch_wl,
                       mx.material, float(z_ref))
    model.info.update({"train_D_TM": mx.info.get("train_D"), "train_D_TE": my.info.get("train_D"),
                       "radius": r, "ridge": float(ridge)})
    return model


def cross_validate(samples: Sequence[OrderSample], levels: int, material: Union[str, Material, float, complex],
                   **fit_kw: Any) -> Dict[str, Any]:
    """Leave-one-group-out cross-validation of ``fit_pixel_model`` (groups = ``OrderSample.group``, so both
    polarisations of a cell are held out together). Returns the pooled held-out discrepancy ``D_cv`` and
    the per-group values; with a single group the in-sample value is returned (flagged)."""
    groups = sorted({s.group for s in samples})
    z = float(fit_kw.get("z_ref", 0.0))
    if len(groups) < 2:
        m = fit_pixel_model(samples, levels, material, **fit_kw)
        return {"D_cv": m.info.get("train_D"), "held_out": False, "per_group": {}}
    preds, held = [], []
    per = {}
    for gname in groups:
        train = [s for s in samples if s.group != gname]
        test = [s for s in samples if s.group == gname]
        m = fit_pixel_model(train, levels, material, **fit_kw)
        p = [m.orders(s.level_map, s.My, s.Mx) for s in test]
        per[gname] = pooled_error(p, test, z)
        preds += p
        held += test
    return {"D_cv": pooled_error(preds, held, z), "held_out": True, "per_group": per}


# ------------------------------------------------------------------------------------------------
# convenience: direct comparison and plate_fn factory
# ------------------------------------------------------------------------------------------------

def tea_vs_rcwa(level_map: np.ndarray, pitch_wl: float, levels: int,
                material: Union[str, Material, float, complex] = "fused_silica", orders: Any = 10, *,
                f_band: Optional[float] = None, z_ref: Union[float, str] = 0.0, model: Optional[PixelModel] = None,
                **rcwa_kw: Any) -> Dict[str, Any]:
    """TEA-vs-RCWA order-amplitude comparison for one phase patch (made periodic).

    Runs RCWA on the patch (both polarisations) and returns the in-band discrepancy ``D`` (see module
    docstring) per polarisation and averaged, the reference plane used (``z_ref="best"`` optimises it),
    the transmitted, reflected and cross-polarised powers, and, if ``model`` is given, the same metric for
    the model prediction. ``f_band``: optional band limit (1/lambda).
    """
    from .rcwa import solve_relief

    res = solve_relief(np.asarray(level_map), pitch_wl, levels, material, orders, **rcwa_kw)
    samples = samples_from_result(res, f_band, tag="patch")
    if z_ref == "best":
        z, _ = best_reference_plane(samples)
    else:
        z = float(z_ref)
    out: Dict[str, Any] = {"z_ref": z, "T": dict(res.T), "R": dict(res.R), "T_cross": dict(res.T_cross),
                           "energy_error": {p: res.energy_error(p) for p in ("x", "y")}, "timing": res.timing}
    for s, pol in zip(samples, ("x", "y")):
        out[f"D_{pol}"] = pooled_error([s.tea()], [s], z)
        if model is not None:
            out[f"D_model_{pol}"] = pooled_error([model.orders(s.level_map, s.My, s.Mx)], [s], z)
    out["D"] = pooled_error([s.tea() for s in samples], samples, z)
    if model is not None:
        out["D_model"] = pooled_error([model.orders(s.level_map, s.My, s.Mx) for s in samples], samples, z)
    return out


ModelLike = Union[str, PixelModel, MultisliceModel]


def build_model(pitch_wl: float, levels: int, material: Union[str, Material, float, complex] = "fused_silica",
                *, model: ModelLike = "multislice", os: int = 2, dx_wl: float = 1.0 / 16.0,
                incidence: str = "substrate", n_cells: int = 4, cell_px: Optional[int] = None,
                orders: Optional[int] = None, radius: Optional[int] = None, seed: int = 0,
                cache_dir: Optional[Union[str, Path]] = None, log: Callable[[str], None] = print,
                **rcwa_kw: Any) -> Union[PixelModel, MultisliceModel]:
    """The plate model used by ``make_plate_fn`` / ``rigorous_draw``.

    ``model``: a ``PixelModel`` / ``MultisliceModel`` instance (returned as is), or ``"multislice"`` (default:
    split-step propagation through the staircase, with the per-level slab transmission as start field for
    films on a different substrate), ``"tau"`` (per-level slab transmission only; identical to TEA for relief
    etched into the substrate), ``"identity"`` (TEA), or ``"kernel"`` (per-level slab transmission + coupling
    kernel fitted to ``n_cells`` random RCWA cells at the best reference plane; cell size and orders from
    ``pitch_check.default_cell``; cached as JSON in ``cache_dir`` if given; seconds to minutes of RCWA).
    """
    if isinstance(model, (PixelModel, MultisliceModel)):
        return model
    mat = get_material(material)
    L = int(levels)
    if model == "identity":
        return PixelModel.identity(L, os)
    tau = uniform_level_transmission(L, mat, incidence)
    if model == "tau":
        return PixelModel.from_tau(tau, os, pitch_wl=pitch_wl, material=mat.describe())
    if model == "multislice":
        return MultisliceModel(float(pitch_wl), L, mat, os=int(os), dx_wl=float(dx_wl),
                               tau=None if mat.single_material else tau)
    if model != "kernel":
        raise ValueError(f"unknown model {model!r}; expected 'multislice', 'tau', 'identity', 'kernel' "
                         f"or a model instance")
    from .pitch_check import default_cell
    from .rcwa import solve_relief

    n_px, M = default_cell(pitch_wl)
    n_px = int(cell_px or n_px)
    M = int(orders or M)
    key = f"kernel_p{pitch_wl:g}_L{L}_{mat.name}_{incidence}_os{os}_r{radius}_n{n_cells}_c{n_px}_M{M}_s{seed}"
    path = Path(cache_dir) / f"{key}.json" if cache_dir is not None else None
    if path is not None and path.exists():
        return PixelModel.load(path)
    rng = np.random.default_rng(seed)
    samples: List[OrderSample] = []
    for i in range(int(n_cells)):
        lm = rng.integers(0, L, size=(n_px, n_px))
        res = solve_relief(lm, pitch_wl, L, mat, M, incidence=incidence, **rcwa_kw)
        samples += samples_from_result(res, None, tag=f"cell{i}", group=f"cell{i}")
        log(f"build_model: RCWA cell {i + 1}/{n_cells} solved in {res.timing['seconds']:.1f} s")
    z, _ = best_reference_plane(samples)
    fitted = fit_pixel_model(samples, L, mat, os=os, radius=radius, kind="kernel", z_ref=z, incidence=incidence,
                             pitch_wl=pitch_wl, ridge=1e-3)
    if path is not None:
        fitted.save(path)
    return fitted


def make_plate_fn(pitch_wl: float, levels: int, material: Union[str, Material, float, complex] = "fused_silica",
                  *, model: ModelLike = "multislice", os: int = 2, pol: str = "x",
                  **kw: Any) -> Callable[[int, Tensor], Tensor]:
    """A ``DeviceDraw.plate_fn`` implementing the rigorous-corrected pixel model at ``pitch_wl`` (``build_model``).

    The callable maps ``(k, phi)`` (plate index, ``(P*os, P*os)`` depth map in phase units) to the complex
    transmission and carries the model as ``fn.model``. A thick-plate model (``"multislice"``) also needs the
    gap correction for the relief thickness: ``rigorous_draw`` returns the complete ``DeviceDraw``.
    """
    return build_model(pitch_wl, levels, material, model=model, os=os, **kw).plate_fn(pol)


def relief_height_wl(levels: int, material: Union[str, Material, float, complex]) -> float:
    """Relief thickness ``H = (L - 1) lambda / ((n - 1) L)`` in wavelengths."""
    return (int(levels) - 1) * slice_thickness(int(levels), material)


def rigorous_draw(system: Any, model: Union[PixelModel, MultisliceModel], *, z_cal_wl: float = 0.0,
                  pol: str = "x", extra: Optional[Callable[[int, int, Tensor], Tensor]] = None,
                  base: Optional[Any] = None, cache: Optional[dict] = None, ste: bool = False) -> Any:
    """``DeviceDraw`` that replaces every plate of ``system`` by ``model`` (thick-plate geometry included).

    For a thick model (``MultisliceModel``: field at the relief bottom -> field at the relief top) the gaps
    are corrected for the relief thickness H (module docstring): interior gaps ``d - H``, input gap
    ``d_0 - (H - z_cal)``, output gap ``d_K - z_cal`` (``z_cal_wl``: depth of the effective thin-element plane
    below the relief top, a one-parameter assembly calibration in [0, H]). Thin models (``PixelModel``)
    keep the gaps. Plate transmissions are cached per (stack, plate) and reused while that plate's depth
    map is unchanged (checked element-wise), so evaluations with several calibrations cost one model
    application per plate (thin models are evaluated on every call, differentiably, without caching).
    ``extra(stack, k, t)`` is added to each transmission (e.g. a random residual).
    ``base``: a ``DeviceDraw`` whose other fields (noise, shifts, ...) are kept (its ``plate_fn`` is replaced,
    its ``gap_scale`` multiplied). Multi-stack systems get one draw per stack (``stack_draws``). ``cache``: a
    dict to share transmissions between several draws of the same model and polarisation. ``ste``: return
    ``exp(i phi) + (t - exp(i phi)).detach()`` when the phases require grad (rigorous value, thin-element
    gradient; rigorous-in-the-loop compilation). The cache compares depth-map values, so with quantised
    phases (beta = 1) a plate is recomputed only when one of its levels changes.
    """
    from owc.system import DeviceDraw

    stacks = list(system.plate_stacks()) if hasattr(system, "plate_stacks") else [system.stack]
    thick = isinstance(model, MultisliceModel)
    lam = float(stacks[0].cfg.wavelength)
    H = relief_height_wl(model.levels, model.material) if thick else 0.0
    if cache is None:
        cache = {}

    def fn_for(si: int) -> Callable[[int, Tensor], Tensor]:
        def fn(k: int, phi: Tensor) -> Tensor:
            if not thick:                                # thin models: cheap and differentiable, no cache
                t = model.apply(phi, pol=pol)
                return t if extra is None else t + extra(si, k, t)
            hit = cache.get((si, k))
            if (hit is not None and hit[0].shape == phi.shape and hit[0].device == phi.device
                    and bool(torch.equal(hit[0], phi.detach()))):
                t = hit[1]
            else:
                with torch.no_grad():
                    t = model.apply(phi.detach(), pol=pol)
                cache[(si, k)] = (phi.detach().clone(), t)
            if extra is not None:
                t = t + extra(si, k, t)
            return _ste(phi, t) if ste else t
        fn.model = model  # type: ignore[attr-defined]
        return fn

    def one(si: int, stk: Any, b: Optional[Any]) -> Any:
        gs = None if b is None else b.gap_scale
        if thick:
            g = np.asarray(stk.gaps, dtype=np.float64)
            new = g.copy()
            Hm, zm = H * lam, float(z_cal_wl) * lam
            new[0] -= Hm - zm
            new[1:-1] -= Hm
            new[-1] -= zm
            if np.any((g > 0) & (new <= 0)):
                raise ValueError(f"relief thickness {H:.2f} lambda exceeds a gap ({g[g > 0].min() / lam:.1f} "
                                 f"lambda)")
            scale = np.where(g != 0, new / np.where(g != 0, g, 1.0), 1.0)
            if gs is not None:
                scale = scale * np.asarray(torch.as_tensor(gs).detach().cpu(), dtype=np.float64).reshape(-1)
            gs = torch.tensor(scale, dtype=torch.float64)
        fields = {} if b is None else {f.name: getattr(b, f.name) for f in dataclasses.fields(b)}
        fields.update(plate_fn=fn_for(si), gap_scale=gs, stack_draws=None)
        return DeviceDraw(**fields)

    if len(stacks) == 1:
        return one(0, stacks[0], base)
    subs = [one(si, stk, base.for_stack(si) if base is not None else None) for si, stk in enumerate(stacks)]
    top = {} if base is None else {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    top.update(stack_draws=subs, plate_fn=None, gap_scale=None)
    return DeviceDraw(**top)
