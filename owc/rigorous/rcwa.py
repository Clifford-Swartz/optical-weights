"""Rigorous coupled-wave analysis (RCWA) of etched multilevel phase-plate relief (plan section 8.3).

Thin wrapper around ``torcwa`` (v0.1.4.2; Kim & Lee, Comput. Phys. Commun. 282, 108552 (2023)) that keeps
torcwa's scattering-matrix algebra (layer S-matrices, Redheffer star products, input/output half-spaces)
and replaces the parts that matter for pixelated relief:

* **Exact pixel Fourier coefficients.** A layer is a map of ``Ny x Nx`` homogeneous pixels (pitch ``p``,
  period ``Ny p x Nx p``). The Fourier coefficient of order ``q`` of the indicator of pixel ``j`` (period
  ``N``) is ``(1/N) sinc(q/N) exp(-i 2 pi q (j + 1/2) / N)`` (``sinc(u) = sin(pi u)/(pi u)``), so the
  convolution (Toeplitz) matrices are exact: no sampling grid, no aliasing (torcwa's ``_material_conv``
  FFTs a sampled map).
* **Li's factorisation rules** for crossed gratings with rectangular cells (L. Li, JOSA A 14, 2758 (1997);
  JOSA A 13, 1870 (1996)). In torcwa's formulation ``d/dz [E] ~ P [H]``, ``d/dz [H] ~ Q [E]`` with

      P = [[Kx e^-1 Ky, I - Kx e^-1 Kx], [Ky e^-1 Ky - I, -Ky e^-1 Kx]]
      Q = [[-Kx Ky, Kx Kx - e_yy], [e_xx - Ky Ky, Ky Kx]]

  (all wave vectors normalised by ``k0``; non-magnetic). ``e^-1 = [[eps]]^-1`` (inverse rule for
  ``E_z = D_z / eps``, continuous across every vertical wall); ``e_xx = <|1/eps|_x^-1>_y`` (inverse rule along
  x, where ``E_x`` is normal to the walls, then Laurent's rule along y for the matrix-valued row function)
  and ``e_yy = <|1/eps|_y^-1>_x``. torcwa uses ``e_xx = e_yy = [[eps]]`` (Laurent), which converges slowly
  for TM-like edges; ``factorization="laurent"`` reproduces it for cross-checks. For a 1-D grating
  (``Ny = 1``) the rules reduce to the classic TE (Laurent) / TM (inverse rule) prescriptions.
* **Incremental cascade.** Each layer's S-matrix is folded into a running product as soon as it is built
  and its eigenmodes are dropped (torcwa keeps ~15 dense matrices per layer for field reconstruction:
  several GB for a 15-slice staircase at 1250 x 1250). Identical consecutive slices are merged, uniform
  slices use torcwa's homogeneous-layer path (no eigen-decomposition).
* ``omega = 2 pi freq`` with the exact pi (torcwa's module constant ``pi = 3.141592652589793`` is off by
  1e-9; harmless, but there is no reason to keep it).

Units and conventions
---------------------
Lengths in wavelengths (``lambda = 1``, ``freq = 1``). Time ``exp(-i w t)``; forward waves ``exp(+i k z)``
(same as owc.propagate). Normal incidence. torcwa orders its harmonics ``index = (2My+1)(mx+Mx) + (my+My)``
(x slow); results here are returned as ``[..., qy, qx]`` arrays (row = y order) to match the owc
``[row(y), col(x)]`` convention. Pixel ``(i, j)`` of a level map is row ``i`` (y), column ``j`` (x).

Relief model (the plate's etched staircase)
-------------------------------------------
Level ``l`` (0..L-1) has material height ``h_l = l s`` with ``s = lambda / ((n - 1) L)``, so the thin-element
(TEA) phase is ``2 pi (n - 1) h_l / lambda = l Delta``, ``Delta = 2 pi / L``. The relief region has thickness
``H = (L - 1) s`` and is cut into L - 1 slices of thickness s; slice ``m`` (1-based, counted from the
substrate) contains material where ``l >= m`` and air elsewhere. Material and substrate indices are
configurable (``Material``): fused silica (1.4507 at 940 nm, relief etched into the substrate), TiO2
(2.4) or silicon (3.6, amorphous film; crystalline Si absorbs at 940 nm) relief on fused silica.

``incidence="substrate"`` (default): light arrives from inside the substrate and leaves the relief into
air (relief on the downstream face of the plate). ``"air"``: light enters the relief from air and is
transmitted into the substrate.

Normalisation
-------------
``ReliefResult.t[pol]`` holds the transmitted co-polarised transverse field amplitudes per order (``E_x``
for x-polarised incidence, ``E_y`` for y-polarised) at the output face, divided by ``t_ref``, the
transmission of the bare level-0 structure (substrate | air of thickness H | air) for the same incidence.
A uniform slab of level l therefore gives exactly ``exp(i 2 pi (n - 1) h_l / lambda)`` when the relief is
etched into the substrate (one interface at any height), and the thin-film (Fabry-Perot) value otherwise.
Each Cartesian component of E obeys the Helmholtz equation in free space, so these amplitudes are exactly
what the scalar angular-spectrum model (owc.propagate) propagates; the scalar model's only approximation
is the thin-element transmission ``exp(i phi)`` at the plate. Power quantities (``T``, ``R``) are computed
from the full vector amplitudes of the propagating orders, ``T = sum Re(kz_out) |E|^2 / n_in`` with
``E_z = -(kx E_x + ky E_y) / kz`` (power flux of each plane wave), and satisfy ``R + T = 1`` for lossless
media (tested to 1e-6).

Layer solvers and runtime (complex128)
-------------------------------------
* ``method="eig"``: torcwa's eigenmode S-matrix. One 2-D layer at ``Mx = My = M`` costs a dense
  eigen-decomposition of size ``2 (2M+1)^2``: 0.6-0.7 s at M = 10 (882), 1.4-1.8 s at M = 12 (1250), ~6 s at
  M = 16 (2178) on the 16-thread workstation CPU (unloaded; 10-20x slower when other jobs saturate the CPU).
  The ROCm GPU's ``torch.linalg.eig`` (MAGMA, hybrid) is no faster at these sizes.
* ``method="expm"`` (``PixelRCWA._expm_smatrix``): eigen-decomposition-free transfer matrix from Taylor
  series + doubling of matrix functions of ``PQ``, converted to the same S-matrix (matches ``"eig"`` to
  1e-12; matrix products and inversions only). On the RX 7900 XTX: ~0.3-0.5 s per slice at M = 10-12,
  i.e. 4-10 s per 4 x 4 or 8 x 8 cell with 15 slices, and insensitive to CPU load.
* ``method="auto"`` (default): ``"expm"`` on the GPU for eigenproblems of size >= 400, else ``"eig"`` on the
  CPU. Accuracy is set by the Fourier orders: in-band amplitudes need M ~ (1 ... 2.5) x period / lambda
  for ~1 % (see ``owc.rigorous.pitch_check.default_cell``).
* Rayleigh anomalies: a retained order that is exactly grazing (kz = 0) in a homogeneous medium of the
  problem makes the mode basis singular; the solver then works at lambda (1 + 1e-8) (``RAYLEIGH_NUDGE``).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

try:  # torcwa is an optional dependency of owc (pyproject extra "rigorous")
    import torcwa as _torcwa
except Exception as _e:  # pragma: no cover - exercised only without torcwa
    _torcwa = None
    _TORCWA_ERROR: Optional[BaseException] = _e
else:
    _TORCWA_ERROR = None

from .ozaki_gfx1100 import (
    OzakiSliceA,
    OzakiSliceB,
    ozaki_available,
    ozaki_matmul,
    ozaki_slice_a,
    ozaki_slice_b,
    ozaki_zgemm,
    ozaki_zinv,
)

__all__ = [
    "Material",
    "MATERIALS",
    "get_material",
    "slice_thickness",
    "relief_heights",
    "thin_film",
    "airy_slab",
    "uniform_level_transmission",
    "pixel_fourier_matrix",
    "pixel_fourier_coefficients",
    "PixelRCWA",
    "ReliefResult",
    "solve_relief",
    "solve_grating_1d",
    "torcwa_available",
]

TWO_PI = 2.0 * math.pi
OrdersLike = Union[int, Sequence[int]]


def torcwa_available() -> bool:
    return _torcwa is not None


def _require_torcwa() -> None:
    if _torcwa is None:
        raise ImportError(f"torcwa is required for owc.rigorous ({_TORCWA_ERROR!r}); "
                          f"install it into the venv: pip install torcwa")


# ------------------------------------------------------------------------------------------------
# materials and relief geometry
# ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Material:
    """Relief material on a substrate; refractive indices at the design wavelength (complex allowed).

    ``n`` is the index of the etched/deposited relief, ``n_substrate`` the substrate it sits on (equal to
    ``n`` for relief etched into the substrate itself). The TEA full-wave height is ``lambda / (Re(n) - 1)``.
    """

    name: str
    n: complex
    n_substrate: complex

    @property
    def eps(self) -> complex:
        return complex(self.n) ** 2

    @property
    def eps_substrate(self) -> complex:
        return complex(self.n_substrate) ** 2

    @property
    def single_material(self) -> bool:
        return complex(self.n) == complex(self.n_substrate)

    def describe(self) -> dict:
        n, ns = complex(self.n), complex(self.n_substrate)
        return {"name": self.name, "n": [n.real, n.imag], "n_substrate": [ns.real, ns.imag]}


#: Indices at 940 nm. Fused silica: Malitson's Sellmeier gives 1.4507. TiO2: amorphous/ALD films
#: 2.3-2.45 at 940 nm (rutile ~2.5); 2.4 as specified. Silicon: n = 3.6 (c-Si 3.59-3.61 at 940 nm); c-Si
#: absorbs at 940 nm (alpha ~ 1e2 /cm, mm substrates are opaque), so the model is a thin (amorphous) Si
#: relief on fused silica, with the absorption (k ~ 1e-3 .. 1e-2) neglected by default.
MATERIALS: Dict[str, Material] = {
    "fused_silica": Material("fused_silica", 1.4507, 1.4507),
    "tio2": Material("tio2", 2.4, 1.4507),
    "silicon": Material("silicon", 3.6, 1.4507),
}


def get_material(spec: Union[str, Material, float, complex]) -> Material:
    """``Material`` from a registry name (``MATERIALS``), a ``Material``, or an index (relief etched into a
    substrate of the same index)."""
    if isinstance(spec, Material):
        return spec
    if isinstance(spec, str):
        key = spec.lower().replace("-", "_").replace(" ", "_")
        aliases = {"silica": "fused_silica", "sio2": "fused_silica", "glass": "fused_silica",
                   "si": "silicon", "a_si": "silicon", "titania": "tio2"}
        key = aliases.get(key, key)
        if key not in MATERIALS:
            raise ValueError(f"unknown material {spec!r}; known: {sorted(MATERIALS)} (or pass an index)")
        return MATERIALS[key]
    n = complex(spec)
    return Material(f"n={n.real:g}" + (f"{n.imag:+g}i" if n.imag else ""), n, n)


def slice_thickness(levels: int, material: Union[str, Material, float, complex]) -> float:
    """Height step ``s = lambda / ((Re(n) - 1) L)`` in wavelengths (TEA phase step ``2 pi / L``)."""
    mat = get_material(material)
    L = int(levels)
    if L < 2:
        raise ValueError(f"need levels >= 2, got {L}")
    dn = complex(mat.n).real - 1.0
    if dn <= 0:
        raise ValueError(f"relief index must exceed 1, got {mat.n}")
    return 1.0 / (dn * L)


def relief_heights(levels: int, material: Union[str, Material, float, complex]) -> np.ndarray:
    """(L,) material heights ``h_l = l s`` in wavelengths."""
    return np.arange(int(levels), dtype=np.float64) * slice_thickness(levels, material)


# ------------------------------------------------------------------------------------------------
# analytic planar stacks (normal incidence)
# ------------------------------------------------------------------------------------------------

def thin_film(indices: Sequence[complex], thicknesses: Sequence[float], n_in: complex,
              n_out: complex, freq: float = 1.0) -> Tuple[complex, complex]:
    """Amplitude transmission and reflection ``(t, r)`` of a planar stack at normal incidence.

    Characteristic-matrix method for ``exp(-i w t)``: each layer (index ``n_j``, thickness ``d_j`` in
    wavelengths, phase ``delta_j = 2 pi n_j d_j freq``) relates the tangential fields at its two faces by
    ``[E; H]_top = [[cos d, -i sin d / n], [-i n sin d, cos d]] [E; H]_bottom`` (H in units of 1/eta0).
    With ``M = M_1 ... M_k`` (input side first), ``B = M11 + M12 n_out``, ``C = M21 + M22 n_out``:
    ``t = 2 n_in / (n_in B + C)``, ``r = (n_in B - C) / (n_in B + C)``. E-field amplitudes are referenced at
    the first and last interfaces. Power: ``T = Re(n_out) |t|^2 / Re(n_in)``, ``R = |r|^2``. ``freq`` is the
    vacuum frequency in units of 1/lambda (1 = design wavelength).
    """
    M = np.eye(2, dtype=np.complex128)
    for n, d in zip(indices, thicknesses):
        n = complex(n)
        dl = TWO_PI * n * float(d) * float(freq)
        c, s = np.cos(dl), np.sin(dl)
        M = M @ np.array([[c, -1j * s / n], [-1j * n * s, c]], dtype=np.complex128)
    n_in, n_out = complex(n_in), complex(n_out)
    B = M[0, 0] + M[0, 1] * n_out
    C = M[1, 0] + M[1, 1] * n_out
    den = n_in * B + C
    return complex(2.0 * n_in / den), complex((n_in * B - C) / den)


def airy_slab(n_slab: complex, d: float, n_in: complex, n_out: complex) -> Tuple[complex, complex]:
    """Airy (Fabry-Perot) formula for one slab: ``t = t12 t23 e^{i delta} / (1 + r12 r23 e^{2 i delta})``,
    ``r = (r12 + r23 e^{2 i delta}) / (1 + r12 r23 e^{2 i delta})``, ``delta = 2 pi n_slab d``,
    ``t_ij = 2 n_i / (n_i + n_j)``, ``r_ij = (n_i - n_j) / (n_i + n_j)``. Independent check of ``thin_film``."""
    n1, n2, n3 = complex(n_in), complex(n_slab), complex(n_out)
    t12, t23 = 2 * n1 / (n1 + n2), 2 * n2 / (n2 + n3)
    r12, r23 = (n1 - n2) / (n1 + n2), (n2 - n3) / (n2 + n3)
    e1 = np.exp(1j * TWO_PI * n2 * float(d))
    den = 1 + r12 * r23 * e1 * e1
    return complex(t12 * t23 * e1 / den), complex((r12 + r23 * e1 * e1) / den)


def _uniform_stack(level: int, levels: int, mat: Material, incidence: str) -> Tuple[list, list, complex, complex]:
    s = slice_thickness(levels, mat)
    H = (levels - 1) * s
    h = level * s
    if incidence == "substrate":
        return [mat.n, 1.0], [h, H - h], mat.n_substrate, 1.0
    if incidence == "air":
        return [1.0, mat.n], [H - h, h], 1.0, mat.n_substrate
    raise ValueError(f"incidence must be 'substrate' or 'air', got {incidence!r}")


def reference_transmission(levels: int, material: Union[str, Material, float, complex],
                           incidence: str = "substrate", freq: float = 1.0) -> complex:
    """Amplitude transmission of the bare level-0 structure (substrate | air of thickness H | air)."""
    mat = get_material(material)
    idx, d, n_in, n_out = _uniform_stack(0, int(levels), mat, incidence)
    return thin_film(idx, d, n_in, n_out, freq)[0]


def uniform_level_transmission(levels: int, material: Union[str, Material, float, complex] = "fused_silica",
                               incidence: str = "substrate") -> np.ndarray:
    """Per-level complex transmission ``tau_l`` (L,) of uniform relief slabs, normalised by level 0.

    ``tau_l = t(h_l) / t(0)`` from ``thin_film``; for relief etched into the substrate there is a single
    interface at any height, so ``tau_l = exp(i 2 pi (n - 1) h_l) = exp(i l Delta)`` exactly (TEA). A relief
    film of a different index (TiO2, Si on glass) adds the film's Fabry-Perot amplitude and phase ripple.
    """
    mat = get_material(material)
    L = int(levels)
    ref = reference_transmission(L, mat, incidence)
    out = np.empty(L, dtype=np.complex128)
    for l in range(L):
        idx, d, n_in, n_out = _uniform_stack(l, L, mat, incidence)
        out[l] = thin_film(idx, d, n_in, n_out)[0] / ref
    return out


# ------------------------------------------------------------------------------------------------
# exact Fourier coefficients of pixel maps
# ------------------------------------------------------------------------------------------------

def pixel_fourier_matrix(N: int, Q: int, dtype: torch.dtype = torch.complex128,
                         device: Union[str, torch.device, None] = None) -> Tensor:
    """(2Q+1, N) matrix ``F[q + Q, j] = (1/N) sinc(q/N) exp(-i 2 pi q (j + 1/2) / N)``.

    Row q gives the Fourier coefficient ``(1/Lambda) int_0^Lambda f(x) exp(-i 2 pi q x / Lambda) dx`` of the
    indicator of pixel j (pixel j covers ``[j p, (j+1) p)``, ``Lambda = N p``), so ``F @ v`` is the exact
    coefficient vector of a piecewise-constant profile with pixel values v.
    """
    q = torch.arange(-int(Q), int(Q) + 1, dtype=torch.float64, device=device)
    j = torch.arange(int(N), dtype=torch.float64, device=device)
    env = torch.sinc(q / N) / N
    ang = -TWO_PI * q[:, None] * (j[None, :] + 0.5) / N
    F = torch.polar(env[:, None].expand_as(ang).contiguous(), ang)
    return F.to(dtype) if F.dtype != dtype else F


def pixel_fourier_coefficients(values: Tensor, Qy: int, Qx: int) -> Tensor:
    """Exact Fourier coefficients ``c[..., qy + Qy, qx + Qx]`` of piecewise-constant maps ``values[..., Ny, Nx]``."""
    v = values if values.is_complex() else values.to(torch.complex128)
    Ny, Nx = v.shape[-2:]
    Fy = pixel_fourier_matrix(Ny, Qy, v.dtype, v.device)
    Fx = pixel_fourier_matrix(Nx, Qx, v.dtype, v.device)
    return Fy @ v @ Fx.transpose(0, 1)


def _toeplitz_from_coeffs(c: Tensor, M: int) -> Tensor:
    """``T[..., a, b] = c[..., (a - b) + 2M]`` for a, b in 0..2M (c holds orders -2M..2M)."""
    idx = torch.arange(2 * M + 1, device=c.device)
    d = idx[:, None] - idx[None, :] + 2 * M
    return c[..., d]


# ------------------------------------------------------------------------------------------------
# torcwa subclass
# ------------------------------------------------------------------------------------------------

_RCWA_BASE: type = _torcwa.rcwa if _torcwa is not None else object

_FACT_TABLE: Tuple[float, ...] = tuple(float(math.factorial(k)) for k in range(22))
_PS8_C: Tuple[float, ...] = tuple(((-1.0 if (k & 1) else 1.0) / _FACT_TABLE[2 * k]) for k in range(9))
_PS8_S: Tuple[float, ...] = tuple(((-1.0 if (k & 1) else 1.0) / _FACT_TABLE[2 * k + 1]) for k in range(9))
_PS8_H: Tuple[float, ...] = tuple(((-1.0 if (k & 1) else 1.0) / _FACT_TABLE[2 * k + 2]) for k in range(9))


def _bdiag2_inv(a11: Tensor, a12: Tensor, a21: Tensor, a22: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Analytic inverse of a 2x2 block matrix of diagonal blocks via Cramer's rule."""
    det = a11 * a22 - a12 * a21
    return a22 / det, -a12 / det, -a21 / det, a11 / det


def _bdiag2_mul(
    a: Tuple[Tensor, Tensor, Tensor, Tensor],
    b: Tuple[Tensor, Tensor, Tensor, Tensor],
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Product of two 2x2 block matrices of diagonal blocks."""
    a11, a12, a21, a22 = a
    b11, b12, b21, b22 = b
    return (
        a11 * b11 + a12 * b21,
        a11 * b12 + a12 * b22,
        a21 * b11 + a22 * b21,
        a21 * b12 + a22 * b22,
    )


def _bdiag2_to_dense(b: Tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
    """Materialise a 2x2 block matrix of N_h x N_h diagonal blocks."""
    b11, b12, b21, b22 = b
    return torch.cat([
        torch.cat([torch.diag(b11), torch.diag(b12)], dim=1),
        torch.cat([torch.diag(b21), torch.diag(b22)], dim=1),
    ], dim=0)


def _blkdiag_dense(a: Tensor, b: Tensor) -> Tensor:
    """Materialise [[a, 0], [0, b]] for square blocks a, b."""
    z1 = torch.zeros((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    z2 = torch.zeros((b.shape[0], a.shape[1]), dtype=a.dtype, device=a.device)
    return torch.cat([torch.cat([a, z1], dim=1), torch.cat([z2, b], dim=1)], dim=0)


class PixelRCWA(_RCWA_BASE):  # type: ignore[valid-type, misc]
    """``torcwa.rcwa`` at normal incidence with pixel-map layers (exact coefficients, Li's rules) and an
    incremental S-matrix cascade. Lengths in wavelengths.

    Usage: ``sim = PixelRCWA(Lx, Ly, Mx, My, eps_in, eps_out)``, then ``add_pixel_layer`` /
    ``add_uniform_layer`` from the input side to the output side, then ``solve()``; afterwards ``sim.S``
    is torcwa's global S-matrix ``[S11 (forward transmission), S21 (forward reflection), S12, S22]``.
    """

    def __init__(self, period_x: float, period_y: float, Mx: int, My: int, eps_in: complex,
                 eps_out: complex, factorization: str = "li", device: Union[str, torch.device] = "cpu",
                 dtype: torch.dtype = torch.complex128, freq: float = 1.0):
        _require_torcwa()
        if factorization not in ("li", "laurent"):
            raise ValueError(f"factorization must be 'li' or 'laurent', got {factorization!r}")
        super().__init__(freq=float(freq), order=[int(Mx), int(My)], L=[float(period_x), float(period_y)],
                         dtype=dtype, device=torch.device(device), stable_eig_grad=False)
        self.omega = TWO_PI * float(freq)               # exact pi (see module docstring)
        self.factorization = factorization
        self.add_input_layer(eps=complex(eps_in))
        self.add_output_layer(eps=complex(eps_out))
        self.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
        self._S_acc: Optional[List[Tensor]] = None
        self._S_acc_1d: Optional[Tuple[List[Tensor], List[Tensor]]] = None
        self.n_eig = 0
        self.t_eig = 0.0
        self.t_layers = 0.0
        self._kx = self.Kx_norm_dn.real.to(torch.float64)
        self._ky = self.Ky_norm_dn.real.to(torch.float64)
        self._is_1d = bool(int(self.order[1]) == 0 and torch.all(self._ky == 0).item())
        self._use_ozaki = bool(self._dtype == torch.complex128 and ozaki_available(self._device))

    # ---- fast linear algebra dispatch -------------------------------------------------------
    def _mm(self, A: Union[Tensor, OzakiSliceA], B: Union[Tensor, OzakiSliceB]) -> Tensor:
        if self._use_ozaki:
            return ozaki_matmul(A, B)
        assert isinstance(A, Tensor) and isinstance(B, Tensor)
        return torch.matmul(A, B)

    def _inv(self, A: Tensor) -> Tensor:
        if self._use_ozaki:
            return ozaki_zinv(A)
        return torch.linalg.inv(A)

    def _sl_a(self, A: Tensor) -> Union[Tensor, OzakiSliceA]:
        if self._use_ozaki and min(A.shape) >= 128:
            return ozaki_slice_a(A)
        return A

    def _sl_b(self, B: Tensor) -> Union[Tensor, OzakiSliceB]:
        if self._use_ozaki and min(B.shape) >= 128:
            return ozaki_slice_b(B)
        return B

    # ---- O(N_h) analytic k-vectors and homogeneous interfaces (no 2N_h dense inversions) ----
    def _mode_v_bdiag(self, eps_mu: Union[Tensor, complex, float]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        kx = self.Kx_norm_dn
        ky = self.Ky_norm_dn
        kz = torch.sqrt(eps_mu - kx ** 2 - ky ** 2)
        kz = torch.where(torch.imag(kz) < 0, torch.conj(kz), kz)
        kxy = kx * ky / kz
        return (-kxy, -kz - (ky ** 2) / kz, kz + (kx ** 2) / kz, kxy)

    def _kvectors(self) -> None:
        if self.angle_layer == "input":
            n_ang = torch.real(torch.sqrt(self.eps_in * self.mu_in))
        else:
            n_ang = torch.real(torch.sqrt(self.eps_out * self.mu_out))
        self.kx0_norm = n_ang * torch.sin(self.inc_ang) * torch.cos(self.azi_ang)
        self.ky0_norm = n_ang * torch.sin(self.inc_ang) * torch.sin(self.azi_ang)
        self.kx_norm = self.kx0_norm + self.order_x * self.Gx_norm
        self.ky_norm = self.ky0_norm + self.order_y * self.Gy_norm

        kx_grid, ky_grid = torch.meshgrid(self.kx_norm, self.ky_norm, indexing="ij")
        self.Kx_norm_dn = torch.reshape(kx_grid, (-1,))
        self.Ky_norm_dn = torch.reshape(ky_grid, (-1,))
        self.Kx_norm = torch.diag(self.Kx_norm_dn)
        self.Ky_norm = torch.diag(self.Ky_norm_dn)

        vf = self._mode_v_bdiag(1.0)
        self._vf_cache = tuple(t.clone() for t in vf)  # type: ignore[assignment]
        self.Vf = _bdiag2_to_dense(vf)

        if hasattr(self, "Sin"):
            vi = self._mode_v_bdiag(self.eps_in * self.mu_in)
            self.Vi = _bdiag2_to_dense(vi)
            vsum_i = _bdiag2_inv(vf[0] + vi[0], vf[1] + vi[1], vf[2] + vi[2], vf[3] + vi[3])
            vdiff = (vf[0] - vi[0], vf[1] - vi[1], vf[2] - vi[2], vf[3] - vi[3])
            t_in = _bdiag2_mul(vsum_i, vi)
            r_in = _bdiag2_mul(vsum_i, vdiff)
            tb_in = _bdiag2_mul(vsum_i, vf)
            self._Sin_bdiag = [
                tuple(2.0 * x for x in t_in),
                tuple(-x for x in r_in),
                r_in,
                tuple(2.0 * x for x in tb_in),
            ]
            self.Sin = [_bdiag2_to_dense(b) for b in self._Sin_bdiag]  # type: ignore[misc]

        if hasattr(self, "Sout"):
            vo = self._mode_v_bdiag(self.eps_out * self.mu_out)
            self.Vo = _bdiag2_to_dense(vo)
            vsum_i = _bdiag2_inv(vf[0] + vo[0], vf[1] + vo[1], vf[2] + vo[2], vf[3] + vo[3])
            vdiff = (vf[0] - vo[0], vf[1] - vo[1], vf[2] - vo[2], vf[3] - vo[3])
            tf_out = _bdiag2_mul(vsum_i, vf)
            r_out = _bdiag2_mul(vsum_i, vdiff)
            tb_out = _bdiag2_mul(vsum_i, vo)
            self._Sout_bdiag = [
                tuple(2.0 * x for x in tf_out),
                r_out,
                tuple(-x for x in r_out),
                tuple(2.0 * x for x in tb_out),
            ]
            self.Sout = [_bdiag2_to_dense(b) for b in self._Sout_bdiag]  # type: ignore[misc]

    # ---- convolution matrices ---------------------------------------------------------------
    def _conv_matrices(self, eps_map: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """(e_conv, e_xx, e_yy), each (N_h, N_h) in torcwa's harmonic order (x slow, y fast)."""
        Mx, My = int(self.order[0]), int(self.order[1])
        Ny, Nx = eps_map.shape
        dt, dev = self._dtype, self._device
        e = eps_map.to(device=dev, dtype=dt)
        Fy = pixel_fourier_matrix(Ny, 2 * My, dt, dev)               # (4My+1, Ny)
        Fx = pixel_fourier_matrix(Nx, 2 * Mx, dt, dev)               # (4Mx+1, Nx)
        iy = torch.arange(2 * My + 1, device=dev)
        ix = torch.arange(2 * Mx + 1, device=dev)
        dy = iy[:, None] - iy[None, :] + 2 * My                      # (2My+1, 2My+1)
        dx = ix[:, None] - ix[None, :] + 2 * Mx
        Nh = (2 * Mx + 1) * (2 * My + 1)
        C2 = Fy @ e @ Fx.transpose(0, 1)                             # (4My+1, 4Mx+1) Laurent coefficients
        e_conv = C2[dy[None, :, None, :], dx[:, None, :, None]].reshape(Nh, Nh)
        if self.factorization == "laurent":
            return e_conv, e_conv, e_conv
        # e_xx: inverse rule along x per pixel row, then Laurent along y
        cx = (1.0 / e) @ Fx.transpose(0, 1)                          # (Ny, 4Mx+1) coeffs of 1/eps rows
        Bx = torch.linalg.inv(_toeplitz_from_coeffs(cx, Mx))         # (Ny, 2Mx+1, 2Mx+1)
        Ry = Fy[dy]                                                  # (2My+1, 2My+1, Ny) row indicators
        e_xx = torch.einsum("iab,cdi->acbd", Bx, Ry).reshape(Nh, Nh)
        # e_yy: inverse rule along y per pixel column, then Laurent along x
        cy = (1.0 / e).transpose(0, 1) @ Fy.transpose(0, 1)          # (Nx, 4My+1) coeffs of 1/eps columns
        By = torch.linalg.inv(_toeplitz_from_coeffs(cy, My))         # (Nx, 2My+1, 2My+1)
        Sx = Fx[dx]                                                  # (2Mx+1, 2Mx+1, Nx) column indicators
        e_yy = torch.einsum("abj,jcd->acbd", Sx, By).reshape(Nh, Nh)
        return e_conv, e_xx, e_yy

    # ---- layers -------------------------------------------------------------------------------
    def _pq(self, eps_map: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """``P``, ``Q`` (2 N_h square) of a pixel layer and its Laurent matrix ``[[eps]]``."""
        e_conv, e_xx, e_yy = self._conv_matrices(eps_map)
        Nh = self.order_N
        dt, dev = self._dtype, self._device
        kx = self._kx.to(device=dev, dtype=dt)
        ky = self._ky.to(device=dev, dtype=dt)
        I = torch.eye(Nh, dtype=dt, device=dev)
        ei = self._inv(e_conv)
        # P = [[Kx ei Ky, I - Kx ei Kx], [Ky ei Ky - I, -Ky ei Kx]]   (Kx, Ky diagonal)
        P = torch.cat([
            torch.cat([kx[:, None] * ei * ky[None, :], I - kx[:, None] * ei * kx[None, :]], dim=1),
            torch.cat([ky[:, None] * ei * ky[None, :] - I, -ky[:, None] * ei * kx[None, :]], dim=1),
        ], dim=0)
        # Q = [[-Kx Ky, Kx Kx - e_yy], [e_xx - Ky Ky, Ky Kx]]
        Q = torch.cat([
            torch.cat([torch.diag(-kx * ky), torch.diag(kx * kx) - e_yy], dim=1),
            torch.cat([e_xx - torch.diag(ky * ky), torch.diag(ky * kx)], dim=1),
        ], dim=0)
        return P, Q, e_conv

    def _lift_1d_acc(self) -> None:
        """Convert 1-D decoupled (S_tm, S_te) running accumulator to full 2N_h x 2N_h S-matrix."""
        if self._S_acc_1d is not None:
            s1, s2 = self._S_acc_1d
            self._S_acc = [_blkdiag_dense(s1[i], s2[i]) for i in range(4)]
            self._S_acc_1d = None

    def add_pixel_layer(self, thickness: float, eps_map: Tensor, method: str = "eig") -> None:
        """Add a layer of thickness ``thickness`` (wavelengths) whose permittivity is the pixel map
        ``eps_map`` (Ny, Nx) (row = y). Layers are added from the input side towards the output side.

        ``method="eig"``: torcwa's eigenmode S-matrix (dense ``torch.linalg.eig`` of ``PQ``; CPU LAPACK or
        MAGMA). ``method="expm"``: eigen-decomposition-free transfer matrix (``_expm_smatrix``; matrix
        products and inversions only, fast on the GPU). Both give the same S-matrix (tested).
        """
        t0 = time.perf_counter()
        if method == "expm" and self._is_1d:
            e_conv, e_xx, e_yy = self._conv_matrices(eps_map)
            s_tm, s_te = self._expm_smatrix_1d(e_conv, e_xx, e_yy, float(thickness))
            self._accumulate_1d(s_tm, s_te)
            self.t_layers += time.perf_counter() - t0
            return
        P, Q, e_conv = self._pq(eps_map)
        if method == "expm":
            self._lift_1d_acc()
            self._accumulate(self._expm_smatrix(P, Q, float(thickness), q_diag_structure=True))
            self.t_layers += time.perf_counter() - t0
            return
        if method != "eig":
            raise ValueError(f"method must be 'eig' or 'expm', got {method!r}")
        self._lift_1d_acc()
        te = time.perf_counter()
        ev, W = torch.linalg.eig(P @ Q)
        self.t_eig += time.perf_counter() - te
        self.n_eig += 1
        kz = torch.sqrt(ev)
        # forward modes: decaying (Im kz > 0) or, for propagating ones, Re kz > 0 (principal root);
        # the relative tolerance keeps rounding noise from flipping real propagation constants
        flip = kz.imag < -1e-12 * kz.abs().clamp_min(1.0)
        kz = torch.where(flip, -kz, kz)
        self.eps_conv.append(e_conv)
        self.mu_conv.append(torch.eye(self.order_N, dtype=self._dtype, device=self._device))
        self.layer_N += 1
        self.thickness.append(float(thickness))
        self.P.append(P)
        self.Q.append(Q)
        self.kz_norm.append(kz)
        self.E_eigvec.append(W)
        self._solve_layer_smatrix()
        self._cascade_last()
        self.t_layers += time.perf_counter() - t0

    # ---- eigen-decomposition-free layer S-matrix --------------------------------------------
    #: bound on ||theta^2 P Q||_1 per sub-layer: evanescent growth <= exp(3) across a sub-layer, so the
    #: transfer -> scattering conversion (inverse of X22) loses at most ~3 digits
    EXPM_YMAX = 9.0
    #: scaled-argument bound for the Taylor series; 9 terms then truncate below 1e-18
    EXPM_RHO = 0.5
    EXPM_TERMS = 9

    def _vf_blocks(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Diagonals (d11, d12, d21, d22) of torcwa's free-space (gap) mode matrix Vf = [[D11, D12], [D21, D22]]."""
        if not hasattr(self, "_vf_cache"):
            N = self.order_N
            Vf = self.Vf
            self._vf_cache = (torch.diagonal(Vf[:N, :N]).clone(), torch.diagonal(Vf[:N, N:]).clone(),
                              torch.diagonal(Vf[N:, :N]).clone(), torch.diagonal(Vf[N:, N:]).clone())
        return self._vf_cache

    def _taylor_double_csh(self, Ys: Tensor, m: int, *, need_h: bool = True) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Evaluate ``C = cos(sqrt Y)``, ``S = sin(sqrt Y) / sqrt Y``, and optionally ``H = (I - C) / Y``
        at ``Y = 4^m Ys`` (``||Ys||_1 <= 0.5``) via degree-8 Paterson-Stockmeyer (5 GEMMs, truncation 3e-19)
        plus m doubling steps using the exact half-angle identity ``H(4 Z) = 0.5 * S(Z)^2`` (omitting H from
        Taylor and the first m - 1 doublings when ``m >= 1``)."""
        n = Ys.shape[0]
        I = torch.eye(n, dtype=self._dtype, device=self._device)
        Ys_b = self._sl_b(Ys)
        Y2 = self._mm(Ys, Ys_b)
        Y3 = self._mm(Y2, Ys_b)
        del Ys_b
        Y4 = self._mm(Y2, Y2)

        c = _PS8_C
        C_lo = c[1] * Ys + c[2] * Y2 + c[3] * Y3
        C_lo.diagonal().add_(c[0])
        C_hi = c[5] * Ys + c[6] * Y2 + c[7] * Y3 + c[8] * Y4
        C_hi.diagonal().add_(c[4])

        s = _PS8_S
        S_lo = s[1] * Ys + s[2] * Y2 + s[3] * Y3
        S_lo.diagonal().add_(s[0])
        S_hi = s[5] * Ys + s[6] * Y2 + s[7] * Y3 + s[8] * Y4
        S_hi.diagonal().add_(s[4])

        Y4_b = self._sl_b(Y4)
        C = C_lo + self._mm(C_hi, Y4_b)
        del C_lo, C_hi
        Sn = S_lo + self._mm(S_hi, Y4_b)
        del S_lo, S_hi

        Hh: Optional[Tensor] = None
        if need_h and m == 0:
            h = _PS8_H
            H_lo = h[1] * Ys + h[2] * Y2 + h[3] * Y3
            H_lo.diagonal().add_(h[0])
            H_hi = h[5] * Ys + h[6] * Y2 + h[7] * Y3 + h[8] * Y4
            H_hi.diagonal().add_(h[4])
            Hh = H_lo + self._mm(H_hi, Y4_b)
            del H_lo, H_hi
        del Y2, Y3, Y4, Y4_b

        for step in range(m):
            if need_h and step == m - 1:
                Hh = 0.5 * self._mm(Sn, Sn)
            C_b = self._sl_b(C)
            Sn = self._mm(Sn, C_b)
            C = 2.0 * self._mm(C, C_b) - I
            del C_b
        return C, Sn, Hh

    def _rs_prod_dense(self, Sm: List[Tensor], Sn: List[Tensor],
                       Cm: Optional[List[List[Tensor]]] = None,
                       Cn: Optional[List[List[Tensor]]] = None) -> Tuple[List[Tensor], List[List[Tensor]]]:
        """Single-inverse Redheffer star product using the push-through identity
        ``(I - B A)^-1 = I + B (I - A B)^-1 A`` (1 inverse instead of 2, reusing pre-sliced operands)."""
        n = Sm[0].shape[0]
        Sm2_a = self._sl_a(Sm[2])
        I_minus_AB = -self._mm(Sm2_a, Sn[1])
        I_minus_AB.diagonal().add_(1.0)
        D1 = self._inv(I_minus_AB)
        del I_minus_AB

        D1_a = self._sl_a(D1)
        F1 = self._mm(D1_a, Sm[0])
        Sm2_Sn3 = self._mm(Sm2_a, Sn[3])
        del Sm2_a
        H1 = self._mm(D1_a, Sm2_Sn3)
        del D1, D1_a, Sm2_Sn3

        F1_b = self._sl_b(F1)
        H1_b = self._sl_b(H1)
        Sn0_a = self._sl_a(Sn[0])
        Sn1_a = self._sl_a(Sn[1])

        S11 = self._mm(Sn0_a, F1_b)
        S12 = Sn[2] + self._mm(Sn0_a, H1_b)
        del Sn0_a
        BF1 = self._mm(Sn1_a, F1_b)
        BH1 = self._mm(Sn1_a, H1_b)
        del Sn1_a, F1_b, H1_b

        D2_Sn3 = Sn[3] + BH1
        del BH1
        Sm3_a = self._sl_a(Sm[3])
        S21 = Sm[1] + self._mm(Sm3_a, BF1)
        S22 = self._mm(Sm3_a, D2_Sn3)
        del Sm3_a

        C: List[List[Tensor]] = [[], []]
        if Cm is not None and Cm[0]:
            for m in range(len(Cm[0])):
                C[0].append(Cm[0][m] + self._mm(Cm[1][m], BF1))
                C[1].append(self._mm(Cm[1][m], D2_Sn3))
        if Cn is not None and Cn[0]:
            for k in range(len(Cn[0])):
                C[0].append(self._mm(Cn[0][k], F1))
                C[1].append(Cn[1][k] + self._mm(Cn[0][k], H1))
        return [S11, S21, S12, S22], C

    def _RS_prod(self, Sm: List[Tensor], Sn: List[Tensor], Cm: List[List[Tensor]],
                 Cn: List[List[Tensor]]) -> Tuple[List[Tensor], List[List[Tensor]]]:
        return self._rs_prod_dense(Sm, Sn, Cm, Cn)

    def _power_smatrix(self, S: List[Tensor], n_sub: int) -> List[Tensor]:
        if n_sub <= 1:
            return S
        out: Optional[List[Tensor]] = None
        base = S
        k = n_sub
        while k > 0:
            if k & 1:
                out = base if out is None else self._rs_prod_dense(out, base)[0]
            k >>= 1
            if k:
                base = self._rs_prod_dense(base, base)[0]
        assert out is not None
        return out

    def _expm_smatrix_1d(self, e_conv: Tensor, e_xx: Tensor, e_yy: Tensor,
                         thickness: float) -> Tuple[List[Tensor], List[Tensor]]:
        """Decoupled N_h x N_h TM (x-pol) and TE (y-pol) layer S-matrices for 1-D gratings (My = 0, ky = 0),
        cutting dense linear algebra FLOPs by 4x compared to the coupled 2 N_h x 2 N_h solve."""
        dev, dt = self._device, self._dtype
        N = self.order_N
        kx = self._kx.to(device=dev, dtype=dt)
        I = torch.eye(N, dtype=dt, device=dev)
        ei = self._inv(e_conv)
        P12 = I - kx[:, None] * ei * kx[None, :]
        Q12 = torch.diag(kx * kx) - e_yy
        Q21 = e_xx

        PQ1 = self._mm(P12, Q21)
        PQ2 = -Q12
        theta_full = self.omega * float(thickness)
        nrm1 = float(torch.linalg.matrix_norm(PQ1, ord=1).item())
        nrm2 = float(torch.linalg.matrix_norm(PQ2, ord=1).item())
        nrm = max(nrm1, nrm2) * theta_full ** 2
        n_sub = max(1, int(math.ceil(math.sqrt(nrm / self.EXPM_YMAX)))) if nrm > 0 else 1
        th = theta_full / n_sub
        nrm_sub = nrm / n_sub ** 2
        m = int(math.ceil(math.log(nrm_sub / self.EXPM_RHO, 4))) if nrm_sub > self.EXPM_RHO else 0
        scale = th * th / (4.0 ** m)

        C1, S1, H1 = self._taylor_double_csh(PQ1 * scale, m, need_h=True)
        assert H1 is not None
        C2, S2, _ = self._taylor_double_csh(PQ2 * scale, m, need_h=False)
        del PQ1, PQ2

        P12_b = self._sl_b(P12)
        Q21_a = self._sl_a(Q21)
        T12_ab = (1j * th) * self._mm(S1, P12_b)
        T21_ba = (1j * th) * self._mm(Q21_a, S1)
        H1_P12 = self._mm(H1, P12_b)
        T22_2 = I - (th * th) * self._mm(Q21_a, H1_P12)
        del S1, H1, P12_b, Q21_a, H1_P12

        T12_ba = (-1j * th) * S2
        T21_ab = (1j * th) * self._mm(Q12, S2)
        T22_1 = C2
        del S2

        _, d12, d21, _ = self._vf_blocks()
        e12 = 1.0 / d21
        e21 = 1.0 / d12

        # TM block (top-left N_h x N_h)
        A12_1 = T12_ab * d21[None, :]
        A22_2 = T22_2 * d21[None, :]
        U11_1, U12_1 = C1 + A12_1, C1 - A12_1
        B21_1 = e12[:, None] * (T21_ba + A22_2)
        B22_1 = e12[:, None] * (T21_ba - A22_2)
        del C1, T12_ab, T21_ba, T22_2, A12_1, A22_2

        X11_1, X12_1 = 0.5 * (U11_1 + B21_1), 0.5 * (U12_1 + B22_1)
        X21_1, X22_1 = 0.5 * (U11_1 - B21_1), 0.5 * (U12_1 - B22_1)
        del U11_1, U12_1, B21_1, B22_1
        X22i_1 = self._inv(X22_1)
        S21_1 = -self._mm(X22i_1, X21_1)
        X12_1a = self._sl_a(X12_1)
        S11_1 = X11_1 + self._mm(X12_1a, S21_1)
        S12_1 = self._mm(X12_1a, X22i_1)
        del X11_1, X12_1, X12_1a, X21_1, X22_1
        S_tm = self._power_smatrix([S11_1, S21_1, S12_1, X22i_1], n_sub)

        # TE block (bottom-right N_h x N_h)
        A12_2 = T12_ba * d12[None, :]
        A22_1 = T22_1 * d12[None, :]
        U11_2, U12_2 = C2 + A12_2, C2 - A12_2
        B21_2 = e21[:, None] * (T21_ab + A22_1)
        B22_2 = e21[:, None] * (T21_ab - A22_1)
        del C2, T12_ba, T21_ab, A12_2, A22_1

        X11_2, X12_2 = 0.5 * (U11_2 + B21_2), 0.5 * (U12_2 + B22_2)
        X21_2, X22_2 = 0.5 * (U11_2 - B21_2), 0.5 * (U12_2 - B22_2)
        del U11_2, U12_2, B21_2, B22_2
        X22i_2 = self._inv(X22_2)
        S21_2 = -self._mm(X22i_2, X21_2)
        X12_2a = self._sl_a(X12_2)
        S11_2 = X11_2 + self._mm(X12_2a, S21_2)
        S12_2 = self._mm(X12_2a, X22i_2)
        del X11_2, X12_2, X12_2a, X21_2, X22_2
        S_te = self._power_smatrix([S11_2, S21_2, S12_2, X22i_2], n_sub)

        return S_tm, S_te

    def _expm_smatrix(self, P: Tensor, Q: Tensor, thickness: float, *,
                      q_diag_structure: bool = False) -> List[Tensor]:
        """Layer S-matrix from the transfer matrix ``T = exp(i theta A)``, ``A = [[0, P], [Q, 0]]``.

        In the layer ``d/dz' [E; H] = i A [E; H]`` (``z' = k0 z``; torcwa's modes ``W``, ``V = P^-1 W Kz``
        satisfy it), so across a thickness d (``theta = k0 d``)::

            T = [[C, i theta S P], [i theta Q S, I - theta^2 Q H P]],   Y = theta^2 P Q,
            C = cos(sqrt Y),  S = sin(sqrt Y) / sqrt Y,  H = (I - cos(sqrt Y)) / Y

        (even power series in sqrt(Y), i.e. entire functions of Y; ``cos(theta sqrt(QP)) = I - theta^2 Q H P``).
        Evaluated via degree-8 Paterson-Stockmeyer on ``Y / 4^m`` (``||Y / 4^m||_1 <= 1/2``) followed by m
        doubling steps ``C <- 2 C^2 - I``, ``S <- S C``, and exact half-angle ``H = 0.5 S_{m-1}^2``. The
        transfer matrix is mapped to torcwa's gap-mode amplitudes (``E = a+ + a-``, ``H = Vf (a+ - a-)``):
        ``X = G^-1 T G``, ``G = [[I, I], [Vf, -Vf]]``, and then to the scattering matrix
        ``S11 = X11 - X12 X22^-1 X21``, ``S21 = -X22^-1 X21``, ``S12 = X12 X22^-1``, ``S22 = X22^-1``.
        """
        dev, dt = self._device, self._dtype
        n2 = P.shape[0]
        N = n2 // 2
        theta_full = self.omega * float(thickness)

        # Exploit Q = [[diag(qd), Q12], [Q21, -diag(qd)]] structure (2x fewer FLOPs on P@Q, Q@Sn, Q@(Hh@P))
        if not q_diag_structure:
            qd0 = torch.diagonal(Q[:N, :N])
            qd1 = torch.diagonal(Q[N:, N:])
            q_diag_structure = bool(
                torch.equal(Q[:N, :N], torch.diag(qd0)) and torch.equal(Q[N:, N:], -torch.diag(qd0))
                and torch.equal(qd1, -qd0)
            )
        if q_diag_structure:
            qd = torch.diagonal(Q[:N, :N])
            Q12 = Q[:N, N:]
            Q21 = Q[N:, :N]
            PQ_left = P[:, :N] * qd[None, :] + self._mm(P[:, N:], Q21)
            PQ_right = self._mm(P[:, :N], Q12) - P[:, N:] * qd[None, :]
            PQ = torch.cat([PQ_left, PQ_right], dim=1)
            del PQ_left, PQ_right
        else:
            PQ = self._mm(P, Q)

        nrm = float(torch.linalg.matrix_norm(PQ, ord=1).item()) * theta_full ** 2
        n_sub = max(1, int(math.ceil(math.sqrt(nrm / self.EXPM_YMAX)))) if nrm > 0 else 1
        th = theta_full / n_sub
        nrm_sub = nrm / n_sub ** 2
        m = int(math.ceil(math.log(nrm_sub / self.EXPM_RHO, 4))) if nrm_sub > self.EXPM_RHO else 0
        Ys = PQ * (th * th / 4.0 ** m)
        del PQ

        I = torch.eye(n2, dtype=dt, device=dev)
        C, Sn, Hh = self._taylor_double_csh(Ys, m, need_h=True)
        assert Hh is not None
        del Ys

        P_b = self._sl_b(P)
        T11 = C
        T12 = (1j * th) * self._mm(Sn, P_b)
        HhP = self._mm(Hh, P_b)
        del P_b, C, Hh

        if q_diag_structure:
            Q12_a = self._sl_a(Q12)
            Q21_a = self._sl_a(Q21)
            QSn = torch.cat([
                qd[:, None] * Sn[:N, :] + self._mm(Q12_a, Sn[N:, :]),
                self._mm(Q21_a, Sn[:N, :]) - qd[:, None] * Sn[N:, :],
            ], dim=0)
            QHhP = torch.cat([
                qd[:, None] * HhP[:N, :] + self._mm(Q12_a, HhP[N:, :]),
                self._mm(Q21_a, HhP[:N, :]) - qd[:, None] * HhP[N:, :],
            ], dim=0)
            del Q12_a, Q21_a
        else:
            Q_a = self._sl_a(Q)
            QSn = self._mm(Q_a, Sn)
            QHhP = self._mm(Q_a, HhP)
            del Q_a

        T21 = (1j * th) * QSn
        T22 = I - (th * th) * QHhP
        del Sn, HhP, QSn, QHhP

        d11, d12, d21, d22 = self._vf_blocks()
        det = d11 * d22 - d12 * d21
        e11, e12, e21, e22 = d22 / det, -d12 / det, -d21 / det, d11 / det     # Vf^-1 blocks (diagonals)

        def rmul_vf(Mt: Tensor) -> Tensor:        # Mt @ Vf (column scaling by 2x2 diagonal blocks)
            a, b = Mt[:, :N], Mt[:, N:]
            return torch.cat([a * d11 + b * d21, a * d12 + b * d22], dim=1)

        def lmul_vfi(Mt: Tensor) -> Tensor:       # Vf^-1 @ Mt (row scaling)
            a, b = Mt[:N], Mt[N:]
            return torch.cat([e11[:, None] * a + e12[:, None] * b, e21[:, None] * a + e22[:, None] * b], dim=0)

        A12 = rmul_vf(T12)
        A22 = rmul_vf(T22)
        U11, U12 = T11 + A12, T11 - A12
        U21, U22 = T21 + A22, T21 - A22
        del T11, T12, T21, T22, A12, A22
        B21, B22 = lmul_vfi(U21), lmul_vfi(U22)
        X11, X12 = 0.5 * (U11 + B21), 0.5 * (U12 + B22)
        X21, X22 = 0.5 * (U11 - B21), 0.5 * (U12 - B22)
        del U11, U12, U21, U22, B21, B22
        X22i = self._inv(X22)
        S21 = -self._mm(X22i, X21)
        X12_a = self._sl_a(X12)
        S11 = X11 + self._mm(X12_a, S21)
        S12 = self._mm(X12_a, X22i)
        del X12_a
        return self._power_smatrix([S11, S21, S12, X22i], n_sub)

    def _uniform_layer_bdiag(self, thickness: float, eps: complex) -> List[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Exact O(N_h) 2x2 block-diagonal S-matrix of a homogeneous non-magnetic slab (zero dense inversions)."""
        eps_t = torch.as_tensor(complex(eps), dtype=self._dtype, device=self._device)
        kx, ky = self.Kx_norm_dn, self.Ky_norm_dn
        kz = torch.sqrt(eps_t - kx ** 2 - ky ** 2)
        kz = torch.where(torch.imag(kz) < 0, torch.conj(kz), kz)
        ph = torch.exp(1j * self.omega * kz * float(thickness))

        h = self._mode_v_bdiag(eps_t)
        vf = self._vf_blocks()
        vfi = _bdiag2_inv(vf[0], vf[1], vf[2], vf[3])
        v = _bdiag2_mul(vfi, h)
        one = torch.ones_like(kx)
        zero = torch.zeros_like(kx)
        a = (one + v[0], v[1], v[2], one + v[3])
        b = ((one - v[0]) * ph, -v[1] * ph, -v[2] * ph, (one - v[3]) * ph)
        up = _bdiag2_inv(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])
        um = _bdiag2_inv(a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3])
        cf_top = tuple(up[i] + um[i] for i in range(4))
        cf_bot = tuple(up[i] - um[i] for i in range(4))
        id_b = (one, zero, zero, one)
        s11 = tuple(ph * cf_top[i] + cf_bot[i] for i in range(4))
        s21 = tuple(cf_top[i] + ph * cf_bot[i] - id_b[i] for i in range(4))
        return [s11, s21, s21, s11]  # type: ignore[list-item]

    def add_uniform_layer(self, thickness: float, eps: complex) -> None:
        """Homogeneous layer (exact O(N_h) analytic block-diagonal S-matrix)."""
        t0 = time.perf_counter()
        sb = self._uniform_layer_bdiag(float(thickness), complex(eps))
        if self._is_1d and self._S_acc is None:
            s_tm = [torch.diag(sb[i][0]) for i in range(4)]
            s_te = [torch.diag(sb[i][3]) for i in range(4)]
            self._accumulate_1d(s_tm, s_te)
        else:
            self._lift_1d_acc()
            self._accumulate([_bdiag2_to_dense(b) for b in sb])
        self.t_layers += time.perf_counter() - t0

    def _cascade_last(self) -> None:
        """Fold the layer that torcwa just built into the running S-matrix and drop its eigenmodes."""
        S = [self.layer_S11.pop(), self.layer_S21.pop(), self.layer_S12.pop(), self.layer_S22.pop()]
        for lst in (self.Cf, self.Cb, self.P, self.Q, self.kz_norm, self.E_eigvec, self.H_eigvec,
                    self.eps_conv, self.mu_conv):
            if lst:
                lst.pop()
        self._accumulate(S)

    def _accumulate_1d(self, s_tm: List[Tensor], s_te: List[Tensor]) -> None:
        if self._S_acc_1d is None:
            self._S_acc_1d = (s_tm, s_te)
        else:
            acc_tm, acc_te = self._S_acc_1d
            self._S_acc_1d = (self._rs_prod_dense(acc_tm, s_tm)[0], self._rs_prod_dense(acc_te, s_te)[0])

    def _accumulate(self, S: List[Tensor]) -> None:
        if self._S_acc is None:
            self._S_acc = S
        else:
            self._S_acc, _ = self._RS_prod(Sm=self._S_acc, Sn=S, Cm=[[], []], Cn=[[], []])

    def solve(self) -> None:
        """Global S-matrix ``self.S`` = input interface * layers * output interface."""
        if self._is_1d and self._S_acc is None and self._S_acc_1d is not None:
            s_tm, s_te = self._S_acc_1d
            sin_tm = [torch.diag(self._Sin_bdiag[i][0]) for i in range(4)]
            sin_te = [torch.diag(self._Sin_bdiag[i][3]) for i in range(4)]
            sout_tm = [torch.diag(self._Sout_bdiag[i][0]) for i in range(4)]
            sout_te = [torch.diag(self._Sout_bdiag[i][3]) for i in range(4)]
            s_tm = self._rs_prod_dense(sin_tm, s_tm)[0]
            s_tm = self._rs_prod_dense(s_tm, sout_tm)[0]
            s_te = self._rs_prod_dense(sin_te, s_te)[0]
            s_te = self._rs_prod_dense(s_te, sout_te)[0]
            self.S = [_blkdiag_dense(s_tm[i], s_te[i]) for i in range(4)]
            self.C = [[], []]
            return

        n2 = 2 * self.order_N
        if self._S_acc is None:
            eye = torch.eye(n2, dtype=self._dtype, device=self._device)
            zero = torch.zeros(n2, n2, dtype=self._dtype, device=self._device)
            S = [eye, zero, zero.clone(), eye.clone()]
        else:
            S = self._S_acc
        S, _ = self._RS_prod(Sm=self.Sin, Sn=S, Cm=[[], []], Cn=[[], []])
        S, _ = self._RS_prod(Sm=S, Sn=self.Sout, Cm=[[], []], Cn=[[], []])
        self.S = S
        self.C = [[], []]


# ------------------------------------------------------------------------------------------------
# results
# ------------------------------------------------------------------------------------------------

@dataclass
class ReliefResult:
    """RCWA response of one periodic relief cell at normal incidence (see module docstring).

    Arrays are ``[qy + My, qx + Mx]``. ``t[pol]`` / ``t_cross[pol]``: transmitted co-/cross-polarised
    transverse amplitudes at the output face normalised by ``t_ref`` (pol ``"x"``: incident E along x).
    ``r[pol]``: co-polarised reflected amplitudes (raw). ``T[pol]``, ``R[pol]``: power transmittance and
    reflectance summed over propagating orders (raw, not normalised by the reference).
    """

    level_map: np.ndarray
    pitch_wl: float
    levels: int
    material: Material
    incidence: str
    factorization: str
    orders: Tuple[int, int]                     # (My, Mx)
    fy: np.ndarray                              # (2My+1,) spatial frequency in 1/lambda
    fx: np.ndarray                              # (2Mx+1,)
    n_in: complex
    n_out: complex
    height: float                               # relief thickness H (wavelengths)
    t_ref: complex
    t: Dict[str, np.ndarray]
    t_cross: Dict[str, np.ndarray]
    r: Dict[str, np.ndarray]
    T: Dict[str, float]
    R: Dict[str, float]
    T_cross: Dict[str, float]
    timing: Dict[str, float] = field(default_factory=dict)
    freq: float = 1.0                           # simulated frequency (1/lambda); != 1 only for the Rayleigh nudge
    method: str = "eig"                         # layer solver used ("eig" | "expm")
    device: str = "cpu"

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.level_map.shape)  # type: ignore[return-value]

    def kz_out(self) -> np.ndarray:
        """Normalised ``kz / k0`` in the output medium per order (complex; imaginary for evanescent orders)."""
        f2 = self.fy[:, None] ** 2 + self.fx[None, :] ** 2
        return np.sqrt(complex(self.n_out) ** 2 - f2 + 0j)

    def propagating(self) -> np.ndarray:
        """Orders that propagate in the output medium."""
        f2 = self.fy[:, None] ** 2 + self.fx[None, :] ** 2
        return f2 < complex(self.n_out).real ** 2

    def energy_error(self, pol: str = "x") -> float:
        """``|R + T - 1|`` (meaningful for lossless media)."""
        return abs(self.R[pol] + self.T[pol] - 1.0)

    def at_plane(self, pol: str, delta: float) -> np.ndarray:
        """Normalised amplitudes referred to a plane ``delta`` wavelengths below the output face (inside the
        relief for delta > 0): ``t * exp(-i 2 pi (kz_out - n_out) delta)``. Back-propagation in the output
        medium; evanescent orders are left unchanged (they are excluded from every comparison)."""
        kz = self.kz_out()
        ph = np.where(self.propagating(), np.exp(-1j * TWO_PI * (kz - complex(self.n_out)) * float(delta)), 1.0)
        return self.t[pol] * ph

    def summary(self) -> dict:
        return {
            "shape": list(self.shape), "pitch_wl": self.pitch_wl, "levels": self.levels,
            "orders": list(self.orders), "material": self.material.describe(), "incidence": self.incidence,
            "factorization": self.factorization, "T": dict(self.T), "R": dict(self.R),
            "T_cross": dict(self.T_cross), "timing": dict(self.timing),
            "energy_error": {p: self.energy_error(p) for p in self.T},
        }


def _orders_pair(orders: OrdersLike, Ny: int) -> Tuple[int, int]:
    if isinstance(orders, (int, np.integer)):
        My, Mx = int(orders), int(orders)
    else:
        o = list(orders)
        if len(o) != 2:
            raise ValueError(f"orders must be an int or (My, Mx), got {orders!r}")
        My, Mx = int(o[0]), int(o[1])
    if Ny == 1:
        My = 0                                     # 1-D grating: no y harmonics
    if Mx < 0 or My < 0:
        raise ValueError(f"orders must be >= 0, got {(My, Mx)}")
    return My, Mx


#: Relative wavelength increase applied when a retained diffraction order is exactly grazing (kz = 0) in a
#: homogeneous medium of the problem (Rayleigh anomaly). There the exponential-mode basis of RCWA is
#: defective (P is singular; torcwa raises), so the problem is solved at lambda (1 + RAYLEIGH_NUDGE), where
#: that order is barely evanescent. Amplitudes are continuous across the anomaly with a square-root
#: dependence, so the perturbation of the other orders is O(sqrt(2 * 1e-8)) ~ 1e-4 times their coupling to
#: the grazing order, and the conditioning loss (~1 / (2e-8)) still leaves ~1e-9 precision in complex128.
RAYLEIGH_NUDGE = 1e-8


def _rayleigh_safe_freq(period_x: float, period_y: float, Mx: int, My: int,
                        indices: Sequence[complex]) -> float:
    """``1`` unless some retained order (|mx| <= Mx, |my| <= My) is grazing (|k_par| = n, within 1e-9) in
    one of the media ``indices`` (real parts), in which case ``1 / (1 + RAYLEIGH_NUDGE)``."""
    mx = np.arange(-Mx, Mx + 1, dtype=np.float64) / float(period_x)
    my = np.arange(-My, My + 1, dtype=np.float64) / float(period_y)
    f2 = my[:, None] ** 2 + mx[None, :] ** 2
    for n in indices:
        if np.any(np.abs(f2 - complex(n).real ** 2) < 1e-9):
            return 1.0 / (1.0 + RAYLEIGH_NUDGE)
    return 1.0


def _slice_groups(lv: np.ndarray, levels: int) -> List[Tuple[np.ndarray, int]]:
    """Slices m = 1..L-1 (substrate first) as (mask, count) with consecutive identical masks merged."""
    groups: List[Tuple[np.ndarray, int]] = []
    for m in range(1, levels):
        mask = lv >= m
        if groups and np.array_equal(groups[-1][0], mask):
            groups[-1] = (groups[-1][0], groups[-1][1] + 1)
        else:
            groups.append((mask, 1))
    return groups


def _power(Ex: Tensor, Ey: Tensor, kx: Tensor, ky: Tensor, n_med: complex, n_in: complex) -> float:
    """Power flux (fraction of the incident flux) of a set of plane-wave orders in a lossless medium."""
    kz = torch.sqrt(complex(n_med) ** 2 - kx ** 2 - ky ** 2 + 0j)
    prop = kz.real > 1e-9
    kzs = torch.where(prop, kz, torch.ones_like(kz))
    Ez = -(kx * Ex + ky * Ey) / kzs
    e2 = Ex.abs() ** 2 + Ey.abs() ** 2 + Ez.abs() ** 2
    return float(torch.sum(torch.where(prop, kz.real * e2, torch.zeros_like(e2))).item() / complex(n_in).real)


def resolve_method(method: str, device: Union[str, torch.device, None], n_matrix: int) -> Tuple[str, torch.device]:
    """``(method, device)`` for an eigenproblem of size ``n_matrix = 2 (2Mx+1)(2My+1)``.

    ``"auto"``: the eigen-decomposition-free ``"expm"`` path on the GPU when one is available and the
    matrices are large enough to amortise kernel launches (n_matrix >= 400), else torcwa's ``"eig"`` on the
    CPU. An explicit ``device`` is honoured for either method.
    """
    if method not in ("auto", "eig", "expm"):
        raise ValueError(f"method must be 'auto', 'eig' or 'expm', got {method!r}")
    if method == "auto":
        gpu = torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda")
        method = "expm" if (gpu and n_matrix >= 400) else "eig"
        if device is None:
            device = "cuda" if method == "expm" else "cpu"
    if device is None:
        device = "cuda" if (method == "expm" and torch.cuda.is_available()) else "cpu"
    return method, torch.device(device)


def solve_relief(level_map: Union[np.ndarray, Tensor, Sequence], pitch_wl: float, levels: int,
                 material: Union[str, Material, float, complex] = "fused_silica", orders: OrdersLike = 10, *,
                 factorization: str = "li", incidence: str = "substrate", method: str = "auto",
                 device: Union[str, torch.device, None] = None,
                 dtype: torch.dtype = torch.complex128) -> ReliefResult:
    """RCWA of one period of multilevel relief at normal incidence, x- and y-polarised.

    ``level_map`` (Ny, Nx) integers in [0, L): the level of each pixel (row = y); the cell is repeated
    periodically with period ``(Ny p, Nx p)``, ``p = pitch_wl`` wavelengths. ``orders``: Fourier harmonics
    per axis, ``-M..M`` (int, or ``(My, Mx)``; ``My = 0`` when Ny = 1). Both polarisations come from one
    S-matrix. ``method``/``device``: see ``resolve_method``. Returns a ``ReliefResult`` (amplitudes
    normalised by the level-0 reference transmission).
    """
    _require_torcwa()
    lv = np.asarray(level_map.detach().cpu() if isinstance(level_map, Tensor) else level_map)
    if lv.ndim == 1:
        lv = lv[None, :]
    if lv.ndim != 2:
        raise ValueError(f"level_map must be 2-D (Ny, Nx), got shape {lv.shape}")
    lv = lv.astype(np.int64)
    L = int(levels)
    if lv.min() < 0 or lv.max() >= L:
        raise ValueError(f"levels must lie in [0, {L}), got [{lv.min()}, {lv.max()}]")
    if incidence not in ("substrate", "air"):
        raise ValueError(f"incidence must be 'substrate' or 'air', got {incidence!r}")
    mat = get_material(material)
    Ny, Nx = lv.shape
    My, Mx = _orders_pair(orders, Ny)
    p = float(pitch_wl)
    s = slice_thickness(L, mat)
    H = (L - 1) * s
    n_in, n_out = (mat.n_substrate, 1.0) if incidence == "substrate" else (1.0, mat.n_substrate)
    t0 = time.perf_counter()
    method, dev = resolve_method(method, device, 2 * (2 * Mx + 1) * (2 * My + 1))
    freq = _rayleigh_safe_freq(Nx * p, Ny * p, Mx, My, (1.0, mat.n, mat.n_substrate))
    sim = PixelRCWA(Nx * p, Ny * p, Mx, My, complex(n_in) ** 2, complex(n_out) ** 2,
                    factorization=factorization, device=dev, dtype=dtype, freq=freq)
    groups = _slice_groups(lv, L)
    if incidence == "air":
        groups = groups[::-1]                      # from the top of the relief down to the substrate
    for mask, count in groups:
        th = count * s
        if mask.all():
            sim.add_uniform_layer(th, mat.eps)
        elif not mask.any():
            sim.add_uniform_layer(th, 1.0)
        else:
            eps_map = torch.where(torch.from_numpy(mask), torch.tensor(mat.eps, dtype=torch.complex128),
                                  torch.tensor(1.0 + 0j, dtype=torch.complex128))
            sim.add_pixel_layer(th, eps_map, method=method)
    sim.solve()
    S11, S21 = sim.S[0], sim.S[1]
    Nh = sim.order_N
    i00 = (2 * My + 1) * Mx + My
    kx = sim._kx.to(dtype)
    ky = sim._ky.to(dtype)

    def grid(v: Tensor) -> np.ndarray:            # torcwa order vector -> [qy, qx]
        return v.reshape(2 * Mx + 1, 2 * My + 1).transpose(0, 1).detach().cpu().numpy()

    t_ref = reference_transmission(L, mat, incidence, freq)
    t, tc, r, T, R, Tc = {}, {}, {}, {}, {}, {}
    for pol, col in (("x", i00), ("y", Nh + i00)):
        Ext, Eyt = S11[:Nh, col], S11[Nh:, col]
        Exr, Eyr = S21[:Nh, col], S21[Nh:, col]
        co_t, cr_t = (Ext, Eyt) if pol == "x" else (Eyt, Ext)
        t[pol] = grid(co_t) / t_ref
        tc[pol] = grid(cr_t) / t_ref
        r[pol] = grid(Exr if pol == "x" else Eyr)
        T[pol] = _power(Ext, Eyt, kx, ky, n_out, n_in)
        R[pol] = _power(Exr, Eyr, kx, ky, n_in, n_in)
        zero = torch.zeros_like(cr_t)
        # power carried by the cross-polarised transverse component alone (E_y for x incidence, E_x for y)
        Tc[pol] = (_power(zero, Eyt, kx, ky, n_out, n_in) if pol == "x"
                   else _power(Ext, zero, kx, ky, n_out, n_in))
    elapsed = time.perf_counter() - t0
    qy = np.arange(-My, My + 1)
    qx = np.arange(-Mx, Mx + 1)
    return ReliefResult(
        level_map=lv, pitch_wl=p, levels=L, material=mat, incidence=incidence, factorization=factorization,
        orders=(My, Mx), fy=qy / (Ny * p), fx=qx / (Nx * p), n_in=complex(n_in), n_out=complex(n_out),
        height=H, t_ref=t_ref, t=t, t_cross=tc, r=r, T=T, R=R, T_cross=Tc,
        timing={"seconds": elapsed, "n_eig": float(sim.n_eig), "eig_seconds": sim.t_eig,
                "matrix_size": float(2 * Nh), "layers": float(len(groups))},
        freq=freq, method=method, device=str(dev),
    )


def solve_grating_1d(levels_seq: Union[np.ndarray, Sequence[int]], pitch_wl: float, levels: int,
                     material: Union[str, Material, float, complex] = "fused_silica", orders: int = 32,
                     **kw) -> ReliefResult:
    """1-D multilevel grating (pixels along x, grooves along y). ``result.t["TE"]`` (E along the grooves,
    = y-polarised) and ``result.t["TM"]`` (E across the grooves, = x-polarised) are added as aliases; the
    arrays have one y order (shape (1, 2M+1))."""
    res = solve_relief(np.asarray(levels_seq, dtype=np.int64)[None, :], pitch_wl, levels, material,
                       (0, int(orders)), **kw)
    for d in (res.t, res.t_cross, res.r, res.T, res.R, res.T_cross):
        d["TE"] = d["y"]
        d["TM"] = d["x"]
    return res
