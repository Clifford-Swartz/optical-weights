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
        self.n_eig = 0
        self.t_eig = 0.0
        self.t_layers = 0.0
        self._kx = self.Kx_norm_dn.real.to(torch.float64)
        self._ky = self.Ky_norm_dn.real.to(torch.float64)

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
        ei = torch.linalg.inv(e_conv)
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

    def add_pixel_layer(self, thickness: float, eps_map: Tensor, method: str = "eig") -> None:
        """Add a layer of thickness ``thickness`` (wavelengths) whose permittivity is the pixel map
        ``eps_map`` (Ny, Nx) (row = y). Layers are added from the input side towards the output side.

        ``method="eig"``: torcwa's eigenmode S-matrix (dense ``torch.linalg.eig`` of ``PQ``; CPU LAPACK or
        MAGMA). ``method="expm"``: eigen-decomposition-free transfer matrix (``_expm_smatrix``; matrix
        products and inversions only, fast on the GPU). Both give the same S-matrix (tested).
        """
        t0 = time.perf_counter()
        P, Q, e_conv = self._pq(eps_map)
        if method == "expm":
            self._accumulate(self._expm_smatrix(P, Q, float(thickness)))
            self.t_layers += time.perf_counter() - t0
            return
        if method != "eig":
            raise ValueError(f"method must be 'eig' or 'expm', got {method!r}")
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

    def _expm_smatrix(self, P: Tensor, Q: Tensor, thickness: float) -> List[Tensor]:
        """Layer S-matrix from the transfer matrix ``T = exp(i theta A)``, ``A = [[0, P], [Q, 0]]``.

        In the layer ``d/dz' [E; H] = i A [E; H]`` (``z' = k0 z``; torcwa's modes ``W``, ``V = P^-1 W Kz``
        satisfy it), so across a thickness d (``theta = k0 d``)::

            T = [[C, i theta S P], [i theta Q S, I - theta^2 Q H P]],   Y = theta^2 P Q,
            C = cos(sqrt Y),  S = sin(sqrt Y) / sqrt Y,  H = (I - cos(sqrt Y)) / Y

        (even power series in sqrt(Y), i.e. entire functions of Y; ``cos(theta sqrt(QP)) = I - theta^2 Q H P``).
        They are evaluated by a 9-term Taylor series of ``Y / 4^m`` (``||Y / 4^m||_1 <= 1/2``) followed by m
        doubling steps ``C <- 2 C^2 - I``, ``S <- S C``, ``H <- H (I + C) / 2``. The transfer matrix is mapped
        to torcwa's gap-mode amplitudes (``E = a+ + a-``, ``H = Vf (a+ - a-)``): ``X = G^-1 T G``,
        ``G = [[I, I], [Vf, -Vf]]``, and then to the scattering matrix ``S11 = X11 - X12 X22^-1 X21``,
        ``S21 = -X22^-1 X21``, ``S12 = X12 X22^-1``, ``S22 = X22^-1`` (torcwa's Tf, Rf, Rb, Tb). Layers with
        ``theta^2 ||PQ||_1 > EXPM_YMAX`` are split into identical sub-layers whose S-matrix is cascaded with
        itself (binary powering), so no exponentially growing evanescent factor exceeds ~e^3.
        """
        dev, dt = self._device, self._dtype
        n2 = P.shape[0]
        N = n2 // 2
        theta_full = self.omega * float(thickness)
        PQ = P @ Q
        nrm = float(torch.linalg.matrix_norm(PQ, ord=1).item()) * theta_full ** 2
        n_sub = max(1, int(math.ceil(math.sqrt(nrm / self.EXPM_YMAX)))) if nrm > 0 else 1
        th = theta_full / n_sub
        nrm_sub = nrm / n_sub ** 2
        m = int(math.ceil(math.log(nrm_sub / self.EXPM_RHO, 4))) if nrm_sub > self.EXPM_RHO else 0
        Ys = PQ * (th * th / 4.0 ** m)
        I = torch.eye(n2, dtype=dt, device=dev)
        C = I.clone()
        Sn = I.clone()
        Hh = I * 0.5
        Yk = I
        fact = [math.factorial(k) for k in range(2 * self.EXPM_TERMS + 3)]
        for k in range(1, self.EXPM_TERMS + 1):
            Yk = Yk @ Ys
            sg = -1.0 if k % 2 else 1.0
            C = C + (sg / fact[2 * k]) * Yk
            Sn = Sn + (sg / fact[2 * k + 1]) * Yk
            Hh = Hh + (sg / fact[2 * k + 2]) * Yk
        del Yk, Ys, PQ
        for _ in range(m):
            Sn = Sn @ C
            Hh = (Hh @ (I + C)) * 0.5
            C = 2.0 * (C @ C) - I
        T11 = C
        T12 = (1j * th) * (Sn @ P)
        T21 = (1j * th) * (Q @ Sn)
        T22 = I - (th * th) * (Q @ (Hh @ P))
        del C, Sn, Hh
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
        X22i = torch.linalg.inv(X22)
        S21 = -(X22i @ X21)
        S11 = X11 + X12 @ S21
        S12 = X12 @ X22i
        S = [S11, S21, S12, X22i]
        # identical sub-layers: S^(n_sub) by binary powering of the Redheffer product
        out: Optional[List[Tensor]] = None
        base = S
        k = n_sub
        while k > 0:
            if k & 1:
                out = base if out is None else self._RS_prod(Sm=out, Sn=base, Cm=[[], []], Cn=[[], []])[0]
            k >>= 1
            if k:
                base = self._RS_prod(Sm=base, Sn=base, Cm=[[], []], Cn=[[], []])[0]
        assert out is not None
        return out

    def add_uniform_layer(self, thickness: float, eps: complex) -> None:
        """Homogeneous layer (torcwa's analytic eigenmodes)."""
        t0 = time.perf_counter()
        self.add_layer(float(thickness), eps=complex(eps), mu=1.0)
        self._cascade_last()
        self.t_layers += time.perf_counter() - t0

    def _cascade_last(self) -> None:
        """Fold the layer that torcwa just built into the running S-matrix and drop its eigenmodes."""
        S = [self.layer_S11.pop(), self.layer_S21.pop(), self.layer_S12.pop(), self.layer_S22.pop()]
        for lst in (self.Cf, self.Cb, self.P, self.Q, self.kz_norm, self.E_eigvec, self.H_eigvec,
                    self.eps_conv, self.mu_conv):
            if lst:
                lst.pop()
        self._accumulate(S)

    def _accumulate(self, S: List[Tensor]) -> None:
        if self._S_acc is None:
            self._S_acc = S
        else:
            self._S_acc, _ = self._RS_prod(Sm=self._S_acc, Sn=S, Cm=[[], []], Cn=[[], []])

    def solve(self) -> None:
        """Global S-matrix ``self.S`` = input interface * layers * output interface."""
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
