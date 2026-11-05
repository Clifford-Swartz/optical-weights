"""Angular-spectrum propagation (plan section 10: energy, analytic Fresnel and lens results, reciprocity).

All checks run in complex128 on the CPU (the transfer function exponent is float64 either way); a
complex64 check confirms the float32 path keeps ~1e-6 accuracy over long distances.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.special import fresnel

from owc.propagate import (Propagator, band_limit_frequency, pass_band_mask, propagate, propagate_adjoint,
                           transfer_function)

WL = 940e-9
C128 = torch.complex128


def _coords(n: int, dx: float, origin: float) -> np.ndarray:
    return (np.arange(n) - origin) * dx


def _energy(u: torch.Tensor) -> float:
    return float(u.abs().pow(2).sum())


def _vdot(a: torch.Tensor, b: torch.Tensor) -> complex:
    return complex((a.conj() * b).sum())


def _rand_field(n: int, gen: torch.Generator) -> torch.Tensor:
    return torch.complex(torch.randn(n, n, generator=gen, dtype=torch.float64),
                         torch.randn(n, n, generator=gen, dtype=torch.float64))


def _in_band_field(n: int, dx: float, d: float, gen: torch.Generator, band_limit: bool = True) -> torch.Tensor:
    """Random field whose spectrum lies inside the pass band of distance d."""
    U = _rand_field(n, gen) * pass_band_mask(n, dx, d, WL, band_limit)
    return torch.fft.ifft2(U, norm="ortho")


# ------------------------------------------------------------------------------------------------
# transfer function
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("band_limit", [True, False])
def test_transfer_function_structure(band_limit):
    n, dx, d = 64, 0.6 * WL, 40 * WL       # dx < lam/sqrt(2): the grid corners are evanescent
    H = transfer_function(n, dx, d, WL, band_limit=band_limit, dtype=C128)
    f = torch.fft.fftfreq(n, d=dx, dtype=torch.float64)
    FY, FX = torch.meshgrid(f, f, indexing="ij")
    f2 = FX ** 2 + FY ** 2
    passed = f2 < 1.0 / WL ** 2
    if band_limit:
        ul = band_limit_frequency(n, dx, d, WL)
        assert ul == pytest.approx(1.0 / (WL * math.sqrt((2 * d / (n * dx)) ** 2 + 1)), rel=1e-15)
        passed &= (FX.abs() <= ul) & (FY.abs() <= ul)
    passed[n // 2, :] = False
    passed[:, n // 2] = False
    assert (~passed).sum() > 0 and passed.sum() > 0
    assert torch.equal(pass_band_mask(n, dx, d, WL, band_limit), passed)
    # |H| = 1 on the pass band (to rounding), exactly 0 elsewhere (evanescent, out of band, Nyquist)
    assert (H[passed].abs() - 1).abs().max() < 1e-14
    assert torch.all(H[~passed] == 0)
    assert H[0, 0] == 1                                    # DC has zero phase: carrier dropped
    # textbook phase 2 pi d (kz - 1/lam) by direct subtraction (loses ~1e-14 rad here)
    kz = torch.sqrt(torch.clamp(1.0 / WL ** 2 - f2, min=0.0))
    ref = torch.exp(1j * 2 * math.pi * d * (kz - 1.0 / WL))
    assert (H[passed] - ref[passed]).abs().max() < 1e-11
    # reciprocity: H(k) == H(-k mod n) exactly
    assert torch.equal(H, torch.roll(torch.flip(H, (0, 1)), (1, 1), (0, 1)))
    # negative distance: conjugate on the pass band (same band limit, it is even in d)
    assert torch.allclose(transfer_function(n, dx, -d, WL, band_limit, dtype=C128), H.conj(), atol=1e-15, rtol=0)
    # complex64 is the rounded complex128 function (exponent evaluated in float64)
    H64 = transfer_function(n, dx, d, WL, band_limit, dtype=torch.complex64)
    assert (H64.to(C128) - H).abs().max() < 1.2e-7        # 2 * 2^-24 (cos and sin each rounded once)


# ------------------------------------------------------------------------------------------------
# (a) energy
# ------------------------------------------------------------------------------------------------

def test_energy_conserved_for_in_band_gaussian_beam():
    n, dx, z, w0 = 256, 2 * WL, 4000 * WL, 24 * WL
    x = _coords(n, dx, n // 2)
    u0 = torch.from_numpy(np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / w0 ** 2)).to(C128)
    # The spectrum ~exp(-pi^2 w0^2 f^2) has relative power e^-46 at u_lim = 0.064/lam: fully in band.
    out = propagate(u0, transfer_function(n, dx, z, WL, dtype=C128))
    assert abs(_energy(out) / _energy(u0) - 1.0) < 1e-10
    # ...and it really propagated: Gaussian-beam on-axis amplitude w0 / w(z) = (1 + (z/zR)^2)^-1/2
    zR = math.pi * w0 ** 2 / WL
    expect = 1.0 / math.sqrt(1.0 + (z / zR) ** 2)          # 0.412; paraxial error ~(lam/(pi w0))^2 ~ 2e-4
    assert abs(out[n // 2, n // 2].abs().item() - expect) < 1e-3


@pytest.mark.parametrize("band_limit", [True, False])
@pytest.mark.parametrize("n,dx", [(64, 0.4 * WL), (65, 1.5 * WL)])
def test_energy_never_increases_and_obeys_parseval(band_limit, n, dx, gen):
    u = _rand_field(n, gen)
    U = torch.fft.fft2(u, norm="ortho")
    for d in (3 * WL, 300 * WL, -50 * WL):
        out = propagate(u, transfer_function(n, dx, d, WL, band_limit, dtype=C128))
        e_in, e_out = _energy(u), _energy(out)
        assert e_out <= e_in * (1 + 1e-12)
        # exactly the in-band part of the input power survives (rounding ~1e-15 relative)
        e_band = float((U.abs() ** 2 * pass_band_mask(n, dx, d, WL, band_limit)).sum())
        assert abs(e_out - e_band) <= 1e-12 * e_in


# ------------------------------------------------------------------------------------------------
# (b) Fresnel diffraction by a square aperture
# ------------------------------------------------------------------------------------------------

def _fresnel_slit(x: np.ndarray, a: float, z: float) -> np.ndarray:
    """Fresnel field of a unit slit |x'| <= a/2 at distance z, carrier exp(ikz) removed.

    U(x) = (i lam z)^-1/2 int exp(i pi (x - x')^2 / (lam z)) dx'
         = exp(-i pi/4)/sqrt(2) [(C(t2) - C(t1)) + i (S(t2) - S(t1))],  t = sqrt(2/(lam z)) (x' - x).
    """
    s = math.sqrt(2.0 / (WL * z))
    S2, C2 = fresnel(s * (a / 2 - x))
    S1, C1 = fresnel(s * (-a / 2 - x))
    return np.exp(-1j * np.pi / 4) / np.sqrt(2) * ((C2 - C1) + 1j * (S2 - S1))


def _square_aperture_errors(refine: int):
    """ASM vs analytic Fresnel for a 384 lam square aperture at Fresnel number a^2/(4 lam z) = 4.

    dx = 8 lam / refine, aperture 48*refine samples, grid 512*refine. Returns relative L2 errors over the
    central region |x|, |y| <= a/2 for (ASM vs analytic, Fresnel-TF vs analytic, ASM vs Fresnel-TF).
    """
    dx, n, A = 8 * WL / refine, 512 * refine, 48 * refine
    a = A * dx
    z = a ** 2 / (4 * WL * 4.0)                       # 9216 lam
    # Sampling of the Fresnel chirp in the central region: |x - x'| <= a, local frequency a/(lam z)
    # = 0.33/dx < 1/(2 dx) at refine=1, so the aperture integral is resolved (no aliasing). The grid is
    # 4096 lam wide; the band-limited field spreads at most z/(2 dx) = 576 lam: no wrap-around.
    assert a * dx < WL * z / 2
    x = _coords(n, dx, n / 2 - 0.5)                   # aperture symmetric about the grid centre
    ap = np.abs(x) < a / 2
    assert ap.sum() == A
    u0 = torch.from_numpy((ap[:, None] & ap[None, :]).astype(np.complex128))
    asm = propagate(u0, transfer_function(n, dx, z, WL, dtype=C128)).numpy()
    f = np.fft.fftfreq(n, d=dx)
    fres_tf = np.fft.ifft2(np.fft.fft2(u0.numpy()) * np.exp(-1j * np.pi * WL * z * (f[:, None] ** 2 + f[None, :] ** 2)))
    fx = _fresnel_slit(x, a, z)
    ref = fx[:, None] * fx[None, :]
    r = np.abs(x) <= a / 2
    sel = np.ix_(r, r)
    nrm = np.linalg.norm(ref[sel])
    rel = lambda p, q: float(np.linalg.norm(p[sel] - q[sel]) / nrm)
    return rel(asm, ref), rel(fres_tf, ref), rel(asm, fres_tf)


def test_square_aperture_matches_fresnel_integrals():
    e1, disc1, parax1 = _square_aperture_errors(1)
    e2, disc2, parax2 = _square_aperture_errors(2)
    # Measured: e1 = 9.6e-3, e2 = 2.3e-3. The residual is dominated by sampling the aperture, not by
    # the propagator: the sampled top-hat's spectrum is a Dirichlet kernel ~ sin(pi a f) dx cot(pi f dx)
    # rather than sin(pi a f)/(pi f), a relative change (pi f dx)^2/3 that reaches ~10% at the
    # edge-wave frequencies f ~ a/(lam z) = 0.33/dx; the edge waves carry ~10% of the central field.
    # Hence the ~1e-2 tolerance at refine=1, and the residual must fall as O(dx^2) under refinement.
    assert e1 < 1.5e-2
    assert e2 < 3.5e-3
    assert e1 / e2 > 3.0                               # O(dx^2): measured 4.2x for a 2x finer grid
    # The same sampled input through the paraxial (Fresnel) transfer function shows the same
    # discretisation error, which converges at the same O(dx^2) rate (9.6e-3 -> 2.2e-3)...
    assert abs(disc1 - e1) < 0.1 * e1 and disc1 / disc2 > 3.5
    # ...and the exact-vs-paraxial difference is the true non-paraxial correction: small at this
    # aperture/distance (~8e-4) and independent of the grid (it is physics, not discretisation).
    assert 2e-4 < parax1 < 2e-3 and 2e-4 < parax2 < 2e-3
    assert abs(parax1 - parax2) < 0.3 * parax1


# ------------------------------------------------------------------------------------------------
# (c) thin lens focus
# ------------------------------------------------------------------------------------------------

def test_thin_lens_focus_is_sinc_squared():
    n, dx = 256, 2 * WL
    A = 33                                             # aperture samples, symmetric about index n//2
    a = A * dx
    f = 8 * a * dx / WL                                # lens phase sampled: needs f >= a dx / lam (8x margin)
    x = _coords(n, dx, n // 2)
    ap1 = np.abs(x) <= (A // 2) * dx
    assert ap1.sum() == A
    lens = np.exp(-1j * np.pi * (x[:, None] ** 2 + x[None, :] ** 2) / (WL * f))   # converging lens
    u0 = torch.from_numpy(lens * (ap1[:, None] & ap1[None, :]))
    out = propagate(u0, transfer_function(n, dx, f, WL, dtype=C128))
    inten = (out.abs() ** 2).numpy()
    c = n // 2
    assert np.unravel_index(np.argmax(inten), inten.shape) == (c, c)   # focus on axis, at distance f
    inten /= inten[c, c]
    first_zero = WL * f / a                            # = 8 dx
    assert first_zero == pytest.approx(8 * dx)
    an = np.sinc(a * x / (WL * f)) ** 2                # np.sinc(t) = sin(pi t)/(pi t)
    ref = an[:, None] * an[None, :]
    r = np.abs(x) <= 2 * first_zero                    # central lobe + first side lobes
    p, q = inten[np.ix_(r, r)].ravel(), ref[np.ix_(r, r)].ravel()
    corr = float(np.dot(p - p.mean(), q - q.mean()) / (np.linalg.norm(p - p.mean()) * np.linalg.norm(q - q.mean())))
    # Measured 0.9999+: residual differences are the Dirichlet-vs-sinc envelope of the 33-sample
    # aperture and the tiny spherical aberration of a paraxial lens phase under exact propagation (NA 0.03).
    assert corr > 0.99
    zr = int(round(first_zero / dx))
    for profile in (inten[c, :], inten[:, c]):
        for side in (+1, -1):
            window = [c + side * k for k in range(zr - 3, zr + 4)]
            k_min = window[int(np.argmin(profile[window]))]
            assert abs(abs(k_min - c) - zr) <= 1           # first zero at +-lam f / a within one sample
            assert profile[k_min] < 1e-3                    # and it is a true (near) zero


# ------------------------------------------------------------------------------------------------
# (d) Rayleigh-Sommerfeld, non-paraxial
# ------------------------------------------------------------------------------------------------

def test_matches_rayleigh_sommerfeld_in_nonparaxial_regime():
    n, dx, z, w0 = 256, WL / 2, 20 * WL, 1.5 * WL
    k = 2 * math.pi / WL
    x = _coords(n, dx, n // 2)
    u0 = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / w0 ** 2)
    # Spectrum ~exp(-pi^2 w0^2 f^2): 2e-10 of the peak at f = 1/lam = Nyquist, so nothing evanescent and
    # negligible aliasing, while the angular content reaches ~30 degrees (non-paraxial). Band limit off
    # as required for an exact check; the 128 lam window holds the beam (w(z) ~ 4.5 lam) without wrap.
    asm = propagate(torch.from_numpy(u0).to(C128), transfer_function(n, dx, z, WL, band_limit=False, dtype=C128))
    asm = asm.numpy() * np.exp(1j * k * z)            # restore the dropped carrier
    f = np.fft.fftfreq(n, d=dx)
    parax = np.fft.ifft2(np.fft.fft2(u0) * np.exp(-1j * np.pi * WL * z * (f[:, None] ** 2 + f[None, :] ** 2)))
    parax = parax * np.exp(1j * k * z)
    # RS-I: U(P) = sum u0(Q) z/(2 pi R^2) (1/R - i k) e^{ikR} dx^2. The integrand is band-limited to
    # ~(1/lam + 0.4/lam) < 2/lam = 1/dx (the kernel's evanescent tail has decayed by e^-170 there), so the
    # Riemann sum is spectrally exact; the source is truncated where u0 < 1e-16.
    src = u0 > 1e-16
    xs = np.broadcast_to(x[None, :], u0.shape)[src]
    ys = np.broadcast_to(x[:, None], u0.shape)[src]
    us = u0[src]
    pts = [(0, 0), (4, 0), (0, -6), (6, 6), (10, -4), (-8, 16), (-18, 0)]   # samples; last two at ~24 deg
    rs = []
    for iy, ix in pts:
        R = np.sqrt((x[n // 2 + ix] - xs) ** 2 + (x[n // 2 + iy] - ys) ** 2 + z ** 2)
        h = z / (2 * np.pi * R ** 2) * (1.0 / R - 1j * k) * np.exp(1j * k * R)
        rs.append(np.sum(us * h) * dx * dx)
    rs = np.array(rs)
    got = np.array([asm[n // 2 + iy, n // 2 + ix] for iy, ix in pts])
    pg = np.array([parax[n // 2 + iy, n // 2 + ix] for iy, ix in pts])
    scale = np.abs(rs).max()
    assert np.all(np.abs(rs) > 1e-2 * scale)          # every point carries real signal
    # Both methods solve the same boundary-value problem exactly; the only difference is how the sampled
    # source is read (Riemann sum vs band-limited interpolant), i.e. its aliasing exp(-pi^2 w0^2/(4 dx^2))
    # = 2e-10. Measured 7e-11. The plan asks for < 1e-3; we assert 1e-8 to keep the check sharp.
    assert np.abs(got - rs).max() / scale < 1e-8
    assert np.all(np.abs(got - rs) / np.abs(rs) < 1e-7)
    # The regime really is non-paraxial: the Fresnel transfer function misses by ~1.6e-2 (>> 1e-3).
    assert np.abs(pg - rs).max() / scale > 5e-3


# ------------------------------------------------------------------------------------------------
# (e) reciprocity, adjoint, semigroup, inversion
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("band_limit", [True, False])
@pytest.mark.parametrize("n", [48, 49])
def test_reciprocity_bilinear_symmetry(n, band_limit, gen):
    dx, d = 0.7 * WL, 25 * WL
    a, b = _rand_field(n, gen), _rand_field(n, gen)
    H = transfer_function(n, dx, d, WL, band_limit, dtype=C128)
    lhs = complex((a * propagate(b, H)).sum())         # no conjugation: P^T = P
    rhs = complex((propagate(a, H) * b).sum())
    assert abs(lhs - rhs) <= 1e-12 * math.sqrt(_energy(a) * _energy(b))


@pytest.mark.parametrize("band_limit", [True, False])
def test_adjoint_identity(band_limit, gen):
    n, dx, d = 50, 0.9 * WL, -60 * WL
    u, v = _rand_field(n, gen), _rand_field(n, gen)
    H = transfer_function(n, dx, d, WL, band_limit, dtype=C128)
    lhs = _vdot(propagate(u, H), v)
    rhs = _vdot(u, propagate_adjoint(v, H))
    assert abs(lhs - rhs) <= 1e-12 * math.sqrt(_energy(u) * _energy(v))
    prop = Propagator(n, dx, WL, band_limit, dtype=C128)
    assert abs(_vdot(prop(u, d), v) - _vdot(u, prop.adjoint(v, d))) <= 1e-12 * math.sqrt(_energy(u) * _energy(v))


@pytest.mark.parametrize("d1,d2", [(37 * WL, 81 * WL), (-30 * WL, 70 * WL), (120 * WL, -45 * WL)])
def test_semigroup_on_in_band_fields(d1, d2, gen):
    n, dx = 64, 0.8 * WL
    prop = Propagator(n, dx, WL, dtype=C128)
    # band-limited to the narrowest pass band involved
    d_wide = max(abs(d1), abs(d2), abs(d1 + d2))
    u = _in_band_field(n, dx, d_wide, gen)
    two_steps = prop(prop(u, d2), d1)
    one_step = prop(u, d1 + d2)
    assert (two_steps - one_step).abs().max() <= 1e-12 * u.abs().max()
    assert abs(_energy(one_step) / _energy(u) - 1) < 1e-12


def test_negative_distance_undoes_propagation(gen):
    n, dx, d = 64, 1.1 * WL, 500 * WL
    u = _in_band_field(n, dx, d, gen)
    H, Hm = transfer_function(n, dx, d, WL, dtype=C128), transfer_function(n, dx, -d, WL, dtype=C128)
    back = propagate(propagate(u, H), Hm)
    assert (back - u).abs().max() <= 1e-12 * u.abs().max()
    prop = Propagator(n, dx, WL, dtype=C128)
    assert (prop.adjoint(prop(u, d), d) - u).abs().max() <= 1e-12 * u.abs().max()
    # an out-of-band field is not recovered: band limiting really discards those components
    w = _rand_field(n, gen)
    assert (propagate(propagate(w, H), Hm) - w).abs().max() > 1e-3


def test_propagator_cache_devices_and_identity(gen):
    n, dx, d = 32, 1.0 * WL, 77 * WL
    prop = Propagator(n, dx, WL, dtype=C128, cache_size=3)
    H1 = prop.H(d)
    assert prop.H(d) is H1                                        # cached
    assert torch.equal(H1, transfer_function(n, dx, d, WL, dtype=C128))
    u = _rand_field(n, gen)
    assert torch.equal(prop(u, d), propagate(u, H1))
    assert torch.equal(prop.adjoint(u, d), propagate_adjoint(u, H1))
    assert prop(u, 0.0) is u and prop.adjoint(u, 0.0) is u          # zero gap: no propagation at all
    H2 = prop.H(d, wavelength=1.01 * WL)
    assert torch.equal(H2, transfer_function(n, dx, d, 1.01 * WL, dtype=C128))
    for j in range(10):
        prop.H((j + 1) * WL)
    assert len(prop._cache) <= 3                                   # bounded LRU
    out64 = prop(u.to(torch.complex64), d)                         # H built in the input's dtype
    assert out64.dtype == torch.complex64
    assert (out64.to(C128) - prop(u, d)).abs().max() < 1e-5 * u.abs().max()
    assert prop.u_lim(d) == band_limit_frequency(n, dx, d, WL)
    with pytest.raises(ValueError):
        prop(torch.zeros(n + 1, n + 1, dtype=C128), d)


def test_complex64_accurate_over_long_distances(gen):
    # d ~ 1.6e4 lam gives transfer-function phases ~1e3 rad. With the float64 exponent the complex64
    # result differs from complex128 only by FFT rounding (~1e-7 * log2(n) relative).
    n, dx, d = 256, 4 * WL, 16384 * WL
    u = _in_band_field(n, dx, d, gen)
    ref = propagate(u, transfer_function(n, dx, d, WL, dtype=C128))
    got = propagate(u.to(torch.complex64), transfer_function(n, dx, d, WL, dtype=torch.complex64))
    rel = float(torch.linalg.norm(got.to(C128) - ref) / torch.linalg.norm(ref))
    assert rel < 2e-6
