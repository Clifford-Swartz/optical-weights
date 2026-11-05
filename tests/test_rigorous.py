"""Tests for owc.rigorous (plan section 8.3): RCWA wrapper, pixel models, pitch check pipeline.

Tolerances are justified next to each assertion; measured values (complex128) are quoted.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from owc.config import OpticsConfig
from owc.system import DeviceDraw, OpticalSystem

rcwa = pytest.importorskip("owc.rigorous.rcwa")
if not rcwa.torcwa_available():
    pytest.skip("torcwa not installed", allow_module_level=True)

from owc.rigorous.plate_model import (MultisliceModel, PixelModel, best_reference_plane, fit_pixel_model,  # noqa: E402
                                      make_plate_fn, make_taps, pooled_error, samples_from_result, tea_orders)
from owc.rigorous.rcwa import (PixelRCWA, airy_slab, get_material, pixel_fourier_coefficients,  # noqa: E402
                               slice_thickness, solve_grating_1d, solve_relief, thin_film,
                               uniform_level_transmission)

L = 16
TWO_PI = 2.0 * math.pi
HAS_GPU = torch.cuda.is_available()


# ------------------------------------------------------------------------------------------------
# planar stacks: RCWA vs analytic thin-film formulas
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_in,n_slab,n_out,d", [(1.0, 1.4507, 1.0, 0.37), (1.4507, 2.4, 1.0, 0.61),
                                                  (1.0, 3.6, 1.4507, 0.23), (1.4507, 3.6 + 0.01j, 1.0, 0.5)])
@pytest.mark.parametrize("path", ["uniform", "pixel"])
def test_slab_matches_airy(n_in, n_slab, n_out, d, path):
    """A homogeneous slab in RCWA (torcwa's analytic path and the pixel-layer path with Li's matrices)
    equals the Airy (Fabry-Perot) formula. Measured |t - t_Airy| <= 2e-14; 1e-10 leaves room for the
    pixel path's dense inversions (condition numbers ~1e2)."""
    t_a, r_a = airy_slab(n_slab, d, n_in, n_out)
    t_c, r_c = thin_film([n_slab], [d], n_in, n_out)
    assert abs(t_c - t_a) < 1e-13 and abs(r_c - r_a) < 1e-13       # two independent formulas, float64
    sim = PixelRCWA(1.3, 1.3, 2, 2, n_in ** 2, n_out ** 2)
    if path == "uniform":
        sim.add_uniform_layer(d, n_slab ** 2)
    else:
        sim.add_pixel_layer(d, torch.full((3, 3), n_slab ** 2, dtype=torch.complex128))
    sim.solve()
    i00 = 5 * 2 + 2
    t = complex(sim.S[0][i00, i00])
    r = complex(sim.S[1][i00, i00])
    assert abs(t - t_a) < 1e-10 and abs(r - r_a) < 1e-10
    if complex(n_slab).imag == 0:
        # lossless: power conservation with the impedance factor, T = (n_out / n_in) |t|^2
        assert abs((n_out / n_in) * abs(t) ** 2 + abs(r) ** 2 - 1.0) < 1e-12


@pytest.mark.parametrize("material", ["fused_silica", "tio2", "silicon"])
def test_uniform_relief_phase_and_energy(material):
    """Uniform level-l relief: the normalised transmission is the slab value and R + T = 1.

    Fused silica relief is etched into a fused-silica substrate, so there is a single interface at any
    height and the normalised phase must be exactly the TEA phase 2 pi (n - 1) h / lambda = l Delta (and
    |tau| = 1). TiO2 and silicon films on glass add the film's Fabry-Perot ripple; there the RCWA value must
    equal the analytic thin-film tau_l. Period 2.5 lambda has no grazing order (no Rayleigh nudge), so the
    comparison is at round-off: 1e-9 (measured 8e-16). Energy: 1e-6 required (measured 7e-16).
    """
    mat = get_material(material)
    tau = uniform_level_transmission(L, mat)
    for lvl in (0, 1, 5, 11, 15):
        res = solve_relief(np.full((2, 2), lvl), 1.25, L, mat, orders=2, method="eig", device="cpu")
        assert res.freq == 1.0
        a = res.t["x"][2, 2]
        assert abs(a - tau[lvl]) < 1e-9
        assert abs(res.t["y"][2, 2] - a) < 1e-12                       # normal incidence: no pol dependence
        assert res.energy_error("x") < 1e-6 and res.energy_error("y") < 1e-6
        # uniform cell: no diffraction into other orders
        others = np.abs(res.t["x"]).copy()
        others[2, 2] = 0.0
        assert others.max() < 1e-12
        if mat.single_material:
            h = lvl * slice_thickness(L, mat)
            tea_phase = TWO_PI * (complex(mat.n).real - 1.0) * h
            assert abs(np.angle(a * np.exp(-1j * tea_phase))) < 1e-9
            assert abs(abs(a) - 1.0) < 1e-9


def test_rayleigh_anomaly_nudge():
    """Period 2 lambda puts the |q| = 2 orders exactly at grazing (kz = 0), where the exponential-mode basis
    is singular. The solver nudges the wavelength by 1e-8 and must stay energy conserving (1e-6) and give
    the TEA phase of a uniform slab to 1e-6 (the nudge shifts phases by ~2 pi 1e-8 (n-1) h ~ 1e-7)."""
    res = solve_relief(np.full((2, 2), 9), 1.0, L, "fused_silica", orders=3, method="eig", device="cpu")
    assert res.freq != 1.0
    assert res.energy_error("x") < 1e-6
    assert abs(res.t["x"][3, 3] - np.exp(1j * 9 * TWO_PI / L)) < 1e-6


# ------------------------------------------------------------------------------------------------
# patterned relief
# ------------------------------------------------------------------------------------------------

def test_shallow_binary_grating_matches_tea_at_large_pitch():
    """Pitch 10 lambda, binary grating of levels 0/1 (height s = 0.139 lambda, TEA phase step 0.39 rad).

    Thin-element theory holds when the relief is shallow and the pixels are many wavelengths wide: the
    field deviates from TEA only within ~sqrt(lambda h) ~ 0.4 lambda of each edge, and with a small phase
    step. In the pixel band (|f| <= 1/p, the orders the plate is designed to use) the measured RCWA-TEA
    discrepancy is 0.25 % (TE) and 0.35 % (TM) at M = 64 and M = 128. Bound: 1.5 % (4x margin; an
    order-indexing or half-pixel phase error would give an O(1) discrepancy). The zero order is within
    2e-3 (measured 5e-4 / 1.3e-3).
    """
    seq = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1])
    res = solve_grating_1d(seq, 10.0, L, "fused_silica", orders=64, method="eig", device="cpu")
    assert res.energy_error("x") < 1e-6 and res.energy_error("y") < 1e-6
    for pol in ("x", "y"):                                             # TM, TE (TE stored transposed)
        s = samples_from_result(res, None, pols=(pol,))[0]
        q = np.arange(-64, 65).reshape(s.amp.shape)
        band = (np.abs(q) <= 10) & s.mask
        c = s.tea()
        D = np.sqrt(np.sum(np.abs(s.amp - c)[band] ** 2) / np.sum(np.abs(c)[band] ** 2))
        assert D < 0.015, (pol, D)
        k0 = s.amp.size // 2
        assert abs(s.amp.ravel()[k0] - c.ravel()[k0]) < 2e-3


def test_li_factorisation_converges_faster_for_tm():
    """1-D 16-level grating at pitch lambda: Li's inverse rule and Laurent's rule converge to the same TM
    amplitudes, Li much faster (measured in-band error vs M = 120: Li 2.9e-3 at M = 20, Laurent 1.9e-2);
    TE is identical for both (Li's rules reduce to Laurent's for E parallel to the grooves)."""
    rng = np.random.default_rng(0)
    seq = rng.integers(0, L, size=8)
    ref_li = solve_grating_1d(seq, 1.0, L, "fused_silica", orders=120, factorization="li", method="eig",
                              device="cpu")
    ref_la = solve_grating_1d(seq, 1.0, L, "fused_silica", orders=120, factorization="laurent", method="eig",
                              device="cpu")
    sl = slice(120 - 7, 120 + 8)
    b = ref_li.t["TM"][0, sl]
    # converged references agree (Laurent's slow O(1/M) convergence leaves ~3e-3 at M = 120)
    assert np.linalg.norm(ref_la.t["TM"][0, sl] - b) / np.linalg.norm(b) < 1e-2
    e = {}
    for fac in ("li", "laurent"):
        r = solve_grating_1d(seq, 1.0, L, "fused_silica", orders=20, factorization=fac, method="eig",
                             device="cpu")
        e[fac] = np.linalg.norm(r.t["TM"][0, 20 - 7:20 + 8] - b) / np.linalg.norm(b)
        te = np.linalg.norm(r.t["TE"][0, 20 - 7:20 + 8] - ref_li.t["TE"][0, sl])
        e[fac + "_te"] = te
    assert e["li"] < 0.5 * e["laurent"]
    assert abs(e["li_te"] - e["laurent_te"]) < 1e-12


def test_patch_energy_and_polarisation_symmetry():
    """2-D 4 x 4 cell (pitch lambda, M = 6): R + T = 1 for both polarisations (lossless, 1e-6; measured
    9e-12), and the mirror identity t_y(map) = transpose(t_x(transpose(map))) to 1e-9 (measured 1e-11)."""
    rng = np.random.default_rng(1)
    lm = rng.integers(0, L, size=(4, 4))
    r1 = solve_relief(lm, 1.0, L, "fused_silica", orders=6, method="eig", device="cpu")
    r2 = solve_relief(lm.T.copy(), 1.0, L, "fused_silica", orders=6, method="eig", device="cpu")
    for r in (r1, r2):
        assert r.energy_error("x") < 1e-6 and r.energy_error("y") < 1e-6
    assert np.abs(r1.t["y"] - r2.t["x"].T).max() < 1e-9
    assert r1.T_cross["x"] > 0.0                                      # 2-D pixels convert some polarisation


@pytest.mark.skipif(not HAS_GPU, reason="expm path benchmarked on the GPU")
def test_expm_solver_matches_eigen_solver():
    """The eigen-decomposition-free layer solver (Taylor + doubling of cos/sin functions of PQ, transfer ->
    scattering conversion) reproduces torcwa's eigenmode S-matrix: measured 1.1e-12 relative (period without
    grazing orders). Bound 1e-9. Energy error of the expm path 1e-6 (measured 7e-14)."""
    rng = np.random.default_rng(3)
    lm = rng.integers(0, L, size=(4, 4))
    ra = solve_relief(lm, 1.3, L, "fused_silica", orders=6, method="eig", device="cpu")
    rb = solve_relief(lm, 1.3, L, "fused_silica", orders=6, method="expm", device="cuda")
    for pol in ("x", "y"):
        assert np.abs(ra.t[pol] - rb.t[pol]).max() / np.abs(ra.t[pol]).max() < 1e-9
        assert rb.energy_error(pol) < 1e-6


# ------------------------------------------------------------------------------------------------
# pixel models
# ------------------------------------------------------------------------------------------------

def test_pixel_model_fourier_and_sample_domains_agree():
    """A random per-level kernel model: its Fourier-domain orders equal the exact Fourier coefficients of
    its sample-domain output (periodic) to round-off (measured 3e-16), and the identity model's orders are
    the TEA coefficients."""
    rng = np.random.default_rng(5)
    lm = rng.integers(0, L, size=(6, 7))
    assert np.abs(PixelModel.identity(L).orders(lm, 5, 6) - tea_orders(lm, L, 5, 6)).max() < 1e-14
    taps = make_taps(2)
    ghat = 0.1 * (rng.normal(size=(L, len(taps))) + 1j * rng.normal(size=(L, len(taps))))
    ghat[:, 0] += 1.0
    m = PixelModel(L, 2, "per_level", taps, ghat, np.exp(1j * TWO_PI * np.arange(L) / L))
    phi = torch.tensor(np.kron(lm, np.ones((2, 2))) * TWO_PI / L, dtype=torch.float64)
    c = pixel_fourier_coefficients(m.apply(phi, periodic=True), 5, 6).numpy()
    assert np.abs(m.orders(lm, 5, 6) - c).max() < 1e-12


def _small_system(device, dtype="complex128", pitch=2.0):
    cfg = OpticsConfig(P=16, K=2, pitch_wl=pitch, levels=L, oversample=2, pad_factor=2, d_rel=0.5, dtype=dtype)
    g = torch.Generator().manual_seed(0)
    return OpticalSystem(cfg, 9, 9, device=device, generator=g)


@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
def test_identity_plate_fn_reproduces_scalar_system(device, dtype):
    """plate_fn with the identity model (tau_l = exp(i l Delta), no coupling) and with the slab-tau model of
    fused silica (exactly TEA for relief etched into the substrate) reproduce the scalar system: the
    identity model returns exp(i phi) bit for bit, so the effective matrices are identical; the tau model
    goes through a table look-up, equal to 1e-12 (complex128) / 1e-5 (complex64 table rounding)."""
    system = _small_system(device, dtype)
    C0 = system.effective_matrix(complex=True)
    C1 = system.effective_matrix(DeviceDraw(plate_fn=PixelModel.identity(L).plate_fn()), complex=True)
    assert torch.equal(C0, C1)
    tau_fn = make_plate_fn(2.0, L, "fused_silica", model="tau")
    C2 = system.effective_matrix(DeviceDraw(plate_fn=tau_fn), complex=True)
    tol = 1e-12 if dtype == "complex128" else 1e-5
    assert (C2 - C0).abs().max().item() / C0.abs().max().item() < tol


def test_plate_fn_handles_noisy_and_continuous_phases(device):
    """Off-level phases (etch noise, wavelength drift) are interpolated: the identity model stays exp(i phi)
    exactly, and a kernel model with a pure zero tap equals tau interpolation (continuous in phi)."""
    system = _small_system(device)
    noise = 0.07 * torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    d0 = DeviceDraw(phase_noise=noise)
    C0 = system.effective_matrix(d0, complex=True)
    C1 = system.effective_matrix(DeviceDraw(phase_noise=noise, plate_fn=PixelModel.identity(L).plate_fn()),
                                 complex=True)
    assert torch.equal(C0, C1)
    phi = torch.linspace(0, TWO_PI * 0.999, 101, dtype=torch.float64)[None, :]
    tau = np.exp(1j * TWO_PI * np.arange(L) / L) * (1 + 0.05 * np.cos(np.arange(L)))
    t = PixelModel.from_tau(tau).apply(phi)
    assert torch.all(torch.isfinite(t.real))
    assert (t[0, 1:] - t[0, :-1]).abs().max().item() < 0.1                # no jumps between levels


def test_multislice_uniform_exact_and_thin_limit():
    """Multislice through the staircase: a uniform level gives exactly the TEA phase (a plane wave does not
    diffract; 1e-12), and for a random map the model converges to TEA as the relief gets thin. A very high
    index shrinks the relief (H = 15 / (16 (n - 1)) lambda): measured deviation 6.9e-4 at n = 101
    (H = 0.0094 lambda) and 7.0e-6 at n = 1001 (H = 0.0009 lambda), i.e. O(H^2) (the first-order term of a
    thin phase screen's diffraction is a pure phase that cancels against TEA's). Bounds: 2e-3, and at least
    a 20x decrease for a 10x thinner relief (O(H^2) predicts 100x)."""
    for lvl in (0, 3, 15):
        ms = MultisliceModel(1.0, L, "fused_silica", os=2)
        u, _, _ = ms.cell_field(np.full((3, 3), lvl))
        assert (u - complex(np.exp(1j * lvl * TWO_PI / L))).abs().max().item() < 1e-12
    rng = np.random.default_rng(2)
    lm = rng.integers(0, L, size=(8, 8))
    c = tea_orders(lm, L, 6, 6)
    dev = {}
    for n in (101.0, 1001.0):
        T = MultisliceModel(1.0, L, n, os=2).orders(lm, 6, 6)
        dev[n] = np.linalg.norm(T - c) / np.linalg.norm(c)
    assert dev[101.0] < 2e-3
    assert dev[1001.0] < dev[101.0] / 20.0


def test_multislice_tiling_and_thin_limit(device, monkeypatch):
    """System-grid application of the multislice model.

    (a) With the propagation switched off (phase screens only) the tiled, upsampled, box-averaged result is
    exactly exp(i phi) on the plate (the box average of the thin-element field), 1e-12 in complex128: the
    model reduces to the scalar plate and differs from it only by the propagation inside the relief.
    (b) Tile size does not matter in the system band (default halo 8 lambda, pitch 4 lambda): measured in-band
    difference between 12- and 64-sample tiles 1.8e-4; bound 1e-2.
    """
    import owc.rigorous.plate_model as pm

    rng = np.random.default_rng(0)
    lv = torch.tensor(rng.integers(0, L, size=(24, 24)))
    phi = (lv.repeat_interleave(2, 0).repeat_interleave(2, 1).to(torch.float64) * TWO_PI / L).to(device)
    ms = MultisliceModel(4.0, L, "fused_silica", os=2, dx_wl=1 / 8)
    tA = ms.apply(phi, tile=12)
    tB = ms.apply(phi, tile=64)
    FA, FB = torch.fft.fft2(tA), torch.fft.fft2(tB)
    f = torch.fft.fftfreq(48, d=2.0, device=device)                     # system sample spacing 2 lambda
    band = (f[:, None].abs() <= 0.24) & (f[None, :].abs() <= 0.24)
    rel = ((FA - FB)[band].abs().norm() / FB[band].abs().norm()).item()
    assert rel < 1e-2, rel
    assert torch.isfinite(tA.real).all()
    s = slice_thickness(L, "fused_silica")

    def screens_only(level, start, dx_wl, levels, material="fused_silica"):
        u = start
        for m in range(1, levels):
            dn = torch.where(level >= m, torch.tensor(0.4507, dtype=torch.float64, device=level.device),
                             torch.tensor(0.0, dtype=torch.float64, device=level.device)).to(torch.complex128)
            u = u * torch.exp(1j * TWO_PI * s * dn).to(u.dtype)
        return u

    monkeypatch.setattr(pm, "multislice", screens_only)
    t0 = ms.apply(phi, tile=12)
    assert (t0 - torch.exp(1j * phi)).abs().max().item() < 1e-12


def test_multislice_beats_tea_against_converged_rcwa():
    """Physics regression: for 16-level fused-silica relief (2.1 lambda deep) at pitch 2 lambda, converged
    1-D RCWA (M = 48) deviates from TEA by ~20 % in band even at the best reference plane, and the
    multislice model removes most of it (measured D_TEA 0.188, D_ms 0.049). Asserted: D_TEA > 0.1 and
    D_ms < D_TEA / 2."""
    rng = np.random.default_rng(7)
    samples = []
    for i in range(2):
        seq = rng.integers(0, L, size=16)
        res = solve_grating_1d(seq, 2.0, L, "fused_silica", orders=48, method="eig", device="cpu")
        samples += samples_from_result(res, 0.447, tag=f"g{i}", group=f"g{i}")
    z, info = best_reference_plane(samples)
    ms = MultisliceModel(2.0, L, "fused_silica", os=2)
    d_ms = pooled_error([ms.orders(s.level_map, s.My, s.Mx) for s in samples], samples, 0.0)
    assert info["D_at_best"] > 0.1
    assert d_ms < 0.5 * info["D_at_best"]


def test_rigorous_draw_thick_plate_geometry(device):
    """rigorous_draw: a thick (multislice) plate shortens the interior gaps by the relief height H and the end
    gaps by H - z and z (so plate-plane spacing is preserved); thin models keep the gaps; transmissions are
    computed once per plate and reused across draws sharing a cache (and recomputed if a plate changes)."""
    from owc.rigorous.plate_model import relief_height_wl, rigorous_draw

    system = _small_system(device, pitch=2.0)
    ms = MultisliceModel(2.0, L, "fused_silica", os=2, dx_wl=1 / 8)
    H = relief_height_wl(L, "fused_silica")
    assert abs(H - 15 / (16 * 0.4507)) < 1e-12
    lam = system.cfg.wavelength
    g = np.asarray(system.stack.gaps) / lam
    z = 0.7
    d = rigorous_draw(system, ms, z_cal_wl=z)
    expect = g.copy()
    expect[0] -= H - z
    expect[1:-1] -= H
    expect[-1] -= z
    assert np.allclose(d.gap_scale.numpy() * g, expect, rtol=0, atol=1e-9)
    assert rigorous_draw(system, PixelModel.identity(L)).gap_scale is None
    calls = []
    orig = ms.apply

    def counting(phi, pol="x", tile=None):
        calls.append(1)
        return orig(phi, pol=pol, tile=tile)

    ms.apply = counting
    cache: dict = {}
    C1 = system.effective_matrix(rigorous_draw(system, ms, z_cal_wl=0.0, cache=cache), complex=True)
    system.effective_matrix(rigorous_draw(system, ms, z_cal_wl=H, cache=cache), complex=True)
    assert len(calls) == system.stack.K                                  # one application per plate
    with torch.no_grad():
        system.stack.phases[0] += 1.0                                    # change plate 0 -> recompute it only
    C3 = system.effective_matrix(rigorous_draw(system, ms, z_cal_wl=0.0, cache=cache), complex=True)
    assert len(calls) == system.stack.K + 1
    assert not torch.allclose(C1, C3)


def test_rigorous_draw_straight_through_gradient(device):
    """ste=True: the forward value is the multislice field, the phase gradient is the thin-element one, so a
    compiler can train through the rigorous plate model. Checked: outputs identical to ste=False, and the
    phase gradient equals the gradient of the plain scalar system whose plates are replaced by the frozen
    multislice correction (exp(i phi) + const), to round-off (1e-10 relative)."""
    from owc.rigorous.plate_model import rigorous_draw

    system = _small_system(device, pitch=2.0)
    ms = MultisliceModel(2.0, L, "fused_silica", os=2, dx_wl=1 / 8)
    z = torch.randn(4, system.N_lift, generator=torch.Generator().manual_seed(3), dtype=torch.float64).to(device)
    cache: dict = {}
    y_plain = system(z, rigorous_draw(system, ms, cache=cache))
    d = rigorous_draw(system, ms, cache=cache, ste=True)
    y = system(z, d)
    assert torch.allclose(y, y_plain, rtol=0, atol=1e-12)
    (g,) = torch.autograd.grad(y.square().sum(), system.stack.phases)
    assert torch.isfinite(g).all() and g.abs().max() > 0
    # reference: frozen correction c_k = t_ms - exp(i phi) added to a differentiable exp(i phi)
    corr = {k: v[1] - torch.exp(1j * v[0]) for (si, k), v in cache.items()}

    def frozen(k, phi):
        return torch.complex(torch.cos(phi), torch.sin(phi)) + corr[k]

    from owc.system import DeviceDraw as DD
    y2 = system(z, DD(plate_fn=frozen, gap_scale=d.gap_scale))
    (g2,) = torch.autograd.grad(y2.square().sum(), system.stack.phases)
    assert ((g - g2).abs().max() / g2.abs().max()).item() < 1e-10


def test_kernel_fit_recovers_known_kernel():
    """Least-squares fit on synthetic 'RCWA' data generated by a known symmetric kernel recovers it (the
    design matrix and sum rule are right): residual and kernel error at round-off (1e-8 bound)."""
    from owc.rigorous.plate_model import OrderSample, band_mask
    rng = np.random.default_rng(4)
    taps = make_taps(2)
    k_true = np.zeros(len(taps), dtype=np.complex128)
    for i, (a, b) in enumerate(taps):
        k_true[i] = (0.05 - 0.02j) * np.exp(-(a * a + 2 * b * b) / 3.0)
    k_true[0] += 1.0 - k_true.sum()
    truth = PixelModel(L, 2, "kernel", taps, np.tile(k_true, (L, 1)), np.exp(1j * TWO_PI * np.arange(L) / L))
    truth.ghat = truth.ghat * 1.0                                       # tau = TEA -> ghat = k for every level
    samples = []
    for i in range(3):
        lm = rng.integers(0, L, size=(6, 6))
        amp = truth.orders(lm, 5, 5)
        f = np.arange(-5, 6) / 6.0
        samples.append(OrderSample(lm, amp, np.ones_like(amp), 1.0, band_mask(f, f, 1.0, None) | True, 1.0, L,
                                   tag=f"s{i}", group=f"s{i}"))
    m = fit_pixel_model(samples, L, "fused_silica", os=2, radius=2, kind="kernel", ridge=0.0)
    assert m.info["train_D"] < 1e-8
    assert np.abs(m.kernel().ravel() - truth.kernel().ravel()).max() < 1e-8


# ------------------------------------------------------------------------------------------------
# pipeline smoke test
# ------------------------------------------------------------------------------------------------

def test_load_run_rebuilds_compiled_system(tmp_path):
    """--runs path: a run directory in the DESIGN.md section 5 layout (config.yaml, phases.npy, metrics.json,
    C_opt.npy) is found and rebuilt with the same plates (effective matrix equal to C_opt to 1e-12) and the
    run's INT4 threshold."""
    import json as _json

    from owc.config import MatrixSpec, OpticsConfig as OC, RunConfig, to_dict
    from owc.rigorous.pitch_check import find_runs, load_run
    from owc.runner import dump_yaml

    optics = OC(P=16, K=2, pitch_wl=2.0, levels=L, oversample=2, pad_factor=2, d_rel=0.5, dtype="complex128")
    cfg = RunConfig(matrix=MatrixSpec(source="synthetic", kind="gaussian", m=9, n=9, seed=1), optics=optics)
    cfg.compile.objective = "matrix"
    run = tmp_path / "pitch" / "abc123"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(dump_yaml(to_dict(cfg)))
    g = torch.Generator().manual_seed(5)
    system = OpticalSystem(optics, 9, 9, generator=g)
    phases = system.stack.phases.detach().numpy().astype(np.float32)
    np.save(run / "phases.npy", phases)
    with torch.no_grad():
        system.stack.phases.copy_(torch.from_numpy(phases).to(torch.float64))
    C = system.effective_matrix(complex=True)
    np.save(run / "C_opt.npy", C.numpy())
    (run / "metrics.json").write_text(_json.dumps({"metric": "fro", "int4_rtn_fro": 0.0812, "err": 0.05}))
    found = find_runs([tmp_path / "pitch"])
    assert found == [run]
    src = load_run(run, torch.device("cpu"), log=lambda s: None)
    assert src.kind == "run" and src.pitch_wl == 2.0 and src.metric == "fro"
    assert src.threshold == pytest.approx(0.0812)
    assert src.info["C_opt_rel_diff"] < 1e-12
    assert torch.equal(src.system.stack.phases.detach().float(), torch.from_numpy(phases))


def test_pitch_check_pipeline_smoke(tmp_path, device):
    """check_pitch on random plates with tiny settings runs end to end and writes the report: RCWA cell,
    convergence, 1-D grating, models, injection (no G1 verdict for random plates)."""
    from owc.rigorous.pitch_check import Settings, check_pitch, random_source, write_report
    st = Settings(pitches=(2.0,), n_plates=1, cells_per_plate=1, cell_px=2, orders=4, conv_extra=1,
                  n_gratings=1, grating_px=4, z_grid=2, P=12, K=2, random_ok=True)
    src = random_source(2.0, st, device)
    out = check_pitch(src, st, log=lambda s: None)
    inj = out["injection"]
    assert inj["meets_g1"] is None and inj["err_ms"] is None
    assert 0.0 <= inj["delta_W_ms"] < 2.0
    assert out["energy_error_max"] < 1e-6
    for k in ("D_tea_face", "D_tea_best", "D_kernel_cv", "D_ms", "D_tea_1d_TE", "D_ms_1d_TM"):
        assert math.isfinite(out[k]), k
    md = tmp_path / "rigorous_pitch.md"
    write_report([out], st, md, {"date": "test", "seconds": 1.0})
    text = md.read_text()
    assert "Random-phase plates" in text and md.with_suffix(".json").exists()
    assert "Other runs of this check" not in text
    md2 = tmp_path / "rigorous_pitch_variant.md"                       # a second report lists the first
    write_report([out], st, md2, {"date": "test", "seconds": 1.0})
    assert "Other runs of this check" in md2.read_text() and "`rigorous_pitch.md`" in md2.read_text()
    from owc.rigorous.pitch_check import main
    md.unlink()
    assert main(["--rerender", str(md.with_suffix(".json"))]) == 0      # markdown rebuilt from the JSON alone
    assert "Random-phase plates" in md.read_text()
