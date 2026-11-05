"""Bench-mode emulation (owc/bench.py): geometry, SLM model, flicker, DMD, camera homodyne, G4 evaluation.

Test systems are small (P = 16, n = 64) glass designs at a 4 lambda pitch. ``mini_bench`` uses a 4 lambda SLM
pitch, so the bench twin has exactly the glass geometry and the only differences are the bench parts.
Targets are built from the system's own effective matrix (an exactly realisable target, error 0) or from it
plus noise (a known glass error of ~0.2), so every tolerance below is set by the measured noise floor of
the emulation.
"""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from scipy.special import j0

from owc.config import BenchConfig, OpticsConfig
from owc.bench import (BenchModel, bench_geometry, bench_noise_draw, bench_optics, bench_outputs, bench_system,
                       camera_detect, dmd_patterns, dmd_quantize, evaluate_bench, flicker_factor,
                       fringe_transmission, homodyne_estimate, homodyne_frames, phase_steps, readout_factor,
                       slm_max_plate)
from owc.system import TWO_PI, OpticalSystem, gaussian_blur2d

WL = 940e-9
C128 = torch.complex128
F64 = torch.float64

# every bench imperfection off; camera noise negligible (1e10 photons per region, 1e15 e- full well,
# 48-bit ADC: LSB = 3.6 e- against a reference shot noise of ~2e7 e- per pixel)
IDEAL = dict(slm_lut_error=0.0, slm_fill=1.0, slm_crosstalk_px=0.0, flicker_rad=0.0, dmd_group=64,
             photons=1e10, cam_full_well_e=1e15, cam_bits=48, cam_read_e=0.0)
REAL_CAMERA = dict(photons=1000.0, cam_full_well_e=1e4, cam_bits=12, cam_read_e=2.5)


def mini_bench(**kw) -> BenchConfig:
    """Bench whose SLM pitch (4 lambda) equals the test systems' glass pitch; 64 x 32 SLM fits K = 2, P = 16."""
    base = dict(wavelength=WL, slm_pitch=4.0 * WL, slm_pixels=[64, 32])
    base.update(kw)
    return BenchConfig(**base)


def _system(device="cpu", encoding="signed", P=16, N=16, M=16, K=2, levels=16, dtype="complex64", seed=0,
            **kw) -> OpticalSystem:
    cfg = OpticsConfig(P=P, K=K, levels=levels, pitch_wl=4.0, d_rel=0.5, encoding=encoding, dtype=dtype,
                       wavelength=WL, **kw)
    return OpticalSystem(cfg, N, M, device=device, generator=torch.Generator().manual_seed(seed))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().to(C128 if a.is_complex() or b.is_complex() else F64), b.detach()
    return ((a - b.to(a)).abs().norm() / b.to(a).abs().norm()).item()


def _x(n, N, seed=1, device="cpu") -> torch.Tensor:
    return torch.randn(n, N, generator=torch.Generator().manual_seed(seed), dtype=F64).to(device)


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------

def test_bench_optics_maps_geometry():
    glass = OpticsConfig(P=256, K=4, pitch_wl=4.0, levels=16, d_rel=[0.5, 1.0, 1.0, 1.0, 2.0], dK_rel=1.5,
                         encoding="pair", pair_layout="split", in_arrangement="hex", in_fill=0.6, out_fill=0.4,
                         ref_phase=0.3, dtype="complex64")
    before = dataclasses.asdict(glass)
    for wl in (940e-9, 1064e-9):
        bench = BenchConfig(wavelength=wl)                      # 8 um pitch, 1920 x 1080, 8 bit
        b = bench_optics(glass, bench)
        assert b.wavelength == wl and b.levels == 256
        assert b.pitch_wl == pytest.approx(8e-6 / wl, rel=1e-15) and b.pitch == pytest.approx(8e-6, rel=1e-15)
        for f in ("P", "K", "d_rel", "d0_rel", "dK_rel", "oversample", "pad_factor", "band_limit", "aperture",
                  "encoding", "pair_layout", "in_arrangement", "out_arrangement", "in_fill", "out_fill",
                  "ref_phase", "dtype"):
            assert getattr(b, f) == getattr(glass, f), f
        assert (b.n, b.plate_samples, b.plate_offset) == (glass.n, glass.plate_samples, glass.plate_offset)
        # gaps keep their value in d_unit = P pitch^2 / lambda (the Fresnel geometry), metres scale with it
        rel_g = [g / glass.d_unit for g in glass.gaps()]
        rel_b = [g / b.d_unit for g in b.gaps()]
        assert rel_b == pytest.approx(rel_g, rel=1e-14)
        k = (b.pitch ** 2 / b.wavelength) / (glass.pitch ** 2 / glass.wavelength)
        assert [gb / gg for gb, gg in zip(b.gaps(), glass.gaps())] == pytest.approx([k] * 5, rel=1e-14)
    assert dataclasses.asdict(glass) == before                     # the glass config is not modified

    geo = bench_geometry(bench_optics(OpticsConfig(P=576, K=2), BenchConfig()), BenchConfig())
    assert geo["max_P"] == 960 and geo["regions"] == 2 and geo["slm_levels"] == 256 and geo["dmd_levels"] == 17
    assert geo["region_mm"] == pytest.approx(576 * 8e-3)          # 4.6 mm SLM regions
    assert geo["d_unit_mm"] == pytest.approx(576 * 8e-6 ** 2 / 940e-9 * 1e3)   # 39.2 mm per d_unit
    assert len(geo["gaps_mm"]) == 3 and geo["slm_long_axis_used"] == pytest.approx(1152 / 1920)
    json.dumps(geo)


def test_slm_fit_check():
    bench = BenchConfig()                                           # 1920 x 1080 pixels
    assert [slm_max_plate(k, bench) for k in (1, 2, 3, 4, 8)] == [1080, 960, 640, 480, 240]
    portrait = BenchConfig(slm_pixels=[1080, 1920])                 # the long axis is used either way
    assert [slm_max_plate(k, portrait) for k in (1, 2, 3, 4, 8)] == [1080, 960, 640, 480, 240]
    bench_optics(OpticsConfig(P=576, K=2), bench)                   # configs/bench_mode.yaml q576_K2
    bench_optics(OpticsConfig(P=256, K=4), bench)                   # configs/bench_mode.yaml blk256_K4
    bench_optics(OpticsConfig(P=640, K=3), bench)
    for P, K, pmax in ((576, 4, 480), (641, 3, 640), (1081, 1, 1080), (961, 2, 960)):
        with pytest.raises(ValueError, match=f"max P = {pmax} for K = {K}"):
            bench_optics(OpticsConfig(P=P, K=K), bench)
    # bench_system counts the plates of every stack: K = 3 regions of 16 px need 48 > 40 pixels
    with pytest.raises(ValueError, match="max P = 13"):
        bench_system(_system(K=3), mini_bench(slm_pixels=[40, 20]))
    bench_system(_system(K=2), mini_bench(slm_pixels=[40, 20]))
    with pytest.raises(ValueError, match="dmd_sign"):
        bench_optics(OpticsConfig(P=16, K=2), BenchConfig(dmd_sign="mirror"))


def test_bench_system_transfers_design(device):
    sysm = _system(device, P=8, N=5, M=4, levels=16, dtype="complex128")
    twin = bench_system(sysm, mini_bench())                         # same pitch and wavelength as the glass
    assert twin is not sysm and twin.stack is not sysm.stack and twin.stack.prop is not sysm.stack.prop
    assert twin.cfg.levels == 256 and twin.stack.levels == 256 and twin.stack.cfg is twin.cfg
    assert twin.encoder.cfg is twin.cfg and twin.detector.cfg is twin.cfg
    assert sysm.cfg.levels == 16 and sysm.stack.levels == 16       # the glass system is untouched
    # the 16-level design lands exactly on 8-bit gray levels 16 l
    assert torch.equal(twin.stack.quantized_levels().long(), 16 * sysm.stack.quantized_levels().long())
    # identical geometry and identical plate phases -> identical complex effective matrix
    Cg, Ct = sysm.effective_matrix(complex=True), twin.effective_matrix(complex=True)
    assert (Ct - Cg).abs().max().item() < 1e-12
    # a real bench pitch (8 um at 940 nm = 8.51 lambda): gaps keep their d_unit value, propagator rebuilt
    twin2 = bench_system(sysm, BenchConfig(slm_pixels=[64, 32]))
    assert [g / twin2.cfg.d_unit for g in twin2.stack.gaps] == pytest.approx(
        [g / sysm.cfg.d_unit for g in sysm.stack.gaps], rel=1e-14)
    assert twin2.stack.prop.dx == pytest.approx(8e-6 / sysm.cfg.oversample)
    assert twin2.stack.prop.wavelength == WL and twin2.stack.prop.device == sysm.stack.phases.device


@pytest.mark.parametrize("arch,params", [("B", {"K1": 1, "K2": 1}), ("D", {"K": 2})])
def test_bench_twin_of_other_architectures(arch, params, device):
    """bench_system only touches PlateStacks and OpticsConfig attributes, so it serves every architecture of the
    DESIGN section 4 protocol: B (two stacks around a Sigma amplitude mask) and D (lenses as unitary DFTs, focal
    length from cfg). At the glass geometry the twin's complex matrix equals the glass one exactly and the ideal
    bench reproduces the glass error; at 8 um the gaps keep their d_unit values and the total plate count is
    checked against the SLM."""
    archs = pytest.importorskip("owc.archs")
    cfg = OpticsConfig(P=16, K=2, levels=16, pitch_wl=4.0, d_rel=0.5, wavelength=WL)
    W = _x(8, 8, seed=2)
    sysm = archs.build_system(arch, cfg, 8, 8, W=W.float(), arch_params=params, device=device,
                              generator=torch.Generator().manual_seed(0))
    twin = bench_system(sysm, mini_bench(**IDEAL))
    assert torch.equal(twin.effective_matrix(complex=True), sysm.effective_matrix(complex=True))
    X = _x(64, 8, device=device)
    res = evaluate_bench(sysm, W, X, mini_bench(**IDEAL), draws=1)
    assert res["act_err"]["median"] == pytest.approx(res["glass"]["act_err"], rel=0.01)
    twin8 = bench_system(sysm, BenchConfig(slm_pixels=[64, 32]))
    for sg, sb in zip(sysm.plate_stacks(), twin8.plate_stacks()):
        assert [g / twin8.cfg.d_unit for g in sb.gaps] == pytest.approx([g / sysm.cfg.d_unit for g in sg.gaps])
    n_plates = sum(s.K for s in sysm.plate_stacks())                  # long SLM axis one pixel too short
    with pytest.raises(ValueError, match="do not fit"):
        bench_system(sysm, mini_bench(slm_pixels=[16 * n_plates - 1, 16]))
    bench_system(sysm, mini_bench(slm_pixels=[16 * n_plates, 16]))


def test_paraxial_scale_invariance():
    """In d_unit the paraxial kernel phase pi d_rel P (q os/n)^2 is pitch-free, so the same plates give the same
    paraxial system at any pitch. The exact kernel adds -(pi/4) d_rel P (lambda/pitch)^2 (q os/n)^4, so the
    glass(p) vs bench(2p) difference must fall as (lambda/pitch)^2: a ratio of 4 per doubling of p, approached
    from above because the next term is O((lambda/pitch)^4). Measured: 4.10, 4.03 (P = 8, d_rel = 0.5)."""
    diffs = []
    for p in (5.0, 10.0, 20.0):
        cfg = OpticsConfig(P=8, K=2, levels=16, pitch_wl=p, d_rel=0.5, dtype="complex128")
        sysm = OpticalSystem(cfg, 4, 4, generator=torch.Generator().manual_seed(0))
        twin = bench_system(sysm, BenchConfig(wavelength=WL, slm_pitch=2 * p * WL, slm_pixels=[64, 64]))
        diffs.append(_rel(twin.effective_matrix(complex=True), sysm.effective_matrix(complex=True)))
    assert diffs[-1] < 2e-3                                          # measured 1.4e-3
    for a, b in zip(diffs, diffs[1:]):
        assert 3.6 < a / b < 4.4, diffs


# ------------------------------------------------------------------------------------------------
# SLM model (plate_fn)
# ------------------------------------------------------------------------------------------------

def test_plate_fn_components_are_exact():
    gen = torch.Generator().manual_seed(0)
    phi = torch.rand(32, 32, generator=gen, dtype=F64) * TWO_PI
    exp_i = lambda p: torch.complex(torch.cos(p), torch.sin(p))     # noqa: E731

    ideal = BenchModel(mini_bench(**IDEAL), oversample=2, n_plates=2, generator=torch.Generator().manual_seed(1))
    assert torch.equal(ideal.plate_fn(0, phi), exp_i(phi))
    fill = BenchModel(mini_bench(**{**IDEAL, "slm_fill": 0.93}), 2, 2, torch.Generator().manual_seed(1),
                      gap_phase=0.4)
    expect = 0.93 * exp_i(phi) + 0.07 * complex(math.cos(0.4), math.sin(0.4))
    assert (fill.plate_fn(1, phi) - expect).abs().max().item() < 1e-15
    xt = BenchModel(mini_bench(**{**IDEAL, "slm_crosstalk_px": 0.3}), 2, 2, torch.Generator().manual_seed(1))
    assert torch.equal(xt.plate_fn(0, phi), fringe_transmission(phi, 0.6))      # sigma = 0.3 px * os samples
    lut = BenchModel(mini_bench(**{**IDEAL, "slm_lut_error": 0.05}), 2, 2, torch.Generator().manual_seed(1))
    assert (lut.plate_fn(0, phi) - exp_i(phi + lut.lut_error(phi))).abs().max().item() < 1e-15
    # all at once, in the documented order: LUT -> fringing -> fill
    allm = BenchModel(mini_bench(slm_fill=0.93, slm_lut_error=0.05, slm_crosstalk_px=0.3), 2, 2,
                      torch.Generator().manual_seed(1))
    ref = 0.93 * fringe_transmission(phi + allm.lut_error(phi), 0.6) + 0.07
    assert (allm.plate_fn(0, phi) - ref).abs().max().item() < 1e-15
    # differentiable in the commanded phase (bench-aware training)
    p = phi[:6, :6].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda q: allm.plate_fn(0, q), (p,))


def test_fringe_transmission_matches_analytic_step():
    """A phase step phi_A -> phi_B at a sample boundary, smoothed by the fringe: phi(x) = phi_A + (phi_B - phi_A)
    Phi((x - x_b)/sigma) (Phi = normal CDF). Reference: box average of exp(i phi(x)) over each field sample with
    4000 midpoints (its own error ~(1/(4000 sigma))^2 < 1e-6). The model is exact up to its Q x Q midpoint
    rule, so the default Q (>= 8 and >= 2.4/sigma) stays below 6e-3 (measured max 5.5e-3, at the 2 pi -> 0.1
    flyback with sigma = 0.3 samples, where the effect itself is 0.31) and the error falls as 1/Q^2 (16x from
    Q = 16 to 64). A point-sampled Gaussian on the field grid misses the same boundary samples by > 0.3."""
    from scipy.special import ndtr

    W, xb = 40, 20
    x = (np.arange(W * 4000) + 0.5) / 4000

    def reference(pa, pb, sig):
        prof = pa + (pb - pa) * ndtr((x - xb) / sig)
        return torch.as_tensor(np.exp(1j * prof).reshape(W, 4000).mean(1))

    for pa, pb in ((0.5, 2.0), (TWO_PI - 0.1, 0.1)):
        phi = torch.full((6, W), pa, dtype=F64)
        phi[:, xb:] = pb
        for sig in (0.1, 0.3, 0.6, 1.0, 2.0):
            ref = reference(pa, pb, sig)
            assert (fringe_transmission(phi, sig) - ref).abs().max().item() < 6e-3, (pa, sig)
            if sig == 0.6:
                e16, e64 = ((fringe_transmission(phi, sig, q)[3] - ref).abs().max().item() for q in (16, 64))
                assert 12 < e16 / e64 < 20
        if pb < pa:   # flyback: the fringe sweeps through all phases, the boundary samples lose amplitude
            ref = reference(pa, pb, 0.6)                                          # default: 0.3 px at os = 2
            assert fringe_transmission(phi, 0.6).abs().min().item() == pytest.approx(ref.abs().min().item(), abs=4e-3)
            assert ref.abs().min().item() == pytest.approx(0.7001, abs=1e-3)
            point = torch.polar(torch.ones_like(phi), gaussian_blur2d(phi, 0.6))   # point-sampled field-grid blur
            assert (point[3] - ref).abs().max().item() > 0.3
    const = torch.full((8, 8), 1.234, dtype=F64)
    assert (fringe_transmission(const, 0.6) - torch.polar(torch.ones_like(const), const)).abs().max() < 1e-14
    assert torch.equal(fringe_transmission(phi, 0.0), torch.polar(torch.ones_like(phi), phi))


def test_lut_error_curve():
    b = mini_bench(slm_lut_error=0.05)
    m = BenchModel(b, 2, 2, torch.Generator().manual_seed(4), lut_order=4)
    tab = m.lut_table()
    assert tab.shape == (256,)
    assert abs(tab.mean().item()) < 1e-15                             # constant offset removed (global phase)
    assert tab.pow(2).mean().sqrt().item() == pytest.approx(0.05, rel=1e-12)
    g = np.arange(256, dtype=np.float64)
    resid = tab.numpy() - np.polyval(np.polyfit(g, tab.numpy(), 4), g)
    assert np.abs(resid).max() < 1e-12                                # a smooth order-4 polynomial in gray level
    # the curve is evaluated at the commanded gray-level phases the twin's 8-bit quantiser produces
    assert torch.equal(m.lut_error(TWO_PI * torch.arange(256, dtype=F64) / 256), tab)
    same = BenchModel(b, 2, 2, torch.Generator().manual_seed(4), lut_order=4)
    other = BenchModel(b, 2, 2, torch.Generator().manual_seed(5), lut_order=4)
    assert torch.equal(same.lut_table(), tab) and not torch.allclose(other.lut_table(), tab)
    assert not BenchModel(mini_bench(slm_lut_error=0.0), 2, 2).lut_on
    assert not BenchModel(b, 2, 2, lut_order=0).lut_on


# ------------------------------------------------------------------------------------------------
# flicker
# ------------------------------------------------------------------------------------------------

def test_flicker_factor_matches_exposure_average():
    th = torch.rand(64, generator=torch.Generator().manual_seed(2), dtype=F64) * TWO_PI
    x, w = np.polynomial.legendre.leggauss(200)
    for A, Om in ((0.1, TWO_PI * 120 * 1e-3), (0.4, 2.0), (1.5, 7.0), (0.2, 0.0)):
        F = flicker_factor(A, Om, th)
        if Om == 0.0:
            ref = torch.polar(torch.ones_like(th), A * torch.sin(th))
        else:   # brute-force Gauss-Legendre average of exp(i A sin x) over [Theta, Theta + Omega]
            t = th[:, None] + Om * torch.as_tensor((x + 1) / 2)
            ref = (torch.as_tensor(w / 2) * torch.polar(torch.ones_like(t), A * torch.sin(t))).sum(-1)
        assert (F - ref).abs().max().item() < 1e-12, (A, Om)
        assert F.abs().max().item() <= 1.0 + 1e-15
        # uniform frame phase: the mean phasor is J_0(A), whatever the exposure (2048 equispaced Theta average
        # the trigonometric series exactly)
        grid = TWO_PI * torch.arange(2048, dtype=F64) / 2048
        assert abs(flicker_factor(A, Om, grid).mean().item() - j0(A)) < 1e-13


def test_flicker_readout_factor_is_exact():
    """Noise-free frames with flicker phasors F_m give y = Re(c G), G = readout_factor(F), for N = 2, 3, 4."""
    g = torch.Generator().manual_seed(3)
    u = torch.randn(5, 3, 7, generator=g, dtype=C128)
    r = torch.randn(3, 7, generator=g, dtype=C128)
    c = (u * r.conj()).sum(-1)
    for N in (2, 3, 4):
        th = phase_steps(N)
        F = flicker_factor(0.3, 0.75, torch.rand(5, N, generator=g, dtype=F64) * TWO_PI)
        y, _ = homodyne_estimate(homodyne_frames(u, r, 2.5, th, F), 2.5, th)
        G = readout_factor(F, th)
        assert (y - (c * G[:, None]).real).abs().max().item() < 1e-12 * c.abs().max().item(), N
    # the expected readout gain under flicker is J_0(A) for every N
    m = BenchModel(mini_bench(flicker_rad=0.05), 2, 3, torch.Generator().manual_seed(0))
    assert m.flicker_amplitude == pytest.approx(0.15) and m.mean_readout_factor == pytest.approx(j0(0.15))
    mi = BenchModel(mini_bench(flicker_rad=0.05), 2, 3, torch.Generator().manual_seed(0), flicker_common=False)
    assert 0.0 <= mi.flicker_amplitude <= 0.15                        # independent SLMs: |sum_k e^{i psi_k}| <= K


# ------------------------------------------------------------------------------------------------
# camera: phase stepping, noise, calibration
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("N", [2, 4])
def test_phase_stepping_recovers_re_c_exactly(N):
    """With the real detector's reference modes (ref_phase = 0.7), noise-free frames return Re(c_k) of the
    homodyne detector, and the 4-step estimator the full complex c_k. Tolerance: float64 rounding of sums of
    O(A_r^2) frames, ~1e-13 of |c|."""
    sysm = _system(P=8, N=4, M=4, dtype="complex128", ref_phase=0.7)
    det = sysm.detector
    g = torch.Generator().manual_seed(5)
    field = torch.randn(6, sysm.cfg.n, sysm.cfg.n, generator=g, dtype=C128)
    c_det = det(field, return_complex=True)
    M, S = det.region_weight.shape
    u = torch.index_select(field.reshape(6, -1), -1, det.region_index).view(6, M, S)
    r = det.region_weight.conj()
    th = phase_steps(N)
    for A in (0.05, 3.0, 1e3):                                        # weak to strong reference
        y, c = homodyne_estimate(homodyne_frames(u, r, A, th), A, th, det.region_valid)
        tol = 1e-12 * max(1.0, A) * c_det.abs().max().item()
        assert (y - c_det.real).abs().max().item() < tol, A
        if N == 4:
            assert (c - c_det).abs().max().item() < tol, A
        else:
            assert c is None


def test_camera_noise_matches_shot_noise_theory():
    """2-step homodyne: Var(y_k) = sum_p [lam_0 + lam_1 + 2 (sigma_read^2 + LSB^2/12)] / (4 A_r QE kappa)^2
    with sum_p (lam_0 + lam_1) = 2 QE kappa (P_k + A_r^2) (cross terms cancel, sum_p |r_p|^2 = 1), and
    E[y_k] = Re(c_k). 20000 readouts: the variance estimate has a relative std sqrt(2/20000) = 1 %, so 5 % is 5
    sigma; the mean is checked to 5 standard errors."""
    bench = mini_bench(photons=1000.0, cam_full_well_e=1e4, cam_bits=12, cam_read_e=2.5, cam_qe=0.3)
    sysm = _system(P=8, N=4, M=4, dtype="complex128")
    det = sysm.detector
    M, S = det.region_weight.shape
    g = torch.Generator().manual_seed(6)
    u0 = torch.randn(1, M, S, generator=g, dtype=C128)
    r = det.region_weight.conj()
    model = BenchModel(bench, 2, 2, torch.Generator().manual_seed(0))
    pk = u0.abs().square().sum(-1)[0]                                 # (M,) region powers
    cal = model.calibrate_camera(pk.mean().item(), 0.0, u0.abs().amax(dim=(0, 2)), r.abs().amax(-1))
    B = 20000
    y, _, nclip = model.readout(u0.expand(B, M, S), r, det.region_valid, cal, None, g, noise=True)
    assert nclip == 0
    qk = bench.cam_qe * cal.kappa
    lsb = bench.cam_full_well_e / (2 ** bench.cam_bits - 1)
    var = (2 * qk * (pk + cal.A_r ** 2) + 2 * S * (bench.cam_read_e ** 2 + lsb ** 2 / 12)) / (4 * cal.A_r * qk) ** 2
    c = (u0[0] * r.conj()).sum(-1)
    assert torch.all((y.mean(0) - c.real).abs() < 5 * (var / B).sqrt())
    assert torch.all((y.var(0) / var - 1).abs() < 0.05), (y.var(0) / var)
    # strong reference: the reference shot-noise limit 1 / (8 QE kappa), independent of A_r (within P_k / A_r^2)
    assert torch.allclose(var, torch.full_like(var, 1 / (8 * qk)), rtol=0.02)
    assert cal.peak_e == pytest.approx(bench.cam_full_well_e / 2, rel=1e-12)
    assert cal.kappa * cal.region_power == pytest.approx(bench.photons, rel=1e-12)


def test_camera_detect_clip_adc_and_large_counts(device):
    g = torch.Generator(device=device).manual_seed(0)
    lam = torch.tensor([0.0, 10.0, 3e4], dtype=F64, device=device)
    e, nclip = camera_detect(lam, 1e4, 0.0, 0, g)
    assert nclip == 1 and e[2].item() == 1e4 and e[0].item() == 0.0
    e, _ = camera_detect(torch.full((5000,), 7.3, dtype=F64, device=device), 15.0, 1.0, 4, g)
    assert set(torch.unique(e).tolist()) <= set(float(v) for v in range(16))   # 4-bit ADC over a 15 e- well
    # beyond the GPU Poisson sampler's 2**32 ceiling the Gaussian N(lam, lam) is used: mean and variance hold
    for big in (5e9, 5e12):
        e, _ = camera_detect(torch.full((200000,), big, dtype=F64, device=device), 1e15, 0.0, 0, g)
        assert abs(e.mean().item() / big - 1) < 1e-5                 # 5 sigma of the mean is 2.2e-5 / sqrt(big)
        assert abs(e.var().item() / big - 1) < 0.02                  # variance estimate: 0.3 % std


def test_camera_calibration_and_saturation():
    bench = mini_bench(photons=500.0, cam_full_well_e=2e4, cam_qe=0.5)
    m = BenchModel(bench, 2, 2)
    umax = torch.tensor([0.3, 0.5], dtype=F64)
    rab = torch.tensor([0.25, 0.2], dtype=F64)
    cal = m.calibrate_camera(2.0, 0.5, umax, rab)
    qk = 0.5 * cal.kappa
    assert cal.kappa == pytest.approx(250.0)
    assert (qk * (umax + cal.A_r * rab).square()).max().item() == pytest.approx(1e4, rel=1e-12)   # FW / 2
    assert cal.peak_e == pytest.approx(1e4, rel=1e-12)
    with pytest.raises(ValueError, match="half the full well"):
        BenchModel(mini_bench(photons=1e9, cam_full_well_e=2e4), 2, 2).calibrate_camera(2.0, 0.5, umax, rab)
    with pytest.raises(ValueError, match="no signal light"):
        m.calibrate_camera(0.0, 0.0, umax, rab)


# ------------------------------------------------------------------------------------------------
# DMD and sign handling
# ------------------------------------------------------------------------------------------------

def test_dmd_quantisation_levels_and_scaling():
    a = torch.linspace(0, 1, 10001, dtype=F64)
    for G in (1, 2, 4, 8):
        q = dmd_quantize(a, G)
        assert torch.unique(q).numel() == G * G + 1                   # binary mirror counts 0..G^2
        assert (q - a).abs().max().item() <= 0.5 / G ** 2 + 1e-15
    sig, pair = _system(P=16, N=16, M=4), _system(P=16, N=16, M=4, encoding="pair")
    x = _x(32, 16)
    x[3] = 0.0                                                        # an all-zero input vector stays dark
    p = dmd_patterns(x, sig, 4, "pair")                               # signed system: SLM pi step per macro-pixel
    assert p.levels == 17 and p.z.abs().max().item() == 1.0
    assert torch.equal(p.scale, x.abs().amax(-1)) and torch.all(p.bias == 0)
    assert torch.all(p.z[3] == 0) and p.scale[3] == 0
    assert (p.z * p.scale[:, None] - x).abs().max().item() <= (0.5 / 16) * p.scale.max().item() + 1e-15
    assert torch.all(torch.sign(p.z) * torch.sign(x) >= 0)            # the sign is never flipped
    b = dmd_patterns(x, sig, 4, "bias")                               # x + b, b = max|x| >= 0: no pi step needed
    assert torch.all(b.z >= 0) and torch.equal(b.bias, x.abs().amax(-1))
    assert (b.z * b.scale[:, None] - (x + b.bias[:, None])).abs().max().item() <= (0.5 / 16) * b.scale.max().item()
    pp = dmd_patterns(x, pair, 4, "pair")                             # dual rail: z = [relu x, relu -x] >= 0
    assert pp.z.shape == (32, 32) and torch.all(pp.z >= 0) and torch.equal(pp.scale, x.abs().amax(-1))
    pb = dmd_patterns(x, pair, 4, "bias")                             # bias on a pair design: A rails only
    assert torch.all(pb.z[:, 16:] == 0)
    with pytest.raises(ValueError):
        dmd_patterns(x, sig, 4, "mirror")


def test_sign_handling_on_known_matrix(device):
    """bench_outputs reproduces the known linear map of each DMD sign mode: signed design (pair -> Re(C) x via the
    SLM sign mask; bias -> Re(C)(x + b) - b Re(C) 1 = Re(C) x) and dual-rail design (pair -> Re(C) lift(x);
    bias -> Re(C)[:, :N] x, A rails only). Ideal bench with G = 1024 (DMD steps 1e-6 of the absmax) and 1e10
    photons per region: measured deviations ~1e-5, asserted < 2e-4. With a real camera (1000 photons/region),
    bias mode is noisier than pair mode (dynamic range spent on the bias): measured 2.2x, asserted > 1.5x."""
    X = _x(64, 16, device=device)
    for enc in ("signed", "pair"):
        twin = bench_system(_system(device, encoding=enc), mini_bench(**IDEAL))
        Wre = twin.effective_matrix(complex=True).real.to(F64)
        exact = {"pair": twin.lift(X) @ Wre.T, "bias": X @ Wre[:, :16].T}
        errs = {}
        for mode in ("pair", "bias"):
            for cam, tol in ((IDEAL, 2e-4), (REAL_CAMERA, None)):
                bench = mini_bench(**{**IDEAL, **cam, "dmd_group": 1024, "dmd_sign": mode})
                model = BenchModel.for_system(twin, bench, torch.Generator().manual_seed(0))
                Y, info = bench_outputs(twin, X, model, generator=torch.Generator().manual_seed(1))
                e = _rel(Y, exact[mode])
                assert info["dmd_sign"] == mode and info["clip_frac"] == 0.0
                if tol is not None:
                    assert e < tol, (enc, mode, e)
                else:
                    errs[mode] = e
        assert errs["bias"] > 1.5 * errs["pair"], (enc, errs)


# ------------------------------------------------------------------------------------------------
# G4 evaluation
# ------------------------------------------------------------------------------------------------

def test_ideal_bench_reproduces_glass_error(device):
    """All bench imperfections off + huge photon budget + 48-bit ADC: the bench error equals the glass error of
    the same system within 1 %. Justification: the twin's effective matrix is the glass one (identical
    geometry, phases exact on the 8-bit grid; test_bench_system_transfers_design), so the only differences are
    DMD quantisation (G = 64: steps of 1/4096 of each vector's absmax) and camera noise (1e10 photons/region),
    both ~1e-4 of the outputs (measured: bench/glass - 1 = 5e-5) and uncorrelated with the glass residual
    (e ~ 0.2): |e_bench/e_glass - 1| <= (sigma/e) |rho| + sigma^2/(2 e^2) ~ 1e-3 even for full correlation."""
    X = _x(128, 16, device=device)
    for enc in ("signed", "pair"):
        sysm = _system(device, encoding=enc)
        Wa = sysm.effective_matrix().to(F64)[:, :16]
        W = Wa + 0.25 * Wa.std() * _x(16, 16, seed=9, device=device)
        for mode, steps in (("pair", 2), ("bias", 2), ("pair", 4)):
            res = evaluate_bench(sysm, W, X, mini_bench(**IDEAL, dmd_sign=mode, phase_steps=steps), draws=2,
                                 generator=torch.Generator().manual_seed(0))
            same_view = enc == "signed" or mode == "pair"
            if same_view:
                # the ideal twin measures exactly what glass mode computes (complex64 effective matrices of
                # identical systems: equal to rounding)
                for key in ("matrix_err", "act_err"):
                    assert res["twin"][key] == pytest.approx(res["glass"][key], rel=1e-6)
            # the bias path of a dual-rail design computes Re(C)[:, :N] x (A rails only); its noise-free
            # reference is the ideal twin in that view, not the glass-mode (dual-rail) error
            ref = res["glass"] if same_view else res["twin"]
            for key in ("matrix_err", "act_err"):
                assert res[key]["median"] == pytest.approx(ref[key], rel=0.01), (enc, mode, steps, key)
            if same_view:
                assert res["ratio"] == pytest.approx(1.0, abs=0.01) and res["g4_pass"]


def test_each_imperfection_increases_error():
    """Target = the system's own effective matrix (glass error 0), so any imperfection can only add error. The
    ideal bench sits at its noise floor (measured 2e-4 pair, 8e-4 bias); each imperfection alone at its
    BenchConfig default (or G = 2 / 4 for the DMD, the real camera for noise) must add more than 10x that and
    > 5e-3 absolute (measured 0.036 - 0.73). DMD levels only affect activations: unit probes (and the bias
    probes' 1/2 level, G^2 even) are exact DMD levels, so the matrix error is bitwise unchanged."""
    sysm = _system("cpu", encoding="signed")
    W = sysm.effective_matrix().to(F64)
    X = _x(128, 16)
    effects = {"fill": dict(slm_fill=0.93), "lut": dict(slm_lut_error=0.05), "crosstalk": dict(slm_crosstalk_px=0.3),
               "flicker": dict(flicker_rad=0.05), "dmd_G4": dict(dmd_group=4), "dmd_G2": dict(dmd_group=2),
               "camera": REAL_CAMERA}

    def run(mode, **kw):
        r = evaluate_bench(sysm, W, X, mini_bench(**{**IDEAL, **kw, "dmd_sign": mode}), draws=1,
                           generator=torch.Generator().manual_seed(3))
        return r["matrix_err"]["median"], r["act_err"]["median"]

    for mode in ("pair", "bias"):
        m0, a0 = run(mode)
        assert m0 < 2e-3 and a0 < 2e-3, (mode, m0, a0)
        for name, kw in effects.items():
            m, a = run(mode, **kw)
            assert a > max(10 * a0, 5e-3), (mode, name, a, a0)
            if name.startswith("dmd"):
                assert m == m0, (mode, name)
            else:
                assert m > max(10 * m0, 5e-3), (mode, name, m, m0)
    # dual-rail design through the bias path (A rails), whose ideal twin error is 0 for W = Re(C)[:, :N]
    sp = _system("cpu", encoding="pair")
    Wp = sp.effective_matrix().to(F64)[:, :16]
    base = evaluate_bench(sp, Wp, X, mini_bench(**{**IDEAL, "dmd_sign": "bias"}), draws=1)
    hit = evaluate_bench(sp, Wp, X, mini_bench(**{**IDEAL, "dmd_sign": "bias", "slm_fill": 0.93}), draws=1)
    assert base["twin"]["matrix_err"] < 1e-6
    assert hit["matrix_err"]["median"] > 10 * base["matrix_err"]["median"]


def test_evaluate_bench_report_and_g4_logic():
    sysm = _system()
    Wa = sysm.effective_matrix().to(F64)
    W = Wa + 0.3 * Wa.std() * _x(16, 16, seed=4)
    X = _x(48, 16)
    bench = mini_bench()
    logs = []
    res = evaluate_bench(sysm, W, X, bench, draws=3, generator=torch.Generator().manual_seed(0), log=logs.append)
    for k in ("metric", "bench_err", "bench_err_p95", "matrix_err", "act_err", "glass_err", "glass", "twin",
              "ratio", "g4_pass", "per_draw", "bench", "bench_optics", "geometry", "time_s"):
        assert k in res, k
    json.dumps(res, allow_nan=False)
    assert res["metric"] == "act" and res["bench_err"] == res["act_err"]["median"] and res["draws"] == 3
    assert res["glass_err"] == res["glass"]["act_err"] and res["glass_err_source"] == "computed"
    assert res["ratio"] == pytest.approx(res["bench_err"] / res["glass_err"])
    assert res["g4_pass"] == (res["bench_err"] <= 2 * res["glass_err"])
    assert len(res["per_draw"]) == 3 and res["act_err"]["n"] == 3 and len(logs) >= 4
    for rec in res["per_draw"]:
        for cam in (rec["matrix_cam"], rec["act_cam"]):
            assert cam["region_photons"] == 1000.0 and cam["peak_e"] == pytest.approx(5000.0, rel=1e-9)
    assert res["bench_optics"]["levels"] == 256 and res["bench_optics"]["pitch_wl"] == pytest.approx(4.0)
    # glass_err given: ratio and the 2x criterion follow it
    b = res["bench_err"]
    for g, ok in ((b / 1.9, True), (b / 2.1, False)):
        r2 = evaluate_bench(sysm, W, X, bench, draws=3, generator=torch.Generator().manual_seed(0), glass_err=g)
        assert r2["bench_err"] == b and r2["g4_pass"] is ok and r2["ratio"] == pytest.approx(b / g)
        assert r2["glass_err_source"] == "given"
    # without activations the matrix metric is primary; act results are absent
    r3 = evaluate_bench(sysm, W, None, bench, draws=2)
    assert r3["metric"] == "matrix" and r3["act_err"] is None and r3["bench_err"] == r3["matrix_err"]["median"]
    with pytest.raises(ValueError):
        evaluate_bench(sysm, W[:, :8], X, bench)
    with pytest.raises(ValueError):
        evaluate_bench(sysm, W, None, bench, metric="act")
    with pytest.raises(ValueError):
        evaluate_bench(sysm, W, X, bench, draws=0)
    with pytest.raises(ValueError):
        evaluate_bench(None, W, X, bench)


def test_evaluate_bench_is_deterministic(device):
    sysm = _system(device)
    W = sysm.effective_matrix().to(F64)
    X = _x(32, 16, device=device)
    run = lambda s: evaluate_bench(sysm, W, X, mini_bench(), draws=2, generator=torch.Generator().manual_seed(s))  # noqa: E731
    a, b, c = run(11), run(11), run(12)
    key = lambda r: [(d["matrix_err"], d["act_err"]) for d in r["per_draw"]]      # noqa: E731
    assert key(a) == key(b) and key(a) != key(c)


def test_prepared_plate_path_equals_field_out(device):
    """The campaign's architecture-A fast path (plates prepared once per campaign) gives bitwise the fields of
    ``OpticalSystem.field_out`` with a bench draw; a subclass overriding field_out keeps its own method."""
    from owc.bench import _field_fn

    twin = bench_system(_system(device), mini_bench())
    model = BenchModel.for_system(twin, mini_bench(), torch.Generator().manual_seed(0))
    gain = torch.polar(torch.ones(16, dtype=F64), torch.linspace(0, 1, 16, dtype=F64)).to(device)
    draw = dataclasses.replace(model.device_draw(), enc_gain=gain)
    z = _x(5, 16, device=device).float()
    assert torch.equal(_field_fn(twin, draw)(z), twin.field_out(z, draw))

    class Custom(OpticalSystem):
        def field_out(self, z, draw=None):
            return 2 * super().field_out(z, draw)

    cust = Custom(twin.cfg, 16, 16, device=device)
    assert torch.equal(_field_fn(cust, draw)(z), cust.field_out(z, draw))


def test_bench_noise_draw_training_perturbation(device):
    sysm = _system(device)
    bench = mini_bench()                                              # LUT error, crosstalk, fill, flicker on
    draw = bench_noise_draw(sysm, bench, torch.Generator().manual_seed(3), batch=8)
    assert draw.plate_fn is not None and tuple(draw.ref_offset.shape) == (8, 1)
    z = torch.randn(8, sysm.N_lift, generator=torch.Generator().manual_seed(1)).to(device)
    y = sysm(z, draw)
    loss = y.square().sum()
    loss.backward()
    grad = sysm.stack.phases.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().max().item() > 0
    # same seed -> same device (plate transmission and flicker offsets)
    again = bench_noise_draw(sysm, bench, torch.Generator().manual_seed(3), batch=8)
    phi = torch.rand(32, 32, dtype=torch.float32, device=device) * TWO_PI
    assert torch.equal(draw.plate_fn(0, phi), again.plate_fn(0, phi)) and torch.equal(draw.ref_offset, again.ref_offset)
    # the draw perturbs the effective matrix; with every bench imperfection off it is the identity
    W0 = sysm.effective_matrix()
    scalar = bench_noise_draw(sysm, bench, torch.Generator().manual_seed(3))
    assert isinstance(scalar.ref_offset, float)
    assert _rel(sysm.effective_matrix(scalar), W0) > 1e-2
    assert torch.equal(sysm.effective_matrix(bench_noise_draw(sysm, mini_bench(**IDEAL), None)), W0)
