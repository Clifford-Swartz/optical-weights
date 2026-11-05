"""PlateStack / OpticalSystem behaviour: device draws, quantisation, aperture, efficiency, adjoint fields."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from owc.propagate import Propagator
from owc.system import (TWO_PI, DeviceDraw, OpticalSystem, PlateStack, _BilinearResample, default_gaps,
                        gaussian_blur2d, level_indices)

C128 = torch.complex128


def _system(make_cfg, device, N=5, M=4, seed=0, **kw):
    cfg = make_cfg(**kw)
    return OpticalSystem(cfg, N, M, device=device, generator=torch.Generator().manual_seed(seed))


def _plate_mask(cfg, device):
    m = torch.zeros(cfg.n, cfg.n, dtype=torch.bool, device=device)
    o, s = cfg.plate_offset, cfg.plate_samples
    m[o:o + s, o:o + s] = True
    return m


def _vdot(a, b):
    return (a.conj() * b).sum()


# ------------------------------------------------------------------------------------------------
# draws that must be exact identities
# ------------------------------------------------------------------------------------------------

def test_ideal_draws_are_identities(make_cfg, device):
    sysm = _system(make_cfg, device, levels=8)
    K, P, L = sysm.stack.K, sysm.cfg.P, sysm.cfg.levels
    z = torch.randn(6, sysm.N_lift, dtype=torch.float64, device=device)
    ref_y, ref_W = sysm(z), sysm.effective_matrix()
    identities = {
        "empty": DeviceDraw(),
        "gap_scale_ones": DeviceDraw(gap_scale=torch.ones(K + 1, dtype=torch.float64)),
        "design_wavelength": DeviceDraw(wavelength=sysm.cfg.wavelength),
        "edge_sigma_zero": DeviceDraw(edge_sigma_px=0.0),
        "zero_shift_rotation": DeviceDraw(shifts=torch.zeros(K, 2), rotations=torch.zeros(K)),
        "zero_noise_offsets": DeviceDraw(phase_noise=torch.zeros(K, P, P, dtype=torch.float64),
                                         level_offsets=torch.zeros(L, dtype=torch.float64)),
        "unit_gain_zero_ref": DeviceDraw(enc_gain=torch.ones(sysm.N_lift, dtype=C128), ref_offset=0.0),
    }
    for name, draw in identities.items():
        assert torch.equal(sysm(z, draw), ref_y), name
        assert torch.equal(sysm.effective_matrix(draw), ref_W), name
        for k in range(K):
            assert torch.equal(sysm.stack.transmission(k, draw), sysm.stack.transmission(k)), name


# ------------------------------------------------------------------------------------------------
# geometry: shifts, rotations
# ------------------------------------------------------------------------------------------------

def test_integer_sample_shift_equals_roll(make_cfg, device):
    sysm = _system(make_cfg, device, oversample=2, P=10)
    st = sysm.stack
    shifts = torch.tensor([[0.5, -1.0], [-1.5, 2.0]], dtype=torch.float64)    # plate px -> (1,-2), (-3,4) samples
    draw = DeviceDraw(shifts=shifts)
    for k in range(st.K):
        t0 = st.transmission(k)
        dy, dx = (int(round(v * st.os)) for v in shifts[k].tolist())
        # bilinear weights at exact sample positions: (1, 0) up to coordinate rounding ~1e-16 * n
        assert (st.transmission(k, draw) - torch.roll(t0, (dy, dx), (0, 1))).abs().max() < 1e-12


def test_half_sample_shift_is_bilinear_average(make_cfg, device):
    st = _system(make_cfg, device, oversample=1, P=8).stack
    t0 = st.transmission(0)
    draw = DeviceDraw(shifts=torch.tensor([[0.0, 0.5], [0.0, 0.0]], dtype=torch.float64))
    expect = 0.5 * (t0 + torch.roll(t0, 1, dims=1))           # t'(j) = t(j - 1/2)
    assert (st.transmission(0, draw) - expect).abs().max() < 1e-12


def test_quarter_turn_matches_rot90(make_cfg, device):
    # convention: positive theta turns +x (columns) towards +y (rows); about the plate centre, which is
    # the grid centre for a centred plate, so a quarter turn maps samples onto samples exactly
    st = _system(make_cfg, device, oversample=2, P=6).stack
    t0 = st.transmission(1)
    draw = DeviceDraw(rotations=torch.tensor([0.0, math.pi / 2], dtype=torch.float64))
    assert (st.transmission(1, draw) - torch.rot90(t0, k=-1, dims=(0, 1))).abs().max() < 1e-12
    draw = DeviceDraw(rotations=torch.tensor([0.0, -math.pi / 2], dtype=torch.float64))
    assert (st.transmission(1, draw) - torch.rot90(t0, k=1, dims=(0, 1))).abs().max() < 1e-12


def test_small_rotation_moves_corners_by_expected_amount(make_cfg, device):
    # a single lit sample near the plate corner moves by theta * r (first order), split bilinearly
    st = _system(make_cfg, device, oversample=1, P=40, K=1, d_rel=[0.5, 0.5]).stack
    t = torch.zeros(st.n, st.n, dtype=C128, device=device)
    i = st.off + 2                                    # row/col of a sample near the top-left corner
    t[i, i] = 1.0
    ctr = st.off + st.Ps / 2 - 0.5
    theta = 0.02
    pl = st._move(t[st.off:st.off + st.Ps, st.off:st.off + st.Ps], (0.0, 0.0), theta)
    full = st._embed(pl.t, pl.box)
    rows = torch.arange(st.n, dtype=torch.float64, device=device)
    w = full.real
    cy = float((w.sum(1) * rows).sum() / w.sum())
    cx = float((w.sum(0) * rows).sum() / w.sum())
    y, x = i - ctr, i - ctr
    # forward rotation (x, y) -> (x cos - y sin, x sin + y cos); bilinear splatting preserves the centroid
    assert abs(cx - (ctr + x * math.cos(theta) - y * math.sin(theta))) < 0.05
    assert abs(cy - (ctr + x * math.sin(theta) + y * math.cos(theta))) < 0.05


def test_resample_backward_matches_aten_and_is_deterministic(device):
    g = torch.Generator().manual_seed(0)
    inp = torch.randn(1, 2, 20, 20, generator=g, dtype=torch.float64).to(device)
    pos = torch.arange(20, dtype=torch.float64)
    th, sy, sx = 0.07, 0.8, -1.3
    yo, xo = (pos - 9.5 - sy)[:, None], (pos - 9.5 - sx)[None, :]
    x_in = 9.5 + xo * math.cos(th) + yo * math.sin(th)
    y_in = 9.5 - xo * math.sin(th) + yo * math.cos(th)
    grid = torch.stack([(2 * x_in + 1) / 20 - 1, (2 * y_in + 1) / 20 - 1], -1)[None].to(device)
    gout = torch.randn(1, 2, 20, 20, generator=g, dtype=torch.float64).to(device)
    a = inp.clone().requires_grad_(True)
    (ga,) = torch.autograd.grad(_BilinearResample.apply(a, grid), a, gout)
    b = inp.clone().requires_grad_(True)
    (gb,) = torch.autograd.grad(F.grid_sample(b, grid, mode="bilinear", padding_mode="zeros",
                                              align_corners=False), b, gout)
    assert (ga - gb).abs().max() < 1e-13
    (ga2,) = torch.autograd.grad(_BilinearResample.apply(a, grid), a, gout)
    assert torch.equal(ga, ga2)                                   # bitwise reproducible
    # large displacement -> ATen fallback, still the correct adjoint
    big = grid.clone()
    big[..., 0] = -big[..., 0]                                     # mirror: offsets span the whole box
    (gc,) = torch.autograd.grad(_BilinearResample.apply(a, big), a, gout)
    (gd,) = torch.autograd.grad(F.grid_sample(b, big, mode="bilinear", padding_mode="zeros",
                                              align_corners=False), b, gout)
    assert (gc - gd).abs().max() < 1e-13


# ------------------------------------------------------------------------------------------------
# phase map: quantisation, offsets, noise, wavelength, blur, plate_fn
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("L", [2, 4, 16])
def test_quantised_phases_take_exactly_L_values(make_cfg, device, L):
    st = _system(make_cfg, device, levels=L, P=16, K=2).stack
    delta = TWO_PI / L
    lv = st.quantized_levels()
    assert lv.shape == (st.K, st.P, st.P) and lv.dtype == torch.uint8
    for k in range(st.K):
        phi = st.fab_phase(k)
        vals = torch.unique(phi)
        assert vals.numel() == L                                        # 256 pixels hit every level
        assert torch.equal(vals, torch.arange(L, dtype=phi.dtype, device=device) * delta)
        assert torch.equal(phi, lv[k].double() * delta)                 # consistent with level indices
        t = st.transmission(k)[_plate_mask(st.cfg, device)]
        assert torch.unique(torch.view_as_real(t), dim=0).shape[0] == L
    st.beta = 0.5                                                       # half-way blend is not quantised
    assert torch.unique(st.fab_phase(0)).numel() > L


def test_continuous_plates_report_256_levels(make_cfg, device):
    st = _system(make_cfg, device, levels=0).stack
    assert torch.equal(st.quantized_levels(), level_indices(st.phases, 256))
    assert torch.allclose(st.fab_phase(0), torch.remainder(st.phases[0], TWO_PI))


def test_fab_phase_offsets_noise_and_wavelength(make_cfg, device):
    L = 8
    st = _system(make_cfg, device, levels=L).stack
    g = torch.Generator().manual_seed(1)
    offsets = 0.1 * torch.randn(L, generator=g, dtype=torch.float64)
    noise = 0.05 * torch.randn(st.K, st.P, st.P, generator=g, dtype=torch.float64)
    wl = st.cfg.wavelength * 1.0005
    draw = DeviceDraw(level_offsets=offsets, phase_noise=noise, wavelength=wl)
    for k in range(st.K):
        lv = level_indices(st.phases[k], L).long()
        expect = (lv.double() * (TWO_PI / L) + offsets.to(device)[lv] + noise[k].to(device)) * (st.cfg.wavelength / wl)
        assert torch.allclose(st.fab_phase(k, draw), expect, atol=1e-14, rtol=0)
    # the operating wavelength also changes propagation (and only through the draw)
    sysm = _system(make_cfg, device, levels=L)
    z = torch.randn(3, sysm.N_lift, dtype=torch.float64, device=device)
    assert not torch.allclose(sysm(z, DeviceDraw(wavelength=wl)), sysm(z))


def test_gaussian_blur_matches_scipy_and_preserves_constants(device):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(23, 17, generator=g, dtype=torch.float64)
    for sigma in (0.3, 0.6, 1.7):
        got = gaussian_blur2d(x.to(device), sigma).cpu().numpy()
        # torch "reflect" (edge not repeated) == scipy "mirror"; same truncate=4 radius rule
        ref = gaussian_filter(x.numpy(), sigma, mode="mirror", truncate=4.0)
        assert np.abs(got - ref).max() < 1e-13
    c = torch.full((9, 9), 2.5, dtype=torch.float64, device=device)
    assert torch.allclose(gaussian_blur2d(c, 1.2), c, atol=1e-14)
    assert gaussian_blur2d(x, 0.0) is x


def test_edge_blur_acts_on_the_upsampled_depth_map(make_cfg, device):
    st = _system(make_cfg, device, oversample=3, levels=0).stack
    with torch.no_grad():
        st.phases.fill_(1.234)                          # constant depth: blur must change nothing
    draw = DeviceDraw(edge_sigma_px=0.4)
    assert (st.transmission(0, draw) - st.transmission(0)).abs().max() < 1e-14
    with torch.no_grad():
        st.phases.copy_(torch.rand(st.phases.shape, dtype=torch.float64) * TWO_PI)
    t_blur, t0 = st.transmission(0, draw), st.transmission(0)
    plate = _plate_mask(st.cfg, device)
    assert (t_blur - t0).abs().max() > 1e-2
    assert torch.allclose(t_blur[plate].abs(), torch.ones_like(t_blur[plate].abs()), atol=1e-14)  # phase-only
    # sigma in samples = edge_sigma_px * os: compare with blurring the upsampled map by hand
    phi = st.fab_phase(0).repeat_interleave(3, 0).repeat_interleave(3, 1)
    expect = torch.exp(1j * gaussian_blur2d(phi, 0.4 * 3))
    o, s = st.off, st.Ps
    assert (t_blur[o:o + s, o:o + s] - expect).abs().max() < 1e-13


def test_plate_fn_hook(make_cfg, device):
    st = _system(make_cfg, device, oversample=2).stack
    seen = []

    def plate_fn(k, phi):
        seen.append((k, tuple(phi.shape)))
        return 0.5 * torch.exp(1j * phi)               # e.g. a 25%-efficient SLM

    draw = DeviceDraw(plate_fn=plate_fn)
    for k in range(st.K):
        assert torch.allclose(st.transmission(k, draw), 0.5 * st.transmission(k), atol=1e-15)
    assert seen == [(k, (st.Ps, st.Ps)) for k in range(st.K)]


# ------------------------------------------------------------------------------------------------
# aperture, efficiency, adjoint fields
# ------------------------------------------------------------------------------------------------

def test_aperture_zeroes_outside_the_plate(make_cfg, device):
    st = _system(make_cfg, device, oversample=2, P=10).stack
    plate = _plate_mask(st.cfg, device)
    for k in range(st.K):
        t = st.transmission(k)
        assert torch.all(t[~plate] == 0)
        assert torch.allclose(t[plate].abs(), torch.ones((), dtype=torch.float64, device=device), atol=1e-15)
    # the aperture moves with the plate: zero outside the shifted plate (+1 sample of bilinear spread)
    draw = DeviceDraw(shifts=torch.tensor([[0.75, -1.25], [0.0, 0.0]], dtype=torch.float64))
    t = st.transmission(0, draw)
    moved = torch.zeros_like(plate)
    o, s = st.off, st.Ps
    moved[o + 1:o + s + 2, o - 3:o + s - 1] = True                       # dy = +1.5, dx = -2.5 samples
    assert torch.all(t[~moved] == 0) and t.abs().max() <= 1 + 1e-15


@pytest.mark.parametrize("layout", [dict(encoding="signed"), dict(encoding="pair", pair_layout="interleaved"),
                                    dict(encoding="pair", pair_layout="split", in_arrangement="hex")])
def test_efficiency_bounds(make_cfg, device, layout):
    sysm = _system(make_cfg, device, P=12, K=3, levels=8, d_rel=[0.3, 0.5, 0.5, 0.2], **layout)
    x = torch.randn(40, sysm.N, dtype=torch.float64, device=device)
    z = sysm.lift(x)
    g = torch.Generator().manual_seed(4)
    draw = DeviceDraw(shifts=0.3 * torch.randn(3, 2, generator=g), rotations=0.01 * torch.randn(3, generator=g),
                      phase_noise=0.1 * torch.randn(3, 12, 12, generator=g, dtype=torch.float64), edge_sigma_px=0.2)
    for d in (None, draw):
        eff = sysm.efficiency(z, d, chunk=7)
        assert 0.0 <= eff["eta_signal"] <= eff["eta"] + 1e-12
        assert eff["eta"] <= eff["eta_plane"] + 1e-6 and eff["eta_plane"] <= 1.0 + 1e-6
        assert eff["eta"] > 0.0
        eff_one = sysm.efficiency(z, d, chunk=1000)
        assert all(abs(eff[k] - eff_one[k]) < 1e-12 for k in eff)


def test_transparent_system_has_unit_efficiency(make_cfg, device):
    # zero gaps (no propagation), zero phases, detector regions == macro-pixels: C = identity
    cfg = make_cfg(P=12, K=2, d_rel=[0.0, 0.0, 0.0], in_fill=0.5, out_fill=0.5)
    sysm = OpticalSystem(cfg, 9, 9, device=device, init="zeros")
    assert torch.allclose(sysm.effective_matrix(complex=True), torch.eye(9, dtype=C128, device=device), atol=1e-14)
    eff = sysm.efficiency(torch.randn(16, 9, dtype=torch.float64, device=device))
    assert all(abs(v - 1.0) < 1e-12 for v in eff.values())


@pytest.mark.parametrize("with_draw", [False, True])
@torch.no_grad()
def test_backward_planes_overlap_identity(make_cfg, device, with_draw):
    sysm = _system(make_cfg, device, P=8, K=3, oversample=2, d_rel=[0.3, 0.6, 0.4, 0.5])
    st = sysm.stack
    draw = None
    if with_draw:
        draw = DeviceDraw(shifts=torch.tensor([[0.2, -0.3], [0.0, 0.4], [-0.6, 0.1]], dtype=torch.float64),
                          rotations=torch.tensor([0.01, -0.02, 0.0], dtype=torch.float64), edge_sigma_px=0.25,
                          gap_scale=torch.tensor([1.01, 0.98, 1.0, 1.02], dtype=torch.float64),
                          wavelength=sysm.cfg.wavelength * 0.999)
    u0 = sysm.encoder(torch.randn(2, sysm.N_lift, dtype=torch.float64, device=device))
    planes = st.forward_planes(u0, draw)
    assert len(planes) == st.K + 1
    u_out = st(u0, draw)
    assert (planes[-1] - u_out).abs().max() < 1e-14
    v_out = torch.randn(2, st.n, st.n, dtype=C128, device=device)
    g = st.backward_planes(v_out, draw)
    assert len(g) == st.K
    lhs = _vdot(v_out, u_out)
    scale = float(v_out.abs().pow(2).sum().sqrt() * u0.abs().pow(2).sum().sqrt())   # Cauchy-Schwarz bound
    for k in range(st.K):
        u_k = planes[k] * st.transmission(k, draw)                 # field just after plate k
        assert abs(complex(_vdot(g[k], u_k) - lhs)) < 1e-12 * scale


def test_grad_checkpoint_gives_identical_gradients(make_cfg, device):
    sysm = _system(make_cfg, device, P=8, K=3, oversample=2, levels=16, d_rel=[0.3, 0.6, 0.4, 0.5])
    z = torch.randn(4, sysm.N_lift, dtype=torch.float64, device=device)
    draw = DeviceDraw(shifts=torch.tensor([[0.2, -0.3], [0.0, 0.4], [-0.6, 0.1]], dtype=torch.float64),
                      edge_sigma_px=0.3)
    grads = []
    for on in (False, True):
        sysm.set_grad_checkpoint(on)
        sysm.zero_grad(set_to_none=True)
        loss = sysm(z, draw, return_complex=True).abs().pow(2).sum()
        loss.backward()
        grads.append(sysm.stack.phases.grad.clone())
    assert sysm.stack.grad_checkpoint is True
    assert grads[0].abs().max() > 0
    assert torch.equal(grads[0], grads[1])                # recomputation is exact: bitwise identical


# ------------------------------------------------------------------------------------------------
# construction, protocol, describe
# ------------------------------------------------------------------------------------------------

def test_plate_stack_standalone_arbitrary_K_and_gaps(make_cfg, device):
    cfg = make_cfg(P=8, K=2, levels=0)
    d_unit = cfg.d_unit
    st = PlateStack(cfg, K=1, gaps=[0.3 * d_unit, -0.2 * d_unit], device=device,
                    generator=torch.Generator().manual_seed(3))
    assert st.phases.shape == (1, 8, 8) and st.phases.dtype == torch.float64
    prop = Propagator(cfg.n, cfg.dx, cfg.wavelength, device=device, dtype=C128)
    u = torch.randn(3, cfg.n, cfg.n, dtype=C128, device=device)
    expect = prop(st.transmission(0) * prop(u, 0.3 * d_unit), -0.2 * d_unit)
    assert (st(u) - expect).abs().max() < 1e-13
    st0 = PlateStack(cfg, K=0, gaps=[0.7 * d_unit], device=device)
    assert (st0(u) - prop(u, 0.7 * d_unit)).abs().max() < 1e-14
    assert st0.backward_planes(u) == [] and len(st0.forward_planes(u)) == 1
    # K != cfg.K with scalar d_rel: K+1 equal gaps; with a per-gap list it must be explicit
    assert default_gaps(cfg, 3) == pytest.approx([0.5 * d_unit] * 4)
    with pytest.raises(ValueError, match="explicitly"):
        PlateStack(make_cfg(K=2, d_rel=[0.1, 0.2, 0.3]), K=3)
    with pytest.raises(ValueError, match="K\\+1"):
        PlateStack(cfg, K=2, gaps=[1.0, 2.0])


def test_init_dtype_and_generator(make_cfg, device):
    cfg = make_cfg(P=8, K=2)
    a = PlateStack(cfg, device=device, generator=torch.Generator().manual_seed(9), init_scale=0.5)
    b = PlateStack(cfg, device=device, generator=torch.Generator().manual_seed(9), init_scale=0.5)
    assert torch.equal(a.phases, b.phases)
    assert a.phases.min() >= 0 and a.phases.max() < math.pi              # U(0, 2 pi * 0.5)
    for init in ("zeros", "wfm"):
        assert torch.count_nonzero(PlateStack(cfg, device=device, init=init).phases) == 0
    with pytest.raises(ValueError, match="init"):
        PlateStack(cfg, init="gaussian")
    s32 = PlateStack(make_cfg(dtype="complex64"), device=device)
    assert s32.phases.dtype == torch.float32 and s32.transmission(0).dtype == torch.complex64


def test_protocol_helpers(make_cfg, device):
    sysm = _system(make_cfg, device, levels=4)
    assert sysm.phase_parameters() == [sysm.stack.phases]
    sysm.set_quant_beta(0.25)
    assert sysm.stack.beta == 0.25
    sysm.set_grad_checkpoint(True)
    assert sysm.stack.grad_checkpoint
    lv = sysm.quantized_levels()
    assert len(lv) == 1 and lv[0].shape == (sysm.stack.K, sysm.cfg.P, sysm.cfg.P) and lv[0].dtype == torch.uint8
    assert set(sysm.state_dict()) == {"stack.phases"}       # index buffers are rebuilt from the config
    # stack_draws: the stack-level fields come from the per-stack draw
    shift = DeviceDraw(shifts=torch.full((sysm.stack.K, 2), 0.5, dtype=torch.float64))
    z = torch.randn(2, sysm.N_lift, dtype=torch.float64, device=device)
    assert torch.equal(sysm(z, DeviceDraw(stack_draws=[shift])), sysm(z, shift))


def test_describe(make_cfg, device):
    sysm = _system(make_cfg, device, P=12, K=2, encoding="pair", pair_layout="interleaved", d_rel=[0.2, 0.5, 0.8])
    d = sysm.describe()
    required = {"n", "dx", "pitch", "gaps", "gaps_rel", "d_unit", "macro_px", "cell_px", "det_px", "N", "M",
                "N_lift", "K", "P", "levels", "encoding"}
    assert required <= set(d)
    json.dumps(d)                                           # serialisable for layout.json
    cfg = sysm.cfg
    assert d["n"] == cfg.n and d["dx"] == cfg.dx and d["pitch"] == cfg.pitch and d["d_unit"] == cfg.d_unit
    assert d["gaps"] == pytest.approx(cfg.gaps()) and d["gaps_rel"] == pytest.approx([0.2, 0.5, 0.8])
    assert (d["N"], d["M"], d["N_lift"], d["K"], d["P"]) == (5, 4, 10, 2, 12)
    assert d["macro_px"] == sysm.encoder.macro_hw[0] and d["cell_px"] == sysm.encoder.cell
    assert d["det_px"] == sysm.detector.side and len(d["enc_rects"]) == 10 and len(d["det_rects"]) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_gpu_complex64_matches_cpu_complex128(make_cfg):
    kw = dict(P=32, K=3, oversample=2, levels=16, d_rel=1.0)
    cpu = _system(make_cfg, "cpu", N=36, M=25, dtype="complex128", **kw)
    gpu = _system(make_cfg, "cuda", N=36, M=25, dtype="complex64", **kw)
    with torch.no_grad():
        gpu.stack.phases.copy_(cpu.stack.phases.float())    # same phases, rounded to float32
    lv_c, lv_g = cpu.quantized_levels()[0], gpu.quantized_levels()[0].cpu()
    same = (lv_c == lv_g).float().mean().item()
    assert same > 0.999                                      # float32 rounding may flip a level at a boundary
    with torch.no_grad():                                    # make them identical for the comparison
        q = lv_c.double() * (TWO_PI / 16)
        cpu.stack.phases.copy_(q)
        gpu.stack.phases.copy_(q.float())
    C_ref = cpu.effective_matrix(complex=True)
    C = gpu.effective_matrix(complex=True).cpu().to(C128)
    rel = float(torch.linalg.norm(C - C_ref) / torch.linalg.norm(C_ref))
    # complex64 fields: FFT rounding ~1e-7 * log2(n) per transform, 4 propagations -> ~1e-6
    assert rel < 1e-5
