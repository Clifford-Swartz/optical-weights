"""Effective matrix from unit-vector probes == direct dense construction (plan section 10).

Direct construction for a tiny system (complex128):
    H_d   dense (n^2 x n^2) propagator, column p = P(d) delta_p
    T     = H_{d_K} diag(t_K) H_{d_{K-1}} ... diag(t_1) H_{d_0}
    E     = basis()  (columns b_j * enc_gain_j),   D = conj(modes()) * exp(-i ref_offset)
    C     = D T E,   W_opt = Re(C)
"""
from __future__ import annotations

import math

import pytest
import torch

from owc.propagate import transfer_function
from owc.system import DeviceDraw, OpticalSystem

C128 = torch.complex128

CASES = [
    dict(P=6, oversample=1, K=2, N=4, M=3, encoding="signed", levels=0),
    dict(P=6, oversample=2, K=3, N=5, M=4, encoding="signed", levels=8, in_arrangement="hex"),
    dict(P=8, oversample=1, K=2, N=4, M=3, encoding="pair", pair_layout="interleaved", levels=0),
    dict(P=8, oversample=1, K=1, N=3, M=5, encoding="pair", pair_layout="split", in_arrangement="hex",
         out_arrangement="hex", levels=4),
]
IDS = ["signed-os1", "signed-hex-os2-L8", "pair-interleaved", "pair-split-hex-L4"]


def _system(make_cfg, case, device, d_rel=(0.4, 0.7, 0.3, 0.5)):
    case = dict(case)
    N, M, K = case.pop("N"), case.pop("M"), case["K"]
    cfg = make_cfg(d_rel=list(d_rel[:K + 1]), **case)
    return OpticalSystem(cfg, N, M, device=device, generator=torch.Generator().manual_seed(7))


def _draw(sysm, seed=3):
    g = torch.Generator().manual_seed(seed)
    K, P, L = sysm.stack.K, sysm.cfg.P, sysm.cfg.levels
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    return DeviceDraw(
        phase_noise=0.1 * r(K, P, P),
        level_offsets=0.05 * r(L) if L > 0 else None,
        shifts=0.7 * r(K, 2),                       # fractional shifts: bilinear resampling path
        rotations=0.05 * r(K),                       # large enough to matter on a 6-pixel plate
        gap_scale=1 + 0.02 * r(K + 1),
        wavelength=sysm.cfg.wavelength * 1.003,
        edge_sigma_px=0.3,
        enc_gain=torch.polar(1 + 0.05 * r(sysm.N_lift), 0.1 * r(sysm.N_lift)),
        ref_offset=0.2,
    )


def _dense_C(sysm: OpticalSystem, draw=None) -> torch.Tensor:
    cfg, st = sysm.cfg, sysm.stack
    n = cfg.n
    dev = st.phases.device
    gaps = list(st.gaps)
    wl = cfg.wavelength
    gain = torch.ones(sysm.N_lift, dtype=C128, device=dev)
    ref = 0.0
    if draw is not None:
        if draw.gap_scale is not None:
            gaps = [d * float(s) for d, s in zip(gaps, draw.gap_scale)]
        if draw.wavelength is not None:
            wl = draw.wavelength
        if draw.enc_gain is not None:
            gain = draw.enc_gain.to(device=dev, dtype=C128)
        ref = draw.ref_offset
    eye = torch.eye(n * n, dtype=C128, device=dev).reshape(n * n, n, n)

    def dense_prop(d):
        H = transfer_function(n, cfg.dx, d, wl, cfg.band_limit, device=dev, dtype=C128)
        cols = torch.fft.ifft2(torch.fft.fft2(eye, norm="ortho") * H, norm="ortho")   # P delta_p
        return cols.reshape(n * n, n * n).T

    T = dense_prop(gaps[0])
    for k in range(st.K):
        t = st.transmission(k, draw).reshape(-1)
        T = dense_prop(gaps[k + 1]) @ (t[:, None] * T)
    E = sysm.encoder.basis().reshape(sysm.N_lift, n * n).T * gain[None, :]
    D = sysm.detector.modes().reshape(sysm.M, n * n).conj() * complex(math.cos(ref), -math.sin(ref))
    return D @ T @ E


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("with_draw", [False, True], ids=["ideal", "draw"])
def test_effective_matrix_equals_dense_construction(make_cfg, case, with_draw, device):
    sysm = _system(make_cfg, case, device)
    draw = _draw(sysm) if with_draw else None
    C = sysm.effective_matrix(draw, complex=True, chunk=3)
    C_ref = _dense_C(sysm, draw)
    assert C.shape == (sysm.M, sysm.N_lift) and C.dtype == C128
    # Both are exact linear algebra on the same operators in float64: agreement to rounding (~1e-15).
    assert (C - C_ref).abs().max() < 1e-10
    W = sysm.effective_matrix(draw, complex=False, chunk=3)
    assert W.dtype == torch.float64 and torch.equal(W, C.real)
    assert C.abs().max() > 1e-3                          # non-trivial coupling (the test has teeth)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_system_is_linear_in_z(make_cfg, case, device):
    sysm = _system(make_cfg, case, device)
    for draw in (None, _draw(sysm)):
        C = sysm.effective_matrix(draw, complex=True)
        W = C.real
        z = torch.randn(7, sysm.N_lift, dtype=torch.float64, device=device)
        y = sysm(z, draw)
        assert y.shape == (7, sysm.M) and y.dtype == torch.float64
        assert (y - z @ W.T).abs().max() < 1e-12
        c = sysm(z, draw, return_complex=True)
        assert (c - z.to(C128) @ C.T).abs().max() < 1e-12
        # field_out is consistent with the readout
        u = sysm.field_out(z, draw)
        ref = draw.ref_offset if draw is not None else 0.0
        assert (sysm.detector(u, ref_offset=ref, return_complex=True) - c).abs().max() < 1e-14


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_fused_readout_equals_unfused_composition(make_cfg, case, device):
    """OpticalSystem.forward (boxed encoder + fused last gap/readout) == detector(stack(encoder(z)))."""
    sysm = _system(make_cfg, case, device)
    for draw in (None, _draw(sysm)):
        z = torch.randn(4, sysm.N_lift, dtype=torch.float64, device=device)
        gain = None if draw is None else draw.enc_gain
        ref = 0.0 if draw is None else draw.ref_offset
        u0 = sysm.encoder(z, gain)
        u0_box, box = sysm.encoder.forward_box(z, gain)
        assert torch.equal(sysm.stack._embed(u0_box, box), u0)
        plain = sysm.detector(sysm.stack(u0, draw), ref_offset=ref, return_complex=True)
        assert (sysm(z, draw, return_complex=True) - plain).abs().max() < 1e-14


def test_zero_last_gap_and_no_plates(make_cfg, device):
    """Edge cases of the fused path: d_K = 0 (no final propagation) and K = 0 (no plates)."""
    for K, d_rel in ((2, [0.4, 0.3, 0.0]), (0, [0.6])):
        cfg = make_cfg(P=6, oversample=1, K=K, d_rel=d_rel)
        sysm = OpticalSystem(cfg, 4, 3, device=device, generator=torch.Generator().manual_seed(1))
        C = sysm.effective_matrix(complex=True)
        assert (C - _dense_C(sysm)).abs().max() < 1e-10


def test_chunk_size_invariance(make_cfg, device):
    sysm = _system(make_cfg, CASES[1], device)
    draw = _draw(sysm)
    ref = sysm.effective_matrix(draw, complex=True, chunk=1)
    for chunk in (2, 3, 64):
        assert (sysm.effective_matrix(draw, complex=True, chunk=chunk) - ref).abs().max() < 1e-14


@pytest.mark.parametrize("case", [CASES[2], CASES[3]], ids=["interleaved", "split"])
def test_pair_mode_lift(make_cfg, case, device):
    sysm = _system(make_cfg, case, device)
    N = sysm.N
    assert sysm.N_lift == 2 * N
    W_opt = sysm.effective_matrix()
    x = torch.randn(9, N, dtype=torch.float64, device=device)
    z = sysm.lift(x)
    assert z.shape == (9, 2 * N) and torch.all(z >= 0)
    assert (sysm(z) - z @ W_opt.T).abs().max() < 1e-12
    W = torch.randn(sysm.M, N, dtype=torch.float64, device=device)
    Wl = sysm.target_lift(W)
    assert Wl.shape == (sysm.M, 2 * N)
    assert torch.equal(Wl[:, :N], W) and torch.equal(Wl[:, N:], -W)
    # if the optics reproduced the lifted target exactly, it would compute W x exactly
    assert (z @ Wl.T - x @ W.T).abs().max() < 1e-13
    # negative inputs light only the B rails (whose pi step is checked at field level in
    # test_encode_detect.py::test_pair_interleaved_halves)
    zn = sysm.lift(-x.abs())
    assert torch.all(zn[:, :N] == 0)
