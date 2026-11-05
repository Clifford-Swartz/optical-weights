"""Architectures B (SVD split), C (low-rank + residual), D (Fourier masks) and the registry (owc.archs).

* Registry: names/aliases, types, parameter validation, determinism.
* Protocol conformance for A, B, D (signed and pair encoding, CPU and GPU): ``system(z) == z @ W_opt.T``,
  complex consistency, shapes, field_out vs readout, efficiency ordering, phases/quantisation hooks,
  describe(), device draws.
* B: Sigma mask amplitudes and spot placement, dense direct construction ``C = D T2 diag(a) T1 E``, gaps,
  spot-table algebra, block pre-fit (Adam reduces both block errors; WFM is monotone; activations, pair
  encoding, GPU), phase alignment, the compiler's wfm_init hook.
* D: centred DFT vs the dense formula, segment adjointness and gradcheck, zero phases == pure DFT chain,
  dense construction with draws, K = 1 is a convolution (and K = 2 is not), draws (gap errors ignored,
  wavelength scales the mask phase only), wavefront matching, focal length, adjoint planes.
* C: low-rank split (plain and activation-aware optimality), residual quantisation, compile_lowrank with
  local stand-in optics (rank = full + 8-bit residual -> tiny error; rank 0 == INT-b RTN of W exactly;
  combination maths exact, also pair encoding and per-channel gains; feedback mode; zero-gain outputs).
* Pickling (the runner caches results with torch.save) for B, D and C.
* Integration, skipped when the module is not importable: owc.compile (B with random / WFM init, D with WFM
  init, compile_lowrank with inner A and B) and owc.noise (draws and Monte Carlo on B, D, C).

Tolerances: complex128 linear-algebra identities agree to rounding (~1e-15 relative); the asserted 1e-10 /
1e-12 bounds leave a 1e3-1e5 margin. Optimisation tests assert improvement factors with the margins noted
at each assertion.
"""
from __future__ import annotations

import importlib
import io
import json
import math
import types
from typing import Callable, List, Optional

import pytest
import torch
from torch import nn

from owc import metrics
from owc.archs import (ARCH_PARAM_KEYS, build_system, canonical_arch, missing_protocol)
from owc.archs.fourier import FourierSystem, centred_dft, dft_matrix, dft_segment
from owc.archs.lowrank import (LowRankResidualSystem, compile_lowrank, hybrid_metrics, lift_fns, lowrank_split,
                               quantize_residual)
from owc.archs.svd import SpotTable, SVDSystem, block_gaps
from owc.baselines import hessian, quantize_gptq, quantize_rtn, storage_bits_per_weight
from owc.config import CompileConfig, OpticsConfig
from owc.detect import Detector
from owc.encode import lattice
from owc.propagate import transfer_function
from owc.system import DeviceDraw, OpticalSystem

C128 = torch.complex128
F64 = torch.float64


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


HAVE_COMPILE = _importable("owc.compile")
HAVE_NOISE = _importable("owc.noise")


@pytest.fixture(scope="module", autouse=True)
def _one_intra_op_thread():
    """Every grid here is tiny (n <= 32), where intra-op threading only adds synchronisation. On the shared
    16-core machine (load ~30 from other agents' jobs) 8 threads per op made each CPU FFT ~100x slower
    (10 ms per 32 x 32 batch). Restored after this module."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def _W(M: int, N: int, seed: int = 0, spectrum: Optional[List[float]] = None) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(M, N, generator=g, dtype=F64)
    if spectrum is None:
        return A
    U, _, Vh = torch.linalg.svd(A, full_matrices=False)
    s = torch.as_tensor(spectrum, dtype=F64)
    return (U[:, :len(s)] * s[None, :]) @ Vh[:len(s)]


def _build(arch: str, cfg: OpticsConfig, M: int, N: int, device, W=None, init: str = "random", **params):
    return build_system(arch, cfg, M, N, W=W, arch_params=params or None, device=device,
                        generator=torch.Generator().manual_seed(7), init=init)


def _dense_prop(cfg: OpticsConfig, d: float, wl: float, dev) -> torch.Tensor:
    """(n^2, n^2) matrix of the band-limited angular-spectrum propagator; d == 0 is the exact identity
    (owc.system convention)."""
    n = cfg.n
    if float(d) == 0.0:
        return torch.eye(n * n, dtype=C128, device=dev)
    eye = torch.eye(n * n, dtype=C128, device=dev).reshape(n * n, n, n)
    H = transfer_function(n, cfg.dx, d, wl, cfg.band_limit, device=dev, dtype=C128)
    cols = torch.fft.ifft2(torch.fft.fft2(eye, norm="ortho") * H, norm="ortho")
    return cols.reshape(n * n, n * n).T


def _dense_stack(st, draw, dev) -> torch.Tensor:
    """``P(d_K) diag(t_K) ... diag(t_1) P(d_0)`` for one PlateStack and its draw."""
    cfg = st.cfg
    gaps = list(st.gaps)
    wl = cfg.wavelength
    if draw is not None:
        if draw.gap_scale is not None:
            gaps = [d * float(s) for d, s in zip(gaps, draw.gap_scale)]
        if draw.wavelength is not None:
            wl = draw.wavelength
    T = _dense_prop(cfg, gaps[0], wl, dev)
    for k in range(st.K):
        t = st.transmission(k, draw).reshape(-1)
        T = _dense_prop(cfg, gaps[k + 1], wl, dev) @ (t[:, None] * T)
    return T


def _enc_det(sysm, draw, dev):
    n = sysm.cfg.n
    gain = torch.ones(sysm.N_lift, dtype=C128, device=dev)
    ref = 0.0
    if draw is not None:
        if draw.enc_gain is not None:
            gain = draw.enc_gain.to(device=dev, dtype=C128)
        ref = draw.ref_offset
    E = sysm.encoder.basis().reshape(sysm.N_lift, n * n).T * gain[None, :]
    D = sysm.detector.modes().reshape(sysm.M, n * n).conj() * complex(math.cos(ref), -math.sin(ref))
    return E, D


def _stack_draw(K: int, P: int, L: int, seed: int, wl: float) -> DeviceDraw:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=F64)   # noqa: E731
    return DeviceDraw(phase_noise=0.1 * r(K, P, P), level_offsets=0.05 * r(L) if L > 0 else None,
                      shifts=0.6 * r(K, 2), rotations=0.04 * r(K), gap_scale=1 + 0.02 * r(K + 1),
                      wavelength=wl, edge_sigma_px=0.3)


def _top_draw(sysm, seed: int = 11, stack_draws=None, base: Optional[DeviceDraw] = None) -> DeviceDraw:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=F64)   # noqa: E731
    d = base if base is not None else DeviceDraw()
    d.enc_gain = torch.polar(1 + 0.05 * r(sysm.N_lift), 0.1 * r(sysm.N_lift))
    d.ref_offset = 0.2
    d.stack_draws = stack_draws
    return d


def _draw_for(sysm) -> DeviceDraw:
    """A full static draw routed to every stack of the system."""
    cfg = sysm.cfg
    wl = cfg.wavelength * 1.003
    stacks = sysm.plate_stacks()
    if len(stacks) == 1:
        return _top_draw(sysm, base=_stack_draw(stacks[0].K, cfg.P, cfg.levels, 3, wl))
    return _top_draw(sysm, stack_draws=[_stack_draw(s.K, cfg.P, cfg.levels, 3 + i, wl) for i, s in enumerate(stacks)])


# ------------------------------------------------------------------------------------------------
# registry
# ------------------------------------------------------------------------------------------------

def test_canonical_arch_and_aliases():
    for name, letter in [("A", "A"), ("a", "A"), ("multiplate", "A"), ("B", "B"), ("svd", "B"), ("C", "C"),
                         ("LowRank", "C"), ("D", "D"), ("fourier", "D"), ("4f", "D")]:
        assert canonical_arch(name) == letter
    with pytest.raises(ValueError, match="unknown architecture"):
        canonical_arch("E")


def test_build_system_types_and_validation(make_cfg):
    cfg = make_cfg(P=8, K=2)
    W = _W(4, 5, 1)
    assert type(_build("A", cfg, 4, 5, "cpu")) is OpticalSystem
    b = _build("B", cfg, 4, 5, "cpu", W=W)
    assert isinstance(b, SVDSystem) and b.rank == 4 and (b.stack1.K, b.stack2.K) == (1, 1)
    assert isinstance(_build("D", cfg, 4, 5, "cpu"), FourierSystem)
    assert _build("D", cfg, 4, 5, "cpu", K=3).K == 3
    c = _build("C", cfg, 4, 5, "cpu", W=W, rank=2, residual_bits=4)
    assert type(c) is OpticalSystem and (c.N, c.M) == (5, 4)
    cb = _build("C", cfg, 4, 5, "cpu", W=W, rank=2, inner_arch="B", K1=1, K2=1)
    assert isinstance(cb, SVDSystem) and cb.rank == 2
    # the inner B is built for W_r: its two singular values are W's top two
    s = torch.linalg.svdvals(W)
    assert torch.allclose(cb.sigma.cpu(), s[:2], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="needs the target matrix"):
        _build("B", cfg, 4, 5, "cpu")
    with pytest.raises(ValueError, match="unknown arch_params"):
        _build("A", cfg, 4, 5, "cpu", K1=1)
    with pytest.raises(ValueError, match="unknown arch_params"):
        _build("B", cfg, 4, 5, "cpu", W=W, K3=1)
    with pytest.raises(ValueError):
        _build("C", cfg, 4, 5, "cpu", W=W, inner_arch="C")
    assert set(ARCH_PARAM_KEYS) == {"A", "B", "C", "D"}


def test_build_system_is_deterministic(make_cfg):
    cfg = make_cfg(P=8, K=2)
    W = _W(3, 4, 2)
    for arch in ("B", "D"):
        a, b = _build(arch, cfg, 3, 4, "cpu", W=W), _build(arch, cfg, 3, 4, "cpu", W=W)
        for pa, pb in zip(a.phase_parameters(), b.phase_parameters()):
            assert torch.equal(pa, pb)
    # B's two stacks draw their initial phases from one generator in sequence, so they differ
    b = _build("B", cfg, 3, 4, "cpu", W=W)
    assert not torch.equal(b.stack1.phases, b.stack2.phases)


# ------------------------------------------------------------------------------------------------
# protocol conformance (A, B, D)
# ------------------------------------------------------------------------------------------------

ARCH_CASES = ["A", "B", "D"]


@pytest.mark.parametrize("encoding", ["signed", "pair"])
@pytest.mark.parametrize("arch", ARCH_CASES)
def test_protocol_conformance(make_cfg, arch, encoding, device):
    cfg = make_cfg(P=8, K=2, levels=8, encoding=encoding, d_rel=0.8)
    N, M = 4, 3
    W = _W(M, N, 1)
    sysm = _build(arch, cfg, M, N, device, W=W)
    assert missing_protocol(sysm) == []
    assert sysm.arch == arch and (sysm.N, sysm.M) == (N, M)
    assert sysm.N_lift == (N if encoding == "signed" else 2 * N)
    x = torch.randn(5, N, dtype=F64, device=device)
    z = sysm.lift(x)
    C = sysm.effective_matrix(complex=True)
    W_opt = sysm.effective_matrix()
    assert C.shape == (M, sysm.N_lift) and C.dtype == C128
    assert W_opt.dtype == F64 and torch.equal(W_opt, C.real)
    assert C.abs().max() > 1e-4                                    # non-trivial coupling (the test has teeth)
    # chunking does not change the probes
    assert (sysm.effective_matrix(complex=True, chunk=1) - C).abs().max() < 1e-14
    y = sysm(z)
    assert y.shape == (5, M) and y.dtype == F64
    assert (y - z @ W_opt.T).abs().max() < 1e-12                    # linear in z, complex128 rounding ~1e-16
    c = sysm(z, return_complex=True)
    assert (c - z.to(C128) @ C.T).abs().max() < 1e-12
    u = sysm.field_out(z)
    assert u.shape == (5, cfg.n, cfg.n)
    assert (sysm.detector(u, return_complex=True) - c).abs().max() < 1e-12
    # lifting: the lifted target reproduces W x exactly
    Wl = sysm.target_lift(W.to(device))
    assert Wl.shape == (M, sysm.N_lift)
    assert (z @ Wl.T - x @ W.to(device).T).abs().max() < 1e-12
    # efficiency: 0 <= eta_signal <= eta <= eta_plane <= 1 (Bessel + passivity; +1e-12 rounding slack)
    eff = sysm.efficiency(z)
    assert {"eta", "eta_signal", "eta_plane"} <= set(eff)
    assert 0.0 <= eff["eta_signal"] <= eff["eta"] + 1e-12 <= eff["eta_plane"] + 2e-12 <= 1.0 + 3e-12
    if arch == "B":
        assert eff["eta_sigma_mask"] <= eff["eta_sigma_spots"] + 1e-12 <= 1.0 + 2e-12
        assert eff["eta_plane"] <= eff["eta_sigma_mask"] + 1e-12       # nothing after the mask adds power
    # phases, quantisation and checkpoint hooks reach every stack
    stacks = sysm.plate_stacks()
    params = sysm.phase_parameters()
    assert len(params) == len(stacks) >= 1 and all(p is s.phases for p, s in zip(params, stacks))
    sysm.set_quant_beta(0.25)
    assert all(s.beta == 0.25 for s in stacks)
    sysm.set_grad_checkpoint(True)
    assert all(s.grad_checkpoint for s in stacks)
    lv = sysm.quantized_levels()
    assert len(lv) == len(stacks)
    for q, s in zip(lv, stacks):
        assert q.dtype == torch.uint8 and q.shape == (s.K, cfg.P, cfg.P) and int(q.max()) < 8
    d = sysm.describe()
    json.dumps(d)
    assert d["arch"] == arch and d["N"] == N and d["M"] == M and d["N_lift"] == sysm.N_lift
    assert d["K"] == sum(s.K for s in stacks)
    assert d["free_phases_per_weight"] == pytest.approx(d["K"] * cfg.P ** 2 / (M * N))


@pytest.mark.parametrize("arch", ARCH_CASES)
def test_protocol_with_device_draw(make_cfg, arch, device):
    cfg = make_cfg(P=8, K=2, levels=8, d_rel=0.8)
    sysm = _build(arch, cfg, 3, 4, device, W=_W(3, 4, 2))
    draw = _draw_for(sysm)
    C = sysm.effective_matrix(draw, complex=True)
    z = torch.randn(4, sysm.N_lift, dtype=F64, device=device)
    assert (sysm(z, draw, return_complex=True) - z.to(C128) @ C.T).abs().max() < 1e-12
    assert (sysm(z, draw) - z @ C.real.T).abs().max() < 1e-12
    assert (C - sysm.effective_matrix(complex=True)).abs().max() > 1e-4    # the draw matters
    u = sysm.field_out(z, draw)
    assert (sysm.detector(u, ref_offset=draw.ref_offset, return_complex=True)
            - sysm(z, draw, return_complex=True)).abs().max() < 1e-12


@pytest.mark.parametrize("arch", ARCH_CASES)
def test_gradients_reach_every_stack(make_cfg, arch):
    cfg = make_cfg(P=8, K=2, levels=0, d_rel=0.8)
    sysm = _build(arch, cfg, 3, 4, "cpu", W=_W(3, 4, 3))
    z = torch.randn(6, sysm.N_lift, dtype=F64)
    sysm(z).pow(2).sum().backward()
    for p in sysm.phase_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0


# ------------------------------------------------------------------------------------------------
# B: SVD split
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("encoding", ["signed", "pair"])
def test_svd_sigma_mask_amplitudes_and_spot_placement(make_cfg, encoding, device):
    cfg = make_cfg(P=8, K=2, encoding=encoding)
    spectrum = [3.0, 2.0, 1.0, 0.5]
    W = _W(4, 4, 5, spectrum)
    sysm = _build("B", cfg, 4, 4, device, W=W)
    lift_factor = 1.0 if encoding == "signed" else math.sqrt(2.0)    # svd([W, -W]) = sqrt(2) svd(W)
    s = torch.tensor(spectrum, dtype=F64)
    assert torch.allclose(sysm.sigma.cpu(), lift_factor * s, rtol=0, atol=1e-12)
    a = s / s[0]
    assert torch.allclose(sysm.mask_amp.cpu(), a, rtol=0, atol=1e-14)
    # spots: the detector-style lattice of r regions, identical to a Detector with M = r
    ref_rects = lattice(4, cfg.P, cfg.out_fill, cfg.out_arrangement)
    det_rects = Detector(cfg, 4).rects
    assert [r.as_list() for r in sysm.spots.rects] == [r.as_list() for r in ref_rects] \
        == [r.as_list() for r in det_rects]
    # mask on the full grid: a_i on every sample of spot i, 0 elsewhere
    mfull = sysm.sigma_mask_full().cpu()
    os_, off = cfg.oversample, cfg.plate_offset
    expect = torch.zeros(cfg.n, cfg.n, dtype=F64)
    for i, r in enumerate(ref_rects):
        expect[off + os_ * r.r0: off + os_ * r.r1, off + os_ * r.c0: off + os_ * r.c1] = a[i]
    # values from the numerical SVD vs the exact spectrum: equal to rounding (1e-16), support exactly
    assert (mfull.to(F64) - expect).abs().max() < 1e-14
    assert torch.equal(mfull > 0, expect > 0) and int((mfull > 0).sum()) == 4 * sysm.spots.S
    d = sysm.describe()
    assert d["eta_pred"] == pytest.approx(float((a ** 2).mean()), abs=1e-14)
    assert d["eta_pred_isotropic"] == pytest.approx(float((a ** 2).sum()) / sysm.N_lift, abs=1e-14)
    assert d["mask_amplitudes"] == pytest.approx(a.tolist(), abs=1e-14)
    assert d["sigma_rects"] == [r.as_list() for r in ref_rects]
    # rank < min(M, N): r spots and the top-r ratios
    sysm2 = _build("B", cfg, 4, 4, device, W=W, rank=2)
    assert sysm2.rank == 2 and sysm2.spots.count == 2
    assert torch.allclose(sysm2.mask_amp.cpu(), a[:2], rtol=0, atol=1e-14)
    # rank is clamped to min(M, N)
    assert _build("B", cfg, 4, 4, device, W=W, rank=99).rank == 4


def test_svd_spot_table_algebra(make_cfg):
    """Spots are orthonormal flat modes: project(synth(w)) = w, energy(synth(w)) = |w|^2, and synth is the
    adjoint of project (<synth(w), u> = <w, project(u)>)."""
    cfg = make_cfg(P=8, out_arrangement="hex", out_fill=0.6)
    st = SpotTable(cfg, 5)
    g = torch.Generator().manual_seed(0)
    w = torch.complex(torch.randn(3, 5, generator=g, dtype=F64), torch.randn(3, 5, generator=g, dtype=F64))
    u = torch.complex(torch.randn(3, st.Ps, st.Ps, generator=g, dtype=F64),
                      torch.randn(3, st.Ps, st.Ps, generator=g, dtype=F64))
    assert (st.project(st.synth(w)) - w).abs().max() < 1e-14
    assert (st.energy(st.synth(w)) - w.abs() ** 2).abs().max() < 1e-14
    lhs = (st.synth(w).conj() * u).sum(dim=(-2, -1))
    rhs = (w.conj() * st.project(u)).sum(-1)
    assert (lhs - rhs).abs().max() < 1e-12
    vals = torch.arange(1, 6, dtype=F64)
    m = st.map(vals)
    assert int((m > 0).sum()) == 5 * st.S and set(m.unique().tolist()) == {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}


@pytest.mark.parametrize("with_draw", [False, True], ids=["ideal", "draw"])
def test_svd_effective_matrix_equals_dense_construction(make_cfg, with_draw, device):
    """C = D T2 diag(mask) T1 E with dense propagators, plates from PlateStack.transmission."""
    cfg = make_cfg(P=4, K=2, levels=0, d_rel=[0.4, 0.7, 0.3, 0.5])
    W = _W(3, 3, 6, [1.0, 0.6, 0.3])
    sysm = _build("B", cfg, 3, 3, device, W=W)
    draw = _draw_for(sysm) if with_draw else None
    C = sysm.effective_matrix(draw, complex=True, chunk=2)
    T1 = _dense_stack(sysm.stack1, None if draw is None else draw.for_stack(0), device)
    T2 = _dense_stack(sysm.stack2, None if draw is None else draw.for_stack(1), device)
    m = sysm.sigma_mask_full().reshape(-1).to(C128)
    E, D = _enc_det(sysm, draw, device)
    C_ref = D @ T2 @ (m[:, None] * (T1 @ E))
    assert C_ref.abs().max() > 1e-4
    assert (C - C_ref).abs().max() < 1e-10                     # exact linear algebra in complex128
    # the Sigma-plane field is the dense block 1 applied to the input
    z = torch.randn(2, 3, dtype=F64, device=device)
    with torch.no_grad():
        u_sig = sysm.sigma_field(z, draw).reshape(2, -1)
        u_msk = sysm.sigma_field(z, draw, masked=True).reshape(2, -1)
    u_ref = (T1 @ (E @ z.to(C128).T)).T
    assert (u_sig - u_ref).abs().max() < 1e-10
    assert (u_msk - m[None, :] * u_ref).abs().max() < 1e-10


def test_svd_gaps(make_cfg):
    cfg = make_cfg(P=8, K=4, d_rel=0.5, d0_rel=0.2, dK_rel=0.9)
    du = cfg.d_unit
    g1, g2 = block_gaps(cfg, 2, 2)
    assert g1 == pytest.approx([0.2 * du, 0.5 * du, 0.5 * du]) and g2 == pytest.approx([0.5 * du, 0.5 * du, 0.9 * du])
    cfg_l = make_cfg(P=8, K=2, d_rel=[0.1, 0.2, 0.3, 0.4])
    g1, g2 = block_gaps(cfg_l, 1, 1)
    assert g1 == pytest.approx([0.1 * du, 0.2 * du]) and g2 == pytest.approx([0.3 * du, 0.4 * du])
    with pytest.raises(ValueError, match="K1 \\+ K2 \\+ 2"):
        block_gaps(make_cfg(P=8, K=2, d_rel=[0.1, 0.2, 0.3]), 1, 1)
    W = _W(3, 3, 1)
    sysm = _build("B", make_cfg(P=8, K=3), 3, 3, "cpu", W=W, K1=1, K2=2, gaps1_rel=[0.3, 0.4],
                  gaps2_rel=[0.5, 0.6, 0.7])
    d = sysm.describe()
    assert d["K"] == 3 and (d["K1"], d["K2"]) == (1, 2)
    assert d["gaps1_rel"] == pytest.approx([0.3, 0.4]) and d["gaps2_rel"] == pytest.approx([0.5, 0.6, 0.7])
    assert d["gaps"] == pytest.approx([v * du for v in (0.3, 0.4, 0.5, 0.6, 0.7)])
    assert d["system_length"] == pytest.approx(2.5 * du)


def _prefit_problem(make_cfg, **params):
    cfg = make_cfg(P=8, K=4, levels=8, d_rel=1.0)
    W = _W(4, 4, 3)
    sysm = _build("B", cfg, 4, 4, "cpu", W=W, K1=2, K2=2, **params)
    return sysm, W


def test_svd_prepare_reduces_block_errors(make_cfg):
    sysm, W = _prefit_problem(make_cfg, prefit_steps=150, prefit_lr=0.1)
    Wl = sysm.target_lift(W)
    sysm.set_quant_beta(0.0)
    before = sysm.block_errors()
    err0 = metrics.matrix_rel_error(sysm.effective_matrix(), Wl)[0]
    sysm.set_quant_beta(0.7)
    sysm.prepare(Wl, None, CompileConfig(steps=300, batch=16, warmup_steps=10, seed=0), log=None)
    assert all(s.beta == 0.7 for s in sysm.plate_stacks())          # quantisation blend restored
    sysm.set_quant_beta(0.0)
    after = sysm.block_errors()
    # random plates fit nothing. Measured (CPU, complex128): block1 0.973 -> 0.282, block2 0.910 -> 0.0018,
    # weighted 0.993 -> 0.293 / 0.868 -> 0.0007, composed real-part matrix error 0.994 -> 0.147. Asserted
    # margins: 1.7x (block 1), > 50x (block 2), 2x (composed).
    assert before["block1_err"] > 0.9 and before["block2_err"] > 0.9
    assert after["block1_err"] < 0.5 * before["block1_err"]
    assert after["block1_err_w"] < 0.5 * before["block1_err_w"]
    assert after["block2_err"] < 0.2 * before["block2_err"]
    assert after["block2_err_w"] < 0.2 * before["block2_err_w"]
    assert after["block1_nonflat"] < before["block1_nonflat"]
    err1 = metrics.matrix_rel_error(sysm.effective_matrix(), Wl)[0]
    assert err1 < 0.5 * err0 and err1 < 0.3
    info = sysm.describe()["prefit"]
    assert info["method"] == "adam" and info["steps"] == 150 and info["inputs"] == "gaussian"
    json.dumps(info)
    # phase alignment: Re(C) is (near) the best real-scaled fit over all global phases
    C = sysm.effective_matrix(complex=True)
    errs = [metrics.matrix_rel_error((C * complex(math.cos(p), math.sin(p))).real, Wl)[0]
            for p in torch.linspace(0, 2 * math.pi, 73)[:-1].tolist()]
    # the alignment is estimated on 128 Gaussian samples, not on the matrix itself: allow 2% of the error
    assert err1 <= min(errs) * 1.02 + 1e-12
    assert info["align"]["real_fit_err_after"] <= info["align"]["real_fit_err_before"] + 1e-12


def test_svd_wavefront_matching_prefit(make_cfg):
    sysm, W = _prefit_problem(make_cfg, prefit="wfm")
    sysm.prepare(sysm.target_lift(W), None, CompileConfig(wfm_iters=6, probe_chunk=3), log=None)
    info = sysm.prefit_info
    assert info["steps"] == 0 and "history" not in info
    for blk in ("block1", "block2"):
        obj = [r["objective"] for r in info["wfm"][blk]]
        assert len(obj) == 6
        # every plate update is exact coordinate ascent on Re sum_j <o_j, T b_j> (all modes used):
        # non-decreasing up to 1e-12 relative rounding
        assert all(b >= a * (1 - 1e-12) for a, b in zip(obj, obj[1:]))
        assert all(0.0 < r["fidelity"] <= 1.0 + 1e-12 for r in info["wfm"][blk])
    assert info["after_wfm"]["block1_err_w"] < info["before"]["block1_err_w"]
    assert info["after_wfm"]["block2_err_w"] < info["before"]["block2_err_w"]
    # the compiler's wfm_init hook (called after prepare) only reports these records
    phases = [p.detach().clone() for p in sysm.phase_parameters()]
    recs = sysm.wfm_init(sysm.target_lift(W), CompileConfig(wfm_iters=6), None, log=None)
    assert len(recs) == 6 and recs[-1]["fidelity"] == pytest.approx(
        info["wfm"]["block1"][-1]["fidelity"] * info["wfm"]["block2"][-1]["fidelity"])
    assert all(torch.equal(a, b) for a, b in zip(phases, sysm.phase_parameters()))
    # init="wfm" selects the WFM warm start followed by Adam
    sysm2, W2 = _prefit_problem(make_cfg, prefit_steps=5)
    sysm2.prepare(W2, None, CompileConfig(init="wfm", wfm_iters=1), log=None)
    assert sysm2.prefit_info["method"] == "wfm+adam" and sysm2.prefit_info["steps"] == 5
    # wfm_init without a prior prepare runs the block WFM itself
    sysm3, W3 = _prefit_problem(make_cfg)
    before = [p.detach().clone() for p in sysm3.phase_parameters()]
    recs3 = sysm3.wfm_init(W3, CompileConfig(wfm_iters=2), None, log=None)
    assert len(recs3) == 2 and not torch.equal(before[0], sysm3.stack1.phases)


@pytest.mark.parametrize("encoding", ["signed", "pair"])
def test_svd_prepare_uses_activations(make_cfg, encoding, device):
    cfg = make_cfg(P=8, K=4, levels=8, d_rel=1.0, encoding=encoding)
    W = _W(4, 4, 3)
    sysm = _build("B", cfg, 4, 4, device, W=W, K1=2, K2=2, prefit="wfm+adam", prefit_steps=3)
    X = (torch.randn(64, 4, dtype=F64) * torch.tensor([3.0, 1.0, 0.3, 0.1], dtype=F64)).to(device)
    lines: List[str] = []
    sysm.prepare(W.to(device), X, CompileConfig(objective="activation", wfm_iters=1),
                 log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    info = sysm.prefit_info
    assert info["inputs"] == "activations" and info["steps"] == 3 and len(info["wfm"]["block1"]) == 1
    assert lines and "arch B prefit" in lines[-1]
    assert all(math.isfinite(v) for v in info["after"].values())
    assert sysm.phase_parameters()[0].device.type == torch.device(device).type


def test_svd_prepare_reports_spectrum_mismatch(make_cfg):
    """A target whose singular-value ratios differ from the Sigma mask is reported; the mask is kept."""
    sysm, W = _prefit_problem(make_cfg, prefit_steps=2)
    mask = sysm.mask_amp.clone()
    lines: List[str] = []
    sysm.prepare(2.0 * W + _W(4, 4, 9), None, CompileConfig(), log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    assert any("differs from the Sigma mask" in s for s in lines)
    assert torch.equal(sysm.mask_amp, mask)


# ------------------------------------------------------------------------------------------------
# D: Fourier masks
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [6, 7, 8])
def test_centred_dft_matches_dense_formula(n, device):
    g = torch.Generator().manual_seed(n)
    u = torch.complex(torch.randn(3, n, n, generator=g, dtype=F64), torch.randn(3, n, n, generator=g, dtype=F64))
    u = u.to(device)
    F1 = dft_matrix(n, device=device)
    F2 = torch.kron(F1, F1)
    ref = (F2 @ u.reshape(3, -1).T).T.reshape(3, n, n)
    assert (centred_dft(u) - ref).abs().max() < 1e-12
    ref2 = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(u, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
    assert (centred_dft(u) - ref2).abs().max() < 1e-12
    assert (centred_dft(centred_dft(u), inverse=True) - u).abs().max() < 1e-12      # unitary inverse
    assert (F1 @ dft_matrix(n, inverse=True, device=device) - torch.eye(n, dtype=C128, device=device)).abs().max() < 1e-12
    # F^2 is the point reflection about the centre c = n // 2
    c = n // 2
    idx = (2 * c - torch.arange(n, device=device)) % n
    assert (centred_dft(centred_dft(u)) - u[:, idx][:, :, idx]).abs().max() < 1e-12


@pytest.mark.parametrize("n", [7, 8])
def test_dft_segment_boxes_adjoint_and_gradcheck(n):
    in_box, out_box = (2, 6, 1, 5), (3, 7, 0, 4)
    g = torch.Generator().manual_seed(1)
    u = torch.complex(torch.randn(2, 4, 4, generator=g, dtype=F64), torch.randn(2, 4, 4, generator=g, dtype=F64))
    v = torch.complex(torch.randn(2, 4, 4, generator=g, dtype=F64), torch.randn(2, 4, 4, generator=g, dtype=F64))
    full = torch.zeros(2, n, n, dtype=C128)
    full[:, 2:6, 1:5] = u
    ref = centred_dft(full)[:, 3:7, 0:4]
    out = dft_segment(u, n, in_box, out_box)
    assert (out - ref).abs().max() < 1e-13
    # adjoint: <v, A u> = <A^H v, u> with A^H = the inverse segment with boxes swapped
    lhs = (v.conj() * out).sum()
    rhs = (dft_segment(v, n, out_box, in_box, inverse=True).conj() * u).sum()
    assert abs(complex(lhs - rhs)) < 1e-12
    uu = u[:1, :3, :3].clone().requires_grad_(True)               # small Jacobian: gradcheck cost ~ numel^2
    small_in = (2, 5, 1, 4)
    for inv in (False, True):
        fn = lambda t: dft_segment(t, n, small_in, out_box, inverse=inv)    # noqa: E731
        assert torch.autograd.gradcheck(fn, (uu,))
        assert torch.autograd.gradgradcheck(fn, (uu,))


@pytest.mark.parametrize("K", [1, 2, 3])
def test_fourier_zero_phases_equal_pure_dft_chain(make_cfg, K, device):
    """With zero phases every mask is the bare aperture A (1 on the plate region): C = D F A F ... A F E,
    built here from the dense centred-DFT formula (independent of torch.fft)."""
    cfg = make_cfg(P=4, K=K, levels=0)
    sysm = _build("D", cfg, 3, 3, device, init="zeros")
    n = cfg.n
    F2 = torch.kron(dft_matrix(n, device=device), dft_matrix(n, device=device))
    A = torch.zeros(n, n, dtype=C128, device=device)
    o, Ps = cfg.plate_offset, cfg.plate_samples
    A[o:o + Ps, o:o + Ps] = 1.0
    T = F2
    for _ in range(K):
        T = F2 @ (A.reshape(-1)[:, None] * T)
    E, D = _enc_det(sysm, None, device)
    C_ref = D @ T @ E
    C = sysm.effective_matrix(complex=True)
    assert C_ref.abs().max() > 1e-3
    assert (C - C_ref).abs().max() < 1e-12


@pytest.mark.parametrize("with_draw", [False, True], ids=["ideal", "draw"])
def test_fourier_dense_construction_with_masks(make_cfg, with_draw, device):
    cfg = make_cfg(P=4, K=2, levels=8)
    sysm = _build("D", cfg, 3, 4, device)
    draw = _draw_for(sysm) if with_draw else None
    n = cfg.n
    F2 = torch.kron(dft_matrix(n, device=device), dft_matrix(n, device=device))
    T = F2
    for k in range(sysm.K):
        t = sysm.masks.transmission(k, draw).reshape(-1)
        T = F2 @ (t[:, None] * T)
    E, D = _enc_det(sysm, draw, device)
    C_ref = D @ T @ E
    assert (sysm.effective_matrix(draw, complex=True) - C_ref).abs().max() < 1e-12


def test_fourier_k1_is_a_convolution(make_cfg):
    """K = 1: u_out = F t F u0 is shift-invariant up to the point reflection (G roll_s = roll_{-s} G), and
    equals the explicit correlation u_out[m] = (1/n) sum_k h[m + k - c] u0[k] with h = F t (indices mod n)."""
    cfg = make_cfg(P=4, K=1, levels=0)
    sysm = _build("D", cfg, 3, 3, "cpu")
    n, c = cfg.n, cfg.n // 2
    g = torch.Generator().manual_seed(2)
    u = torch.complex(torch.randn(n, n, generator=g, dtype=F64), torch.randn(n, n, generator=g, dtype=F64))
    G = lambda f: sysm.propagate_field(f)    # noqa: E731
    out = G(u)
    for s in [(1, 0), (0, 3), (2, -5), (7, 4)]:
        assert (G(torch.roll(u, s, dims=(0, 1))) - torch.roll(out, (-s[0], -s[1]), dims=(0, 1))).abs().max() < 1e-12
    h = centred_dft(sysm.masks.transmission(0))
    m = torch.arange(n)
    idx = (m[:, None] + m[None, :] - c) % n                        # [m, k] -> m + k - c (mod n)
    Hrow = h[idx][:, :, idx]                                        # Hrow[m1, k1, m2, k2] = h[m1+k1-c, m2+k2-c]
    ref = torch.einsum("akbl,kl->ab", Hrow, u) / n
    assert (out - ref).abs().max() < 1e-12
    # K = 2 breaks shift invariance (so the K = 1 check has teeth)
    sysm2 = _build("D", make_cfg(P=4, K=2, levels=0), 3, 3, "cpu")
    out2 = sysm2.propagate_field(u)
    dev2 = (sysm2.propagate_field(torch.roll(u, (1, 0), dims=(0, 1))) - torch.roll(out2, (-1, 0), dims=(0, 1)))
    assert dev2.abs().max() > 1e-2 * out2.abs().max()


def test_fourier_draws_gap_ignored_wavelength_scales_mask_phase(make_cfg):
    cfg = make_cfg(P=8, K=2, levels=0)
    sysm = _build("D", cfg, 3, 4, "cpu")
    C0 = sysm.effective_matrix(complex=True)
    assert torch.equal(sysm.effective_matrix(DeviceDraw(gap_scale=torch.tensor([1.05, 0.9, 1.1])), complex=True), C0)
    wl = cfg.wavelength * 1.01
    Cw = sysm.effective_matrix(DeviceDraw(wavelength=wl), complex=True)
    ref = _build("D", cfg, 3, 4, "cpu")
    with torch.no_grad():
        ref.masks.phases.copy_(torch.remainder(sysm.masks.phases, 2 * math.pi) * (cfg.wavelength / wl))
    assert (Cw - ref.effective_matrix(complex=True)).abs().max() < 1e-12
    assert (Cw - C0).abs().max() > 1e-4


def test_fourier_wfm_init(make_cfg):
    cfg = make_cfg(P=8, K=2, levels=8)
    W = _W(4, 4, 12)
    sysm = _build("D", cfg, 4, 4, "cpu", init="zeros")
    Wl = sysm.target_lift(W)
    sysm.set_quant_beta(0.0)
    C0 = sysm.effective_matrix(complex=True)
    sysm.set_quant_beta(0.4)
    recs = sysm.wfm_init(Wl, CompileConfig(wfm_iters=6), torch.Generator().manual_seed(0), log=None)
    assert sysm.masks.beta == 0.4                                    # quantisation blend restored
    obj = [r["objective"] for r in recs]
    assert len(recs) == 6 and [r["sweep"] for r in recs] == list(range(1, 7))
    # exact coordinate ascent over all 4 modes: non-decreasing up to 1e-12 relative rounding
    assert all(b >= a * (1 - 1e-12) for a, b in zip(obj, obj[1:]))
    assert 0.0 < recs[-1]["fidelity"] <= 1.0 + 1e-12
    sysm.set_quant_beta(0.0)
    C1 = sysm.effective_matrix(complex=True)
    # the objective is the correlation <W_lift, Re C>_F / s0, which WFM raises from the zero-phase start
    corr = lambda C: float((Wl * C.real).sum())                     # noqa: E731
    assert corr(C1) > corr(C0)
    s0 = float(torch.linalg.vector_norm(Wl, dim=0).max())
    assert corr(C1) / s0 == pytest.approx(obj[-1], rel=1e-10)


def test_fourier_describe_and_adjoint_planes(make_cfg):
    cfg = make_cfg(P=8, K=3, levels=0)
    sysm = _build("D", cfg, 3, 4, "cpu")
    d = sysm.describe()
    assert d["focal_length"] == pytest.approx(cfg.n * cfg.dx ** 2 / cfg.wavelength, rel=1e-14)
    assert d["focal_length"] == pytest.approx(cfg.d_unit, rel=1e-14)        # pad_factor == oversample == 2
    assert d["lenses"] == 4 and d["system_length"] == pytest.approx(8 * d["focal_length"])
    assert d["mask_na"] == pytest.approx(cfg.wavelength * cfg.plate_samples / (2 * cfg.n * cfg.dx))
    # <v_out, u_out> = <g_k, u_k> for every mask k (u_k = t_k F u_{k-1})
    g = torch.Generator().manual_seed(4)
    n = cfg.n
    u0 = torch.complex(torch.randn(n, n, generator=g, dtype=F64), torch.randn(n, n, generator=g, dtype=F64))
    v = torch.complex(torch.randn(n, n, generator=g, dtype=F64), torch.randn(n, n, generator=g, dtype=F64))
    with torch.no_grad():
        planes = sysm.forward_planes(u0)
        assert len(planes) == 4 and (planes[-1] - sysm.propagate_field(u0)).abs().max() < 1e-12
        gk = sysm.backward_planes(v)
        lhs = complex((v.conj() * planes[-1]).sum())
        for k in range(3):
            u_k = planes[k] * sysm.masks.transmission(k)
            assert abs(complex((gk[k].conj() * u_k).sum()) - lhs) < 1e-12


# ------------------------------------------------------------------------------------------------
# C: low-rank + residual
# ------------------------------------------------------------------------------------------------

def test_lowrank_split_plain():
    W = _W(6, 5, 1)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    full = lowrank_split(W, 5)
    assert (full.W_r - W).abs().max() < 1e-12 and full.R.abs().max() < 1e-12 and full.energy == pytest.approx(1.0)
    sp = lowrank_split(W, 2)
    assert (sp.W_r - (U[:, :2] * S[:2]) @ Vh[:2]).abs().max() < 1e-12
    assert (sp.W_r + sp.R - W).abs().max() < 1e-14
    assert sp.energy == pytest.approx(float((S[:2] ** 2).sum() / (S ** 2).sum()), rel=1e-12)
    z = lowrank_split(W, 0)
    assert z.rank == 0 and torch.equal(z.W_r, torch.zeros_like(W)) and torch.equal(z.R, W)
    assert lowrank_split(W, 99).rank == 5


def test_lowrank_split_activation_aware_is_optimal():
    """W_r = U_r U_r^T W (U_r from svd(W Sigma_x^{1/2})) minimises E||(W - W_r) x||^2 over rank-r matrices."""
    g = torch.Generator().manual_seed(5)
    M, N, r = 6, 8, 2
    W = torch.randn(M, N, generator=g, dtype=F64)
    mix = torch.randn(N, N, generator=g, dtype=F64) * torch.logspace(0, -2, N, dtype=F64)[None, :]
    X = torch.randn(4000, N, generator=g, dtype=F64) @ mix.T
    Sx = hessian(X)

    def act_err(Wr):
        Dm = W - Wr
        return float(torch.trace(Dm @ Sx @ Dm.T))

    aa = lowrank_split(W, r, X)
    plain = lowrank_split(W, r)
    assert torch.linalg.matrix_rank(aa.W_r) == r
    assert act_err(aa.W_r) < act_err(plain.W_r)
    # Eckart-Young in the Sigma_x norm: the optimum equals the squared tail of svd(W Sigma_x^{1/2})
    ev, Q = torch.linalg.eigh(Sx)
    A = W @ (Q * ev.clamp_min(0).sqrt()) @ Q.T
    tail = float((torch.linalg.svdvals(A)[r:] ** 2).sum())
    assert act_err(aa.W_r) == pytest.approx(tail, rel=1e-9)
    # random rank-r competitors are never better
    for _ in range(20):
        Q_r, _ = torch.linalg.qr(torch.randn(M, r, generator=g, dtype=F64))
        B = torch.randn(r, N, generator=g, dtype=F64)
        assert act_err(Q_r @ B) >= tail * (1 - 1e-12)
        assert act_err(Q_r @ Q_r.T @ W) >= tail * (1 - 1e-12)
    # isotropic activations: same subspace as the plain SVD split
    Xi = torch.linalg.qr(torch.randn(N, N, generator=g, dtype=F64))[0] * math.sqrt(N)
    assert (lowrank_split(W, r, Xi).W_r - plain.W_r).abs().max() < 1e-10


def test_quantize_residual_methods():
    W = _W(8, 160, 2).to(torch.float32)
    assert torch.equal(quantize_residual(W, 4, "rtn"), quantize_rtn(W, 4))
    assert torch.equal(quantize_residual(W, 0, "rtn"), torch.zeros_like(W))
    assert torch.equal(quantize_residual(W, None, "gptq"), torch.zeros_like(W))
    # GPTQ with an identity Hessian applies no OBS compensation (U = I / sqrt(1 + damp)): RTN
    assert torch.allclose(quantize_residual(W, 3, "gptq"), quantize_rtn(W, 3), rtol=0, atol=1e-6)
    X = torch.randn(256, 160, generator=torch.Generator().manual_seed(1))
    assert torch.equal(quantize_residual(W, 3, "gptq", X), quantize_gptq(W, hessian(X), 3))
    with pytest.raises(ValueError):
        quantize_residual(W, 3, "awq")


class _IdealOptics(nn.Module):
    """Local stand-in for a compiled optical system with a fixed complex effective matrix C (M, N_lift)."""

    arch = "A"

    def __init__(self, C: torch.Tensor, encoding: str, N: int):
        super().__init__()
        self.register_buffer("C", C)
        self.M, self.N_lift = (int(v) for v in C.shape)
        self.N = N
        self._lift, self._tlift = lift_fns(encoding, N)
        self.phi = nn.Parameter(torch.zeros(1, 2, 2, dtype=F64))

    def lift(self, x):
        return self._lift(x)

    def target_lift(self, W):
        return self._tlift(W)

    def forward(self, z, draw=None, return_complex=False):
        c = z.to(self.C.dtype) @ self.C.T
        return c if return_complex else c.real

    def field_out(self, z, draw=None):
        raise NotImplementedError

    @torch.no_grad()
    def effective_matrix(self, draw=None, complex=False, chunk=64):
        return self.C.clone() if complex else self.C.real.clone()

    def efficiency(self, z, draw=None, chunk=64):
        return {"eta": 0.5, "eta_signal": 0.25, "eta_plane": 0.75}

    def phase_parameters(self):
        return [self.phi]

    def plate_stacks(self):
        return []

    def set_quant_beta(self, beta):
        pass

    def set_grad_checkpoint(self, on):
        pass

    def quantized_levels(self):
        return [torch.zeros(1, 2, 2, dtype=torch.uint8)]

    def describe(self):
        return {"arch": "A", "K": 1, "free_phases_per_weight": 1.0}


def _standin(perturb: float = 0.0, scale: float = 2.5, imag: float = 0.3, calls: Optional[list] = None) -> Callable:
    """compile_fn stand-in: optics with C = (lift(W_r) + perturb * noise) / scale + i * imag * noise'."""

    def fn(W_r, optics, ccfg, X_train=None, X_eval=None, arch="A", arch_params=None, noise=None,
           baseline_err=None, device=None, run_dir=None, log=print):
        if calls is not None:
            calls.append({"arch": arch, "arch_params": arch_params, "baseline_err": baseline_err, "W_r": W_r})
        N = W_r.shape[1]
        _, tl = lift_fns(optics.encoding, N)
        T = tl(W_r.to(F64))
        g = torch.Generator().manual_seed(42)
        E = perturb * torch.randn(T.shape, generator=g, dtype=F64) * float(T.norm()) / math.sqrt(T.numel())
        Im = imag * torch.randn(T.shape, generator=g, dtype=F64) * float(T.norm()) / math.sqrt(T.numel()) / scale
        C = torch.complex((T + E) / scale, Im)
        return types.SimpleNamespace(system=_IdealOptics(C, optics.encoding, N), W_opt=C.real.clone(), C_opt=C,
                                     scale=scale, metrics={"matrix_err": 0.1, "eta": 0.5, "eta_signal": 0.25,
                                                           "eta_plane": 0.75, "imag_frac": 0.2},
                                     history=[{"step": 0, "matrix_err": 0.3}, {"step": 7, "matrix_err": 0.1}],
                                     pruned=False)

    return fn


def _never(*a, **k):
    raise AssertionError("the optical compile must not run for rank 0")


@pytest.mark.parametrize("encoding", ["signed", "pair"])
def test_compile_lowrank_full_rank_8bit_is_tiny(make_cfg, encoding):
    cfg = make_cfg(P=8, encoding=encoding)
    W = _W(6, 5, 3).to(torch.float32)
    X = torch.randn(200, 5, generator=torch.Generator().manual_seed(3))
    res = compile_lowrank(W, cfg, CompileConfig(objective="matrix"), X_eval=X, rank=5, residual_bits=8,
                          compile_fn=_standin(), log=None)
    m = res.metrics
    # rank = full: W_r = W and R ~ 1e-15. W_r reaches the compiler in W's dtype (float32), so the exact
    # stand-in optics reproduces W to float32 rounding (~6e-8 relative); asserted < 1e-6
    assert m["matrix_err"] < 1e-6 and m["act_err"] < 1e-6
    assert m["rank"] == 5 and m["rank_frac"] == 1.0
    assert isinstance(res.system, LowRankResidualSystem) and missing_protocol(res.system) == []
    Wl = res.system.target_lift(W.to(F64))
    # the device in optical units times its deployed scale is the hybrid (stand-in scale 2.5 -> gain ~2.5)
    assert res.scale == pytest.approx(2.5, rel=1e-6)
    assert metrics.matrix_rel_error(res.scale * res.system.effective_matrix(), Wl, fit_scale=False)[0] < 1e-6


@pytest.mark.parametrize("encoding", ["signed", "pair"])
@pytest.mark.parametrize("bits", [2, 4])
def test_compile_lowrank_rank0_equals_rtn(make_cfg, encoding, bits):
    cfg = make_cfg(P=8, encoding=encoding)
    W = _W(6, 140, 4).to(torch.float32)                         # 140 = 128 + 12: a partial g128 group
    X = torch.randn(300, 140, generator=torch.Generator().manual_seed(4))
    res = compile_lowrank(W, cfg, CompileConfig(objective="activation"), X_train=X, X_eval=X, rank=0,
                          residual_bits=bits, compile_fn=_never, log=None)
    Wq = quantize_rtn(W, bits)
    e_fro = metrics.matrix_rel_error(Wq, W, fit_scale=False)[0]
    e_act = metrics.act_rel_error(Wq, W, X, fit_scale=False)[0]
    m = res.metrics
    assert m["matrix_err"] == pytest.approx(e_fro, rel=1e-12)
    assert m["act_err"] == pytest.approx(e_act, rel=1e-12)
    assert m["residual_matrix_err"] == pytest.approx(e_fro, rel=1e-12)
    assert m["optical_matrix_err"] is None and m["eta"] is None
    if encoding == "pair":                                           # purely digital: no common mode
        assert m["matrix_err_signed"] == pytest.approx(e_fro, rel=1e-12) and m["common_mode"] == 0.0
    assert m["digital_bits_per_weight"] == pytest.approx(storage_bits_per_weight(bits, 128, 140))
    sysm = res.system
    assert sysm.optical is None and sysm.phase_parameters() == [] and sysm.plate_stacks() == []
    assert missing_protocol(sysm) == []
    assert res.scale == 1.0 and sysm.scale() == 1.0                  # no optics: outputs in weight units
    lift, tlift = lift_fns(encoding, 140)
    assert torch.equal(sysm.effective_matrix(), tlift(Wq).to(F64))     # residual stored in cfg's float64
    z = lift(X[:5])
    assert (sysm(z) - X[:5] @ Wq.T).abs().max() < 1e-4            # float32 matmul rounding
    assert math.isnan(sysm.efficiency(z)["eta"])
    json.dumps(sysm.describe())


@pytest.mark.parametrize("encoding", ["signed", "pair"])
@pytest.mark.parametrize("gain", ["global", "per_channel"])
def test_compile_lowrank_combination_maths_exact(make_cfg, encoding, gain):
    cfg = make_cfg(P=8, encoding=encoding)
    M, N, r, bits = 6, 9, 3, 3
    W = _W(M, N, 5)
    X = torch.randn(120, N, generator=torch.Generator().manual_seed(5), dtype=F64)
    calls: list = []
    res = compile_lowrank(W, cfg, CompileConfig(objective="matrix", gain=gain), X_train=X, X_eval=X, rank=r,
                          residual_bits=bits, compile_fn=_standin(perturb=0.2, calls=calls), log=None)
    m = res.metrics
    lift, tlift = lift_fns(encoding, N)
    sp = lowrank_split(W, r)
    assert torch.allclose(calls[0]["W_r"], sp.W_r, atol=1e-12)
    Rq = quantize_rtn(sp.R, bits)
    assert torch.equal(res.residual, Rq)
    C_in = res.inner.C_opt
    P = C_in.real                                                    # optical W_opt (M, N_lift)
    Wl, Rl, Wrl = tlift(W), tlift(Rq), tlift(sp.W_r)
    per = gain == "per_channel"

    def fit(Pm, Tm):           # outputs as columns: (batch, M)
        return metrics.per_channel_scale(Pm, Tm) if per else metrics.optimal_scale(Pm, Tm)

    # matrix metric: s = <P, T - D> / <P, P> (per output row for per-channel), digital gain 1
    s = fit(P.T, (Wl - Rl).T)
    s_rows = s[:, None] if per else s
    e_ref = float(torch.linalg.norm(s_rows * P + Rl - Wl) / torch.linalg.norm(Wl))
    assert m["matrix_err"] == pytest.approx(e_ref, rel=1e-12)
    s_o = fit(P.T, Wl.T)
    s_o_rows = s_o[:, None] if per else s_o
    assert m["optical_matrix_err"] == pytest.approx(
        float(torch.linalg.norm(s_o_rows * P - Wl) / torch.linalg.norm(Wl)), rel=1e-12)
    s_f = fit(P.T, Wrl.T)
    s_f_rows = s_f[:, None] if per else s_f
    assert m["optical_fit_matrix_err"] == pytest.approx(
        float(torch.linalg.norm(s_f_rows * P - Wrl) / torch.linalg.norm(Wrl)), rel=1e-12)
    assert m["residual_matrix_err"] == pytest.approx(float(torch.linalg.norm(Rq - W) / torch.linalg.norm(W)), rel=1e-12)
    assert m["contrib_optical_matrix"] == pytest.approx(
        float(torch.linalg.norm(s_rows * P - Wrl) / torch.linalg.norm(Wl)), rel=1e-12)
    assert m["contrib_residual_matrix"] == pytest.approx(
        float(torch.linalg.norm(Rq - sp.R) / torch.linalg.norm(W)), rel=1e-12)
    # pair encoding: the signed-equivalent part s (A - B)/2 + R_q and the common mode s (A + B)/2
    if encoding == "pair":
        sA, sB = s_rows * P[:, :N], s_rows * P[:, N:]
        assert m["matrix_err_signed"] == pytest.approx(
            float(torch.linalg.norm(0.5 * (sA - sB) + Rq - W) / torch.linalg.norm(W)), rel=1e-12)
        assert m["common_mode"] == pytest.approx(float(torch.linalg.norm(0.5 * (sA + sB)) / torch.linalg.norm(W)),
                                                 rel=1e-12)
    else:
        assert "matrix_err_signed" not in m
    # activation metric on X_eval: s fitted on the activation outputs
    Z = lift(X)
    Pa, Da, Ta = Z @ P.T, X @ Rq.T, X @ W.T
    sa = fit(Pa, Ta - Da)
    assert m["act_err"] == pytest.approx(float(torch.linalg.norm(Pa * sa + Da - Ta) / torch.linalg.norm(Ta)),
                                         rel=1e-12)
    # deployed gain (matrix objective) == the matrix-metric gain; the device in optical units is
    # C_inner + lift(R_q) / g with deployed scale g (non-zero gains: sigma == g exactly)
    s_dep = res.system.optical_gain.to(F64)
    sig = res.system.out_scale.to(F64)
    assert torch.allclose(s_dep, torch.as_tensor(s, dtype=F64), rtol=1e-14, atol=0)
    assert torch.equal(sig, s_dep)
    rows = (lambda t: t[:, None]) if per else (lambda t: t)       # noqa: E731
    C_hyb = res.system.effective_matrix(complex=True)
    C_ref = C_in + Rl / rows(sig)
    assert (C_hyb - C_ref).abs().max() < 1e-12
    assert (res.C_opt - C_ref).abs().max() < 1e-12 and torch.equal(res.W_opt, res.C_opt.real)
    scale = torch.as_tensor(res.scale, dtype=F64)
    assert torch.equal(scale, sig) and m["scale"] == pytest.approx(sig.tolist() if per else float(sig))
    # physical output sigma * W_opt == g P + lift(R_q), and its error is the reported hybrid matrix_err
    assert (rows(scale) * res.W_opt - (rows(s_dep) * P + Rl)).abs().max() < 1e-12
    assert metrics.matrix_rel_error(rows(scale) * res.W_opt, Wl, fit_scale=False)[0] == pytest.approx(
        m["matrix_err"], rel=1e-12)
    z = lift(X[:7])
    assert (res.system(z) - z @ C_ref.real.T).abs().max() < 1e-12
    assert (res.system(z, return_complex=True) - z.to(C128) @ C_ref.T).abs().max() < 1e-12
    # merged metadata and history
    assert m["eta"] == 0.5 and m["optical"]["matrix_err"] == 0.1 and m["inner_arch"] == "A"
    assert [h.get("optical_fit_matrix_err") for h in res.history[:2]] == [0.3, 0.1]
    assert res.history[-1]["stage"] == "hybrid" and res.history[-1]["matrix_err"] == m["matrix_err"]
    assert res.history[-1]["step"] == 7
    json.dumps({k: v for k, v in m.items() if not isinstance(v, torch.Tensor)}, default=str)


def test_compile_lowrank_activation_objective_fits_gain_on_train(make_cfg):
    cfg = make_cfg(P=8)
    W = _W(5, 6, 6)
    Xt = torch.randn(150, 6, generator=torch.Generator().manual_seed(7), dtype=F64) * torch.linspace(2, 0.2, 6, dtype=F64)
    res = compile_lowrank(W, cfg, CompileConfig(objective="activation"), X_train=Xt, rank=2, residual_bits=4,
                          compile_fn=_standin(perturb=0.3), log=None)
    P = res.inner.C_opt.real
    Rq = res.residual
    s_ref = metrics.optimal_scale(Xt @ P.T, Xt @ W.T - Xt @ Rq.T)
    assert float(res.system.optical_gain) == pytest.approx(s_ref, rel=1e-13)
    assert res.scale == pytest.approx(s_ref, rel=1e-13)
    assert res.metrics["act_err"] is None                          # no X_eval


@pytest.mark.parametrize("encoding", ["signed", "pair"])
def test_systems_survive_torch_save(make_cfg, encoding):
    """The runner caches compile results with torch.save: every system must pickle and reload identically."""
    cfg = make_cfg(P=8, K=2, levels=8, encoding=encoding)
    W = _W(3, 4, 14)
    res = compile_lowrank(W, cfg, CompileConfig(objective="matrix"), rank=2, residual_bits=4,
                          compile_fn=_standin(perturb=0.1), log=None)
    b = _build("B", cfg, 3, 4, "cpu", W=W)
    b.prepare(W, None, CompileConfig(steps=4, batch=4), log=None)
    for sysm in (b, _build("D", cfg, 3, 4, "cpu"), res.system):
        buf = io.BytesIO()
        torch.save({"system": sysm}, buf)
        buf.seek(0)
        back = torch.load(buf, weights_only=False)["system"]
        assert torch.equal(back.effective_matrix(complex=True), sysm.effective_matrix(complex=True))
        assert json.dumps(back.describe(), sort_keys=True) == json.dumps(sysm.describe(), sort_keys=True)


def test_lowrank_system_zero_gain_output(make_cfg):
    """An output whose optical gain is 0 stays in weight units (sigma = 1) and remains exact."""
    cfg = make_cfg(P=8)
    M, N = 3, 4
    g = torch.Generator().manual_seed(8)
    C = torch.complex(torch.randn(M, N, generator=g, dtype=F64), torch.randn(M, N, generator=g, dtype=F64))
    R = torch.randn(M, N, generator=g, dtype=F64)
    gain = torch.tensor([2.0, 0.0, -0.5], dtype=F64)
    sysm = LowRankResidualSystem(cfg, N, M, _IdealOptics(C, "signed", N), R, gain, rank=2, residual_bits=4)
    sig = sysm.out_scale
    assert torch.equal(sig, torch.tensor([2.0, 1.0, -0.5], dtype=F64))
    phys = sig[:, None] * sysm.effective_matrix(complex=True)
    assert (phys - (gain[:, None] * C + R)).abs().max() < 1e-14
    z = torch.randn(5, N, generator=g, dtype=F64)
    assert (sig * sysm(z) - z @ (gain[:, None] * C.real + R).T).abs().max() < 1e-13
    assert torch.equal(sysm.scale(), sig)
    with pytest.raises(ValueError):
        LowRankResidualSystem(cfg, N, M, _IdealOptics(C, "signed", N), R, torch.ones(2), rank=2, residual_bits=4)


def test_compile_lowrank_feedback_mode_cancels_optical_error(make_cfg):
    cfg = make_cfg(P=8)
    W = _W(8, 12, 7)
    common = dict(rank=4, residual_bits=8, compile_fn=_standin(perturb=0.3), log=None)
    low = compile_lowrank(W, cfg, CompileConfig(objective="matrix"), **common)
    fb = compile_lowrank(W, cfg, CompileConfig(objective="matrix"), residual_mode="feedback", **common)
    # lowrank mode keeps the optical error (~0.3 of the rank-4 part); feedback leaves only the 8-bit
    # quantisation error of the residual (~1e-3). Measured ratio ~100; asserted 20.
    assert fb.metrics["matrix_err"] < low.metrics["matrix_err"] / 20
    assert fb.metrics["residual_mode"] == "feedback"
    # the feedback residual is W - s_in W_opt_signed, quantised
    s_in = 2.5
    R_fb = W - s_in * fb.inner.C_opt.real
    assert torch.equal(fb.residual, quantize_rtn(R_fb, 8))


def test_compile_lowrank_arguments(make_cfg):
    cfg = make_cfg(P=8)
    W = _W(4, 4, 8)
    calls: list = []
    compile_lowrank(W, cfg, CompileConfig(objective="matrix"), rank=2, residual_bits=4, inner_arch="svd",
                    K1=1, K2=1, baseline_err=0.1, compile_fn=_standin(calls=calls), log=None)
    c = calls[0]
    assert c["arch"] == "B" and c["arch_params"] == {"K1": 1, "K2": 1, "rank": 2}
    sp = lowrank_split(W, 2)
    # pruning baseline rescaled by ||W|| / ||W_r||
    assert c["baseline_err"] == pytest.approx(0.1 * float(W.norm() / sp.W_r.norm()), rel=1e-12)
    calls.clear()
    compile_lowrank(W, cfg, CompileConfig(objective="matrix"), rank=2, residual_bits=4, baseline_err=0.1,
                    residual_mode="feedback", compile_fn=_standin(calls=calls), log=None)
    assert calls[0]["baseline_err"] is None
    with pytest.raises(ValueError, match="unknown keyword"):
        compile_lowrank(W, cfg, rank=2, K1=1, compile_fn=_standin(), log=None)         # inner A takes no K1
    with pytest.raises(ValueError):
        compile_lowrank(W, cfg, rank=2, residual_mode="magic", compile_fn=_standin(), log=None)
    with pytest.raises(ValueError):
        compile_lowrank(W, cfg, rank=2, inner_arch="C", compile_fn=_standin(), log=None)


@pytest.mark.skipif(not HAVE_NOISE, reason="owc.noise is not importable yet")
@pytest.mark.parametrize("arch", ["B", "D", "C"])
def test_noise_draws_and_monte_carlo_integration(make_cfg, arch):
    """owc.noise samples per-stack draws from plate_stacks() and its Monte Carlo runs on every architecture."""
    from owc.config import NoiseConfig
    from owc.noise import monte_carlo, sample_draw

    cfg = make_cfg(P=8, K=2, levels=8, d_rel=0.8)
    M, N = 3, 4
    W = _W(M, N, 15)
    if arch == "C":
        optical = _build("A", cfg, M, N, "cpu")
        sysm = LowRankResidualSystem(cfg, N, M, optical, 0.1 * _W(M, N, 16), 3.0, rank=2, residual_bits=4)
    else:
        sysm = _build(arch, cfg, M, N, "cpu", W=W)
    noise = NoiseConfig(etch_sigma=0.05, shift_px=0.2, gap_rel=0.01, wavelength_drift=0.2e-9, photons=1000.0)
    draw = sample_draw(noise, sysm, torch.Generator().manual_seed(0))
    if arch == "B":
        assert draw.stack_draws is not None and len(draw.stack_draws) == 2
        assert tuple(draw.stack_draws[1].phase_noise.shape) == (sysm.stack2.K, cfg.P, cfg.P)
    C = sysm.effective_matrix(draw, complex=True)
    assert torch.isfinite(C).all() and (C - sysm.effective_matrix(complex=True)).abs().max() > 1e-6
    z = torch.randn(5, sysm.N_lift, dtype=F64)
    assert (sysm(z, draw, return_complex=True) - z.to(C128) @ C.T).abs().max() < 1e-12
    out = monte_carlo(sysm, W, None, noise, 2, torch.Generator().manual_seed(1), n_probe=64)
    assert len(out["per_draw"]) == 2
    assert all(math.isfinite(r["matrix_err"]) for r in out["per_draw"])


@pytest.mark.skipif(not HAVE_COMPILE, reason="owc.compile is not importable yet")
@pytest.mark.parametrize("arch,init", [("B", "random"), ("B", "wfm"), ("D", "wfm")])
def test_compiler_integration(make_cfg, arch, init):
    """owc.compile.compile_matrix builds B / D through the registry, runs B's prepare() and the wfm_init hooks."""
    from owc.compile import compile_matrix

    cfg = make_cfg(P=8, K=4 if arch == "B" else 2, levels=8, d_rel=1.0, dtype="complex64")
    W = _W(4, 4, 13).to(torch.float32)
    ccfg = CompileConfig(objective="matrix", steps=30, batch=8, eval_every=15, warmup_steps=3, prune=False,
                         init=init, wfm_iters=2, eval_samples=64, checkpoint_every=1000)
    lines: List[str] = []
    params = {"K1": 2, "K2": 2, "prefit_steps": 40, "prefit_lr": 0.1} if arch == "B" else None
    res = compile_matrix(W, cfg, ccfg, arch=arch, arch_params=params, device="cpu",
                         log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    assert type(res.system) is {"B": SVDSystem, "D": FourierSystem}[arch]
    assert not any("is not available" in s for s in lines)        # no fallback to random init for "wfm"
    m = res.metrics
    assert math.isfinite(m["matrix_err"]) and m["free_phases_per_weight"] == pytest.approx(
        res.system.n_plates() * cfg.P ** 2 / 16)
    if arch == "B":
        info = res.system.prefit_info
        assert info is not None and info["method"] == ("wfm+adam" if init == "wfm" else "adam")
        # measured 0.089 (random init) / 0.076 (wfm) after 40 pre-fit + 30 end-to-end steps on this 4x4
        # problem; a random device is ~1. Asserted with a 5x margin.
        assert m["matrix_err"] < 0.5
    if init == "wfm":
        assert m["wfm"] is not None and m["wfm"]["fidelity"] is not None and m["wfm"]["fidelity"] > 0
    # the returned C_opt describes the returned (quantised) device; complex64 probes on both sides
    assert (res.system.effective_matrix(complex=True).cpu() - res.C_opt).abs().max() < 1e-5


@pytest.mark.skipif(not HAVE_COMPILE, reason="owc.compile is not importable yet")
@pytest.mark.parametrize("inner", ["A", "B"])
def test_compile_lowrank_with_real_compiler(make_cfg, inner):
    cfg = make_cfg(P=8, K=2, levels=0, d_rel=1.0, dtype="complex64")
    W = _W(4, 4, 9).to(torch.float32)
    ccfg = CompileConfig(objective="matrix", steps=40, batch=8, eval_every=20, warmup_steps=4, prune=False,
                         eval_samples=64, checkpoint_every=1000)
    extra = {"K1": 1, "K2": 1, "prefit_steps": 20} if inner == "B" else {}
    res = compile_lowrank(W, cfg, ccfg, rank=2, residual_bits=8, inner_arch=inner, device="cpu", log=None, **extra)
    sysm = res.system
    assert isinstance(sysm, LowRankResidualSystem) and missing_protocol(sysm) == []
    if inner == "B":
        assert isinstance(sysm.optical, SVDSystem) and sysm.optical.rank == 2
    Wl = sysm.target_lift(W)
    # the metrics describe the returned device: hybrid error from its own effective matrix (complex64 probes:
    # agreement to ~1e-6 relative)
    sp = lowrank_split(W, 2)
    P = res.inner.W_opt.to(F64) if getattr(res.inner, "W_opt", None) is not None else res.inner.C_opt.real.to(F64)
    hm = hybrid_metrics(W, sp.W_r, sp.R, res.residual, P, cfg.encoding)
    assert hm["matrix_err"] == pytest.approx(res.metrics["matrix_err"], rel=1e-9)
    e_dev = metrics.matrix_rel_error(res.scale * sysm.effective_matrix(), Wl, fit_scale=False)[0]
    assert e_dev == pytest.approx(res.metrics["matrix_err"], rel=1e-3, abs=1e-5)
    fb = compile_lowrank(W, cfg, ccfg, rank=4, residual_bits=8, inner_arch=inner, residual_mode="feedback",
                         device="cpu", log=None, **extra)
    # feedback with an 8-bit residual: only the residual's quantisation error is left (< 1% of ||W||)
    assert fb.metrics["matrix_err"] < 1e-2
