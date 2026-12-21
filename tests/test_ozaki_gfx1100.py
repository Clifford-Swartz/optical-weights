"""Tests for bare-metal gfx1100 Ozaki-II DGEMM / 2M-ZGEMM / ZINV and upgraded RCWA expm paths."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from owc.rigorous.ozaki_gfx1100 import (
    ozaki_available,
    ozaki_dgemm,
    ozaki_matmul,
    ozaki_slice_a,
    ozaki_slice_b,
    ozaki_zgemm,
    ozaki_zinv,
)

rcwa = pytest.importorskip("owc.rigorous.rcwa")
if not rcwa.torcwa_available():
    pytest.skip("torcwa not installed", allow_module_level=True)

from owc.rigorous.rcwa import solve_grating_1d, solve_relief  # noqa: E402

HAS_OZAKI = ozaki_available("cuda")


@pytest.mark.skipif(not HAS_OZAKI, reason="requires gfx1100 GPU and _ozaki2_gfx1100.so")
@pytest.mark.parametrize("shape,scale", [
    ((882, 882, 882), 1.0),
    ((317, 509, 263), 1.0),
    ((257, 259, 261), 1e-200),
    ((193, 211, 197), 1e180),
])
def test_ozaki_dgemm_and_zgemm_exactness(shape, scale):
    M, K, N = shape
    g = torch.Generator(device="cuda").manual_seed(17)

    Ad = torch.randn(M, K, dtype=torch.float64, device="cuda", generator=g) * scale
    Bd = torch.randn(K, N, dtype=torch.float64, device="cuda", generator=g) / scale
    Ad[7, :] = 0.0
    Bd[:, 11] = 0.0
    Rd = torch.matmul(Ad, Bd)
    Cd = ozaki_dgemm(Ad, Bd)
    assert ((Cd - Rd).norm() / Rd.norm()).item() < 1e-14

    Az = torch.randn(M, K, dtype=torch.complex128, device="cuda", generator=g) * scale
    Bz = torch.randn(K, N, dtype=torch.complex128, device="cuda", generator=g) / scale
    Az[5, :] = 0.0
    Bz[:, 13] = 0.0
    Rz = torch.matmul(Az, Bz)
    Cz = ozaki_zgemm(Az, Bz)
    assert ((Cz - Rz).norm() / Rz.norm()).item() < 1e-14

    sA = ozaki_slice_a(Az)
    sB = ozaki_slice_b(Bz)
    assert ((ozaki_matmul(sA, Bz) - Rz).norm() / Rz.norm()).item() < 1e-14
    assert ((ozaki_matmul(Az, sB) - Rz).norm() / Rz.norm()).item() < 1e-14
    assert ((ozaki_matmul(sA, sB) - Rz).norm() / Rz.norm()).item() < 1e-14


@pytest.mark.skipif(not HAS_OZAKI, reason="requires gfx1100 GPU and _ozaki2_gfx1100.so")
def test_ozaki_zinv_conditioned_and_ill_conditioned_fallback():
    g = torch.Generator(device="cuda").manual_seed(23)
    N = 514

    # Well-conditioned + extreme row scaling
    row_scales = torch.exp(torch.linspace(-30.0, 30.0, N, dtype=torch.float64, device="cuda"))
    A = (
        torch.eye(N, dtype=torch.complex128, device="cuda") * 2.5
        + (0.6 / (N ** 0.5)) * torch.randn(N, N, dtype=torch.complex128, device="cuda", generator=g)
    ) * row_scales[:, None]
    Xi = ozaki_zinv(A)
    Xi_ref = torch.linalg.inv(A)
    eye = torch.eye(N, dtype=torch.complex128, device="cuda")
    assert ((eye - Xi @ A).norm() / (N ** 0.5)).item() < 1e-14
    assert ((Xi - Xi_ref).norm() / Xi_ref.norm()).item() < 1e-12

    # Moderately ill-conditioned (kappa ~ 2e4 -> triggers extra polish iteration)
    U, _ = torch.linalg.qr(torch.randn(N, N, dtype=torch.complex128, device="cuda", generator=g))
    V, _ = torch.linalg.qr(torch.randn(N, N, dtype=torch.complex128, device="cuda", generator=g))
    sv = torch.logspace(0.0, -4.3, N, dtype=torch.float64, device="cuda").to(torch.complex128)
    A_mid = (U * sv[None, :]) @ V.conj().T
    Xi_mid = ozaki_zinv(A_mid)
    Xi_mid_ref = torch.linalg.inv(A_mid)
    assert ((Xi_mid - Xi_mid_ref).norm() / Xi_mid_ref.norm()).item() < 1e-10

    # Severely ill-conditioned (kappa = 1e10 -> triggers safe fallback to pivoted torch.linalg.inv)
    sv_bad = torch.logspace(0.0, -10.0, N, dtype=torch.float64, device="cuda").to(torch.complex128)
    A_bad = (U * sv_bad[None, :]) @ V.conj().T
    Xi_bad = ozaki_zinv(A_bad)
    Xi_bad_ref = torch.linalg.inv(A_bad)
    assert ((Xi_bad - Xi_bad_ref).norm() / Xi_bad_ref.norm()).item() < 1e-5


@pytest.mark.skipif(not HAS_OZAKI, reason="requires gfx1100 GPU and _ozaki2_gfx1100.so")
def test_rcwa_2d_ozaki_expm_matches_cpu_eig():
    """2-D 4x4 16-level relief at M = 10 (n_matrix = 882, activates Ozaki ZGEMM + ZINV + Paterson-Stockmeyer
    + half-angle Hh + diagonal-Q + 1-inverse Redheffer star product) matches CPU eig to < 1e-10."""
    rng = np.random.default_rng(11)
    lm = rng.integers(0, 16, size=(4, 4))
    lm[0, :] = 0  # ensures mixed uniform/patterned handling and full 15-slice staircase
    r_eig = solve_relief(lm, 1.35, 16, "tio2", orders=10, method="eig", device="cpu")
    r_oz = solve_relief(lm, 1.35, 16, "tio2", orders=10, method="expm", device="cuda")
    for pol in ("x", "y"):
        rel = np.abs(r_eig.t[pol] - r_oz.t[pol]).max() / np.abs(r_eig.t[pol]).max()
        assert rel < 1e-10, (pol, rel)
        assert abs(r_eig.R[pol] - r_oz.R[pol]) < 1e-11
        assert r_oz.energy_error(pol) < 1e-11


@pytest.mark.skipif(not HAS_OZAKI, reason="requires gfx1100 GPU and _ozaki2_gfx1100.so")
def test_rcwa_1d_decoupled_ozaki_expm_matches_cpu_eig():
    """1-D grating at M = 130 (N_h = 261, activates decoupled N_h x N_h TE/TM _expm_smatrix_1d + Ozaki)
    and 2-D Ny > 1 with orders=(0, 32) both match CPU eig to < 1e-10."""
    rng = np.random.default_rng(19)
    seq = rng.integers(0, 16, size=12)
    r_eig = solve_grating_1d(seq, 1.7, 16, "silicon", orders=130, method="eig", device="cpu")
    r_oz = solve_grating_1d(seq, 1.7, 16, "silicon", orders=130, method="expm", device="cuda")
    for pol in ("TE", "TM"):
        rel = np.abs(r_eig.t[pol] - r_oz.t[pol]).max() / np.abs(r_eig.t[pol]).max()
        assert rel < 1e-10, (pol, rel)
    assert r_oz.energy_error("x") < 1e-10 and r_oz.energy_error("y") < 1e-10

    # Edge case: Ny = 4 > 1 with My = 0 explicitly
    lm2 = rng.integers(0, 16, size=(4, 6))
    r2_eig = solve_relief(lm2, 1.4, 16, "fused_silica", orders=(0, 32), method="eig", device="cpu")
    r2_oz = solve_relief(lm2, 1.4, 16, "fused_silica", orders=(0, 32), method="expm", device="cuda")
    for pol in ("x", "y"):
        rel = np.abs(r2_eig.t[pol] - r2_oz.t[pol]).max() / np.abs(r2_eig.t[pol]).max()
        assert rel < 1e-10, (pol, rel)
