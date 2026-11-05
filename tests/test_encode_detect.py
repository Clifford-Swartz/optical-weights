"""Encoder layouts and homodyne detector (DESIGN.md section 1, "Input encoder" and "Detector")."""
from __future__ import annotations

import math

import pytest
import torch

from owc.detect import Detector
from owc.encode import Encoder, Rect, cell_lattice, lattice, lattice_with_cells, round_half_up

LAYOUTS = [
    dict(encoding="signed", in_arrangement="square"),
    dict(encoding="signed", in_arrangement="hex"),
    dict(encoding="pair", pair_layout="interleaved", in_arrangement="square"),
    dict(encoding="pair", pair_layout="interleaved", in_arrangement="hex"),
    dict(encoding="pair", pair_layout="split", in_arrangement="square"),
    dict(encoding="pair", pair_layout="split", in_arrangement="hex"),
]
LAYOUT_IDS = ["signed-square", "signed-hex", "pair-interleaved-square", "pair-interleaved-hex",
              "pair-split-square", "pair-split-hex"]


def _plate_mask(cfg, device=None) -> torch.Tensor:
    n, off, Ps = cfg.n, cfg.plate_offset, cfg.plate_samples
    m = torch.zeros(n, n, dtype=torch.bool, device=device)
    m[off:off + Ps, off:off + Ps] = True
    return m


def _rect_mask(r: Rect, cfg, device=None) -> torch.Tensor:
    n, off, os_ = cfg.n, cfg.plate_offset, cfg.oversample
    m = torch.zeros(n, n, dtype=torch.bool, device=device)
    m[off + r.r0 * os_: off + r.r1 * os_, off + r.c0 * os_: off + r.c1 * os_] = True
    return m


# ------------------------------------------------------------------------------------------------
# lattices
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("count,P", [(576, 256), (5, 16), (10, 100), (1, 7), (64, 64), (577, 576)])
def test_square_lattice_follows_design_rule(count, P):
    rects, cl = lattice_with_cells(count, P, 0.5, "square")
    g = math.ceil(math.sqrt(count))
    assert (cl.cols, cl.rows, cl.cell) == (g, math.ceil(count / g), P // g)
    s = max(1, round_half_up(cl.cell * 0.5))
    assert all((r.h, r.w) == (s, s) for r in rects)
    # row-major order: j = row * g + col
    for j, r in enumerate(rects):
        assert (r.r0 - rects[0].r0, r.c0 - rects[0].c0) == ((j // g) * cl.cell, (j % g) * cl.cell)
    # the block of cells is centred in the plate (within one pixel of rounding)
    top, left = cl.origins[0]
    assert abs(top - (P - cl.rows * cl.cell - top)) <= 1
    assert abs(left - (P - cl.cols * cl.cell - left)) <= 1


def test_hex_lattice_offsets_odd_rows_and_packs_tighter():
    count, P = 40, 64
    cl = cell_lattice(count, P, P, "hex")
    py = round_half_up(cl.cell * math.sqrt(3) / 2)
    assert cl.row_pitch == py and cl.row_shift == cl.cell // 2 and cl.rows > 1
    rows = {}
    for r, c in cl.origins:
        rows.setdefault(r, []).append(c)
    ys = sorted(rows)
    assert all(b - a == py for a, b in zip(ys, ys[1:]))
    for i, y in enumerate(ys):
        assert all(b - a == cl.cell for a, b in zip(rows[y], rows[y][1:]))
        if i % 2 == 1:
            assert rows[y][0] - rows[ys[0]][0] == cl.cell // 2          # odd rows offset by half a cell
    # a triangular lattice fits a larger cell than the square one for the same count
    assert cl.cell >= cell_lattice(count, P, P, "square").cell
    # fill up to sqrt(3)/2 never overlaps; fill 1 must (rows closer than a cell)
    lattice(count, P, 0.85, "hex")
    with pytest.raises(ValueError, match="overlap"):
        lattice(count, P, 1.0, "hex")


def test_layout_errors(make_cfg):
    with pytest.raises(ValueError, match="cannot place"):
        Encoder(make_cfg(P=4), 17)
    with pytest.raises(ValueError, match="cannot place"):
        Detector(make_cfg(P=4), 17)
    with pytest.raises(ValueError, match="cell >= 2"):
        Encoder(make_cfg(P=4, encoding="pair", pair_layout="interleaved"), 16)
    with pytest.raises(ValueError, match="unknown encoding"):
        Encoder(make_cfg(encoding="bias"), 4)
    with pytest.raises(ValueError, match="unknown pair_layout"):
        Encoder(make_cfg(encoding="pair", pair_layout="diagonal"), 4)
    with pytest.raises(ValueError, match="arrangement"):
        Encoder(make_cfg(in_arrangement="voronoi"), 4)
    with pytest.raises(ValueError, match="in_fill"):
        Encoder(make_cfg(in_fill=0.0), 4)
    with pytest.raises(ValueError, match="fill"):
        Detector(make_cfg(out_fill=1.5), 4)


# ------------------------------------------------------------------------------------------------
# encoder
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("N", [1, 7, 23])
def test_basis_unit_energy_disjoint_inside_plate(make_cfg, layout, N, device):
    cfg = make_cfg(P=24, oversample=2, pad_factor=2, in_fill=0.5, **layout)
    enc = Encoder(cfg, N, device)
    assert enc.N_lift == (N if layout["encoding"] == "signed" else 2 * N)
    B = enc.basis()
    assert B.shape == (enc.N_lift, cfg.n, cfg.n) and B.dtype == torch.complex128
    energy = B.abs().pow(2).sum((-2, -1))
    assert torch.allclose(energy, torch.ones_like(energy), atol=1e-13, rtol=0)
    support = B.abs() > 0
    assert support.sum((-2, -1)).min() >= cfg.oversample ** 2          # >= 1 plate pixel each
    assert support.sum(0).max() <= 1                                    # disjoint
    assert not (support & ~_plate_mask(cfg, device)).any()              # inside the plate region
    for j, r in enumerate(enc.rects):                                   # support == declared rect
        assert torch.equal(support[j], _rect_mask(r, cfg, device))
    # constant amplitude 1/sqrt(n_j) with phase 0 (A rails) or pi (B rails)
    sign = torch.ones(enc.N_lift, dtype=torch.float64, device=device)
    if layout["encoding"] == "pair":
        sign[N:] = -1
    vals = (B.real * support).sum((-2, -1)) / support.sum((-2, -1))
    assert torch.allclose(vals, sign / support.sum((-2, -1)).double().sqrt(), atol=1e-14, rtol=0)
    assert B.imag.abs().max() == 0
    # isometry for real z, and index/weight maps agree with the basis
    z = torch.randn(5, enc.N_lift, dtype=torch.float64, device=device)
    u0 = enc(z)
    assert torch.allclose(u0.abs().pow(2).sum((-2, -1)), z.pow(2).sum(-1), rtol=1e-12, atol=0)
    imap = enc.index_map
    assert torch.equal(imap >= 0, support.any(0))
    lit = imap >= 0
    assert torch.equal(B[imap[lit], lit.nonzero()[:, 0], lit.nonzero()[:, 1]], enc.weight_map[lit])


def test_pair_interleaved_halves(make_cfg):
    cfg = make_cfg(P=20, encoding="pair", pair_layout="interleaved", in_fill=0.5)
    N = 9
    enc = Encoder(cfg, N)
    cell, hw = enc.cell, enc.cell // 2
    for j in range(N):
        a, b = enc.rects[j], enc.rects[N + j]
        assert (a.r0, a.h, a.w) == (b.r0, b.h, b.w)
        assert b.c0 - a.c0 == hw and a.c1 <= b.c0                         # B right of A in the same cell
        r_cell, c_cell = enc.layout.origins[j]
        for r in (a, b):
            assert r_cell <= r.r0 and r.r1 <= r_cell + cell and c_cell <= r.c0 and r.c1 <= c_cell + cell
    # the B rail basis function is -1 x the A rail translated by hw pixels (pi step)
    B = enc.basis()
    shifted = torch.roll(B[:N], shifts=hw * cfg.oversample, dims=-1)
    assert torch.allclose(B[N:], -shifted, atol=1e-15)
    # lifting: z = [relu(x), relu(-x)], target [W, -W], and W_lift z = W x exactly
    x = torch.randn(6, N, dtype=torch.float64)
    W = torch.randn(4, N, dtype=torch.float64)
    z = enc.lift(x)
    assert torch.equal(z, torch.cat([x.clamp_min(0), (-x).clamp_min(0)], -1))
    Wl = enc.target_lift(W)
    assert Wl.shape == (4, 2 * N) and torch.equal(Wl, torch.cat([W, -W], -1))
    assert torch.allclose(z @ Wl.T, x @ W.T, atol=1e-14)
    # the optical field of a signed input is a signed top-hat: sum_j x_j b_j (A or B rail lit)
    u = enc(z)
    assert torch.allclose(u, torch.einsum("bj,jxy->bxy", z.to(B.dtype), B), atol=1e-15)


def test_pair_split_half_planes(make_cfg):
    cfg = make_cfg(P=21, encoding="pair", pair_layout="split")
    N = 10
    enc = Encoder(cfg, N)
    half = cfg.P // 2
    for j in range(N):
        a, b = enc.rects[j], enc.rects[N + j]
        assert a.c1 <= half and b.c0 >= cfg.P - half                      # A left, B right half-plane
        assert (b.r0, b.c0 - (cfg.P - half), b.h, b.w) == (a.r0, a.c0, a.h, a.w)


def test_signed_encoding_is_identity_lift(make_cfg):
    enc = Encoder(make_cfg(), 5)
    x = torch.randn(3, 5, dtype=torch.float64)
    W = torch.randn(2, 5, dtype=torch.float64)
    assert enc.lift(x) is x and enc.target_lift(W) is W


def test_encoder_gain_and_adjoint(make_cfg, device):
    cfg = make_cfg(P=12, encoding="pair", pair_layout="interleaved")
    enc = Encoder(cfg, 5, device)
    z = torch.randn(4, enc.N_lift, dtype=torch.float64, device=device)
    g = torch.polar(1 + 0.1 * torch.randn(enc.N_lift, dtype=torch.float64, device=device),
                    0.3 * torch.randn(enc.N_lift, dtype=torch.float64, device=device))
    assert torch.allclose(enc(z, gain=g), enc(z.to(g.dtype) * g), atol=1e-15)
    u = torch.randn(4, cfg.n, cfg.n, dtype=torch.complex128, device=device)
    lhs = (enc.adjoint(u, gain=g).conj() * z).sum()                        # <E^dag u, z>
    rhs = (u.conj() * enc(z, gain=g)).sum()                               # <u, E z>
    assert abs(complex(lhs - rhs)) < 1e-12 * float(u.abs().sum())
    # state_dict holds no index buffers (rebuilt from the config): checkpoints stay small
    assert len(enc.state_dict()) == 0


# ------------------------------------------------------------------------------------------------
# detector
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arrangement", ["square", "hex"])
@pytest.mark.parametrize("ref_phase", [0.0, 0.7])
def test_detector_normalisation(make_cfg, arrangement, ref_phase, device):
    cfg = make_cfg(P=16, out_arrangement=arrangement, out_fill=0.6, ref_phase=ref_phase)
    M = 11
    det = Detector(cfg, M, device)
    R = det.modes()
    assert R.shape == (M, cfg.n, cfg.n)
    # orthonormal modes with the reference phase on their support, inside the plate, disjoint
    gram = torch.einsum("kxy,lxy->kl", R.conj(), R)
    assert torch.allclose(gram, torch.eye(M, dtype=gram.dtype, device=device), atol=1e-14)
    support = R.abs() > 0
    assert support.sum(0).max() <= 1 and not (support & ~_plate_mask(cfg, device)).any()
    ph = torch.angle(R[support])
    assert torch.allclose(ph, torch.full_like(ph, ref_phase), atol=1e-14)
    for k, r in enumerate(det.rects):
        assert torch.equal(support[k], _rect_mask(r, cfg, device))
    # u = r_k gives c_k = 1 and every other output 0
    c = det(R, return_complex=True)
    assert torch.allclose(c, torch.eye(M, dtype=c.dtype, device=device), atol=1e-14)
    y = det(R)
    assert y.dtype == torch.float64 and torch.allclose(y, torch.eye(M, dtype=y.dtype, device=device), atol=1e-14)


def test_reference_phase_rotates_c(make_cfg, device):
    theta = 0.83
    det0 = Detector(make_cfg(P=12, ref_phase=0.0), 7, device)
    det1 = Detector(make_cfg(P=12, ref_phase=theta), 7, device)
    u = torch.randn(3, det0.n, det0.n, dtype=torch.complex128, device=device)
    c0 = det0(u, return_complex=True)
    rot = complex(math.cos(theta), -math.sin(theta))
    assert torch.allclose(det1(u, return_complex=True), c0 * rot, atol=1e-13)
    assert torch.allclose(det0(u, ref_offset=theta, return_complex=True), c0 * rot, atol=1e-13)
    assert torch.allclose(det0(u, ref_offset=theta), (c0 * rot).real, atol=1e-13)
    # per-inference offsets as a (B, 1) tensor
    offs = torch.tensor([[0.1], [-0.4], [2.0]], dtype=torch.float64, device=device)
    expect = c0 * torch.exp(-1j * offs)
    assert torch.allclose(det0(u, ref_offset=offs, return_complex=True), expect, atol=1e-13)


def test_detector_adjoint_and_bessel(make_cfg, device):
    cfg = make_cfg(P=14, out_arrangement="hex", out_fill=0.7)
    det = Detector(cfg, 9, device)
    u = torch.randn(4, cfg.n, cfg.n, dtype=torch.complex128, device=device)
    c = torch.randn(4, 9, dtype=torch.complex128, device=device)
    delta = 0.37
    lhs = (c.conj() * det(u, ref_offset=delta, return_complex=True)).sum()
    rhs = (det.adjoint(c, ref_offset=delta).conj() * u).sum()
    assert abs(complex(lhs - rhs)) < 1e-12 * float(u.abs().sum())
    # Bessel: power in the detected modes never exceeds the field power
    cu = det(u, return_complex=True)
    assert torch.all(cu.abs().pow(2).sum(-1) <= u.abs().pow(2).sum((-2, -1)) * (1 + 1e-12))
    # adjoint of the readout of an exact superposition of modes recovers the amplitudes
    assert torch.allclose(det(det.adjoint(c), return_complex=True), c, atol=1e-13)


def test_detector_complex64(make_cfg, device):
    cfg = make_cfg(P=10, dtype="complex64")
    det = Detector(cfg, 5, device)
    assert det.region_weight.dtype == torch.complex64
    y = det(torch.randn(2, cfg.n, cfg.n, dtype=torch.complex64, device=device))
    assert y.dtype == torch.float32 and y.shape == (2, 5)
