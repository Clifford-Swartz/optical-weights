"""Tests for owc.baselines: INT-k RTN with g128 groups, GPTQ, the baseline table, equivalent bit-width.

Everything runs on CPU (deterministic, no contention for the shared GPU) except the `gpu` smoke test.
The GPTQ reference used for cross-checking is a naive column-by-column Optimal-Brain-Surgeon
quantiser written here from the paper's equations (explicit inverse-Hessian downdates, no Cholesky,
no lazy blocks), with its own min-max quantiser, so it shares no code with the module.
"""
from __future__ import annotations

import json
import math

import pytest
import torch

from owc import metrics
from owc.baselines import (_main, baseline_table, equivalent_bits, hessian, quant_params,
                           quantize_gptq, quantize_rtn, resolve_group_size, storage_bits_per_weight)


# --------------------------------------------------------------------------------------------
# local stand-ins: synthetic activations and an independent naive GPTQ / OBS reference
# --------------------------------------------------------------------------------------------

def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _haar(d: int, gen: torch.Generator) -> torch.Tensor:
    Q, R = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)


def _mixing(d: int, gen: torch.Generator, decades: float, channel_sigma: float = 0.0) -> torch.Tensor:
    """A = U diag(s) V^T diag(c): s log-spaced over `decades` decades (ill-conditioned, correlated
    inputs), log c ~ N(0, channel_sigma^2) (heterogeneous diag(H)). X = G A has covariance A^T A."""
    s = torch.logspace(0.0, -decades, d, dtype=torch.float64)
    c = torch.exp(channel_sigma * torch.randn(d, generator=gen, dtype=torch.float64))
    return (_haar(d, gen) @ torch.diag(s) @ _haar(d, gen).T * c.unsqueeze(0)).float()


def _acts(n: int, A: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """X = G A with G i.i.d. N(0, 1): correlated synthetic activations."""
    return torch.randn(n, A.shape[0], generator=gen) @ A


def _ref_params(x: torch.Tensor, bits: int, sym: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Min-max quantiser parameters over the last dim, written from the GPTQ-repo equations."""
    maxq = 2 ** bits - 1
    lo = x.min(dim=-1).values.clamp(max=0.0)
    hi = x.max(dim=-1).values.clamp(min=0.0)
    if sym:
        a = torch.maximum(-lo, hi)
        lo, hi = -a, a
    both = (lo == 0) & (hi == 0)
    lo, hi = torch.where(both, -1.0, lo), torch.where(both, 1.0, hi)
    scale = (hi - lo) / maxq
    zero = torch.full_like(scale, 2.0 ** (bits - 1)) if sym else torch.round(-lo / scale).clamp(0, maxq)
    return scale, zero


def _ref_quant(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    maxq = 2 ** bits - 1
    return scale * (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero)


def _naive_gptq(W: torch.Tensor, H: torch.Tensor, bits: int, group_size: int, damp: float = 0.01,
                act_order: bool = False, sym: bool = False, static_groups: bool = False) -> torch.Tensor:
    """Greedy OBS quantiser in a fixed column order (GPTQ paper eqs. for delta_F and H_{-q}^{-1}):
    for each column j: q_j = quant(w_j); W[:, j:] -= (w_j - q_j) / [Hinv]_jj * Hinv[j, j:];
    Hinv <- Hinv - Hinv[:, j] Hinv[j, :] / Hinv[jj]. Groups: parameters from the current weights when
    a group starts (dynamic) or from the original weights (static). float64, O(n^3), tiny sizes only."""
    W = W.double().clone()
    H = H.double().clone()
    n = W.shape[1]
    gs = n if group_size <= 0 or group_size >= n else group_size
    dead = torch.nonzero(H.diagonal() == 0, as_tuple=True)[0]
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    static = [_ref_params(W[:, g0:g0 + gs], bits, sym) for g0 in range(0, n, gs)] if static_groups else None
    perm = (torch.argsort(H.diagonal(), descending=True, stable=True) if act_order
            else torch.arange(n))
    W, H = W[:, perm], H[perm][:, perm]
    H = H + damp * H.diagonal().mean() * torch.eye(n, dtype=torch.float64)
    Hinv = torch.linalg.inv(H)
    Q = torch.zeros_like(W)
    for j in range(n):
        if static is not None:
            scale, zero = static[int(perm[j]) // gs]
        elif j % gs == 0:
            scale, zero = _ref_params(W[:, j:j + gs], bits, sym)
        q = _ref_quant(W[:, j], scale, zero, bits)
        Q[:, j] = q
        err = (W[:, j] - q) / Hinv[j, j]
        W[:, j:] -= err[:, None] * Hinv[j, j:][None, :]
        Hinv = Hinv - Hinv[:, j:j + 1] @ Hinv[j:j + 1, :] / Hinv[j, j]
    return Q[:, torch.argsort(perm)]


def _fro(W_hat: torch.Tensor, W: torch.Tensor) -> float:
    return metrics.matrix_rel_error(W_hat, W, fit_scale=False)[0]


def _act(W_hat: torch.Tensor, W: torch.Tensor, X: torch.Tensor) -> float:
    return metrics.act_rel_error(W_hat, W, X, fit_scale=False)[0]


# --------------------------------------------------------------------------------------------
# RTN
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sym", [False, True])
def test_rtn_error_ratio_between_consecutive_bits(sym):
    W = torch.randn(256, 512, generator=_gen(0))
    errs = {b: _fro(quantize_rtn(W, b, 128, sym), W) for b in range(2, 9)}
    for b in range(2, 8):
        ratio = errs[b] / errs[b + 1]
        assert 1.6 <= ratio <= 2.4, (b, ratio)
        # Uniform-error model: at a fixed group range the step is D = range / (2^b - 1) and the RMS
        # error D / sqrt(12), so the ratio is (2^(b+1) - 1) / (2^b - 1) (7/3 at 2 bits -> 2 for large b).
        # Measured agreement is <= 0.6% over three seeds; 3% covers the RMS estimator's sampling
        # noise (~0.4% over 131k weights) and the model's neglect of clipping at the extremes.
        assert ratio == pytest.approx((2 ** (b + 1) - 1) / (2 ** b - 1), rel=0.03), (b, ratio)


@pytest.mark.parametrize("bits,group_size", [(4, 128), (3, 128), (4, 64), (4, -1), (2, 100)])
def test_rtn_exact_on_grid(bits, group_size):
    out_f, in_f = 16, 320                     # 320 = 2 x 128 + 64: includes a partial last group
    maxq = 2 ** bits - 1
    g = resolve_group_size(group_size, in_f)
    n_groups = math.ceil(in_f / g)
    gen = _gen(1)
    gidx = torch.arange(in_f) // g
    q = torch.randint(0, maxq + 1, (out_f, in_f), generator=gen)
    starts = torch.arange(0, in_f, g)
    q[:, starts] = 0                          # every group spans the full integer range [0, maxq]
    q[:, starts + 1] = maxq
    z = torch.randint(0, maxq + 1, (out_f, n_groups), generator=gen)
    # Power-of-two steps: every grid value D (q - z) is an exact float32, (x_max - x_min) / maxq = D
    # and w / D = q - z exactly, so the quantiser must reproduce W bit for bit.
    D = 2.0 ** torch.randint(-8, 3, (out_f, n_groups), generator=gen).float()
    W = D[:, gidx] * (q - z[:, gidx]).float()
    assert torch.equal(quantize_rtn(W, bits, group_size), W)
    scale, zero = quant_params(W, bits, group_size)
    assert torch.equal(scale, D) and torch.equal(zero, z.float())
    # Arbitrary steps: D' = D (1 + O(3 ulp)) and w / D' = (q - z)(1 + O(4 ulp)) still round to the
    # same integers (|q - z| <= 15, so the drift is < 1e-5 << 1/2); the output then differs from W only
    # by those few ulps, hence rtol = 1e-6 (~8 float32 ulps), atol = 0.
    D2 = 0.01 + torch.rand(out_f, n_groups, generator=gen)
    W2 = D2[:, gidx] * (q - z[:, gidx]).float()
    torch.testing.assert_close(quantize_rtn(W2, bits, group_size), W2, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("sym", [False, True])
def test_rtn_error_bounded_by_half_step(sym):
    """|w_hat - w| <= D/2 for every weight: rounding error, plus clipping that the integer zero point
    (asym) or the 2^(b-1) offset (sym: top level a - D/2) also keeps within D/2."""
    W = torch.randn(64, 576, generator=_gen(2)) * torch.logspace(-2, 1, 576)
    for bits in (2, 3, 4, 8):
        scale, _ = quant_params(W, bits, 128, sym)
        D = scale[:, torch.arange(576) // 128]
        err = (quantize_rtn(W, bits, 128, sym) - W).abs()
        # float32 roundoff in w / D and in D (q - z) is <= 2^b * 2^-24 steps each, i.e. at most
        # 2^(b+1) * 2^-24 = 3e-5 of D/2 at 8 bits; 1e-4 covers it.
        assert bool((err <= D / 2 * (1 + 1e-4)).all()), bits


def test_per_group_scales_follow_each_group():
    out_f, g = 8, 128
    mags = torch.tensor([1e-3, 1.0, 30.0])
    W = torch.randn(out_f, 3 * g, generator=_gen(3)) * mags.repeat_interleave(g)
    scale, zero = quant_params(W, 4, g)
    assert scale.shape == zero.shape == (out_f, 3)
    for k in range(3):
        blk = W[:, k * g:(k + 1) * g]
        expect = (blk.amax(1).clamp(min=0) - blk.amin(1).clamp(max=0)) / 15
        assert torch.equal(scale[:, k], expect)                   # each group: its own min-max range
        assert torch.equal(zero[:, k], torch.round(blk.amin(1).clamp(max=0).neg() / expect))
    assert bool((scale[:, 0] < scale[:, 1]).all() and (scale[:, 1] < scale[:, 2]).all())
    W_hat = quantize_rtn(W, 4, g)
    W_pc = quantize_rtn(W, 4, -1)
    for k in range(3):
        sl = slice(k * g, (k + 1) * g)
        # 4-bit min-max on a Gaussian group of 128: rel. error ~ (range / 15) / sqrt(12) / sigma ~ 0.10;
        # 0.15 leaves room for group-to-group fluctuation of the sample range.
        assert _fro(W_hat[:, sl], W[:, sl]) < 0.15, k
    # A single per-row scale (step ~ 30 * 5 / 15 = 10) rounds the 1e-3 group to zero: error ~ 100 %.
    assert _fro(W_pc[:, :g], W[:, :g]) > 0.9


def test_partial_last_group():
    W = torch.randn(8, 576, generator=_gen(4))
    W[:, 512:] *= 50.0                                            # the 64-wide tail has its own range
    scale, _ = quant_params(W, 4, 128)
    assert scale.shape == (8, 5)
    tail = W[:, 512:]
    assert torch.equal(scale[:, 4], (tail.amax(1).clamp(min=0) - tail.amin(1).clamp(max=0)) / 15)
    W_hat = quantize_rtn(W, 4, 128)
    assert torch.equal(W_hat[:, :512], quantize_rtn(W[:, :512].contiguous(), 4, 128))
    assert torch.equal(W_hat[:, 512:], quantize_rtn(tail.contiguous(), 4, -1))
    assert storage_bits_per_weight(4, 128, 576) == pytest.approx(4 + 5 * (16 + 4) / 576)
    assert storage_bits_per_weight(4, 128, 576, sym=True) == pytest.approx(4 + 5 * 16 / 576)


@pytest.mark.parametrize("group_size", [0, -1, 300, 4096])
def test_per_channel_when_group_size_out_of_range(group_size):
    W = torch.randn(16, 300, generator=_gen(5))
    lo = W.amin(1, keepdim=True).clamp(max=0)
    hi = W.amax(1, keepdim=True).clamp(min=0)
    D = (hi - lo) / 15
    z = torch.round(-lo / D)
    expect = D * (torch.clamp(torch.round(W / D) + z, 0, 15) - z)
    assert torch.equal(quantize_rtn(W, 4, group_size), expect)
    assert quant_params(W, 4, group_size)[0].shape == (16, 1)


@pytest.mark.parametrize("sym", [False, True])
def test_zero_and_constant_groups(sym):
    W = torch.zeros(4, 256)
    W[1, :128] = 0.37                     # constant positive group, zero group
    W[2, 128:] = -1.25                    # zero group, constant negative group
    W[3] = torch.randn(256, generator=_gen(6))
    out = quantize_rtn(W, 4, 128, sym)
    assert bool(torch.isfinite(out).all())
    assert bool((out[0] == 0).all() and (out[1, 128:] == 0).all() and (out[2, :128] == 0).all())
    if not sym:
        # asym: the range [min(0, c), max(0, c)] puts c on the grid end (q = maxq or 0); exact up to the
        # two float32 roundings in D = |c| / 15 and 15 D (rtol 1e-6 ~ 8 ulp).
        torch.testing.assert_close(out[1, :128], W[1, :128], rtol=1e-6, atol=0.0)
        torch.testing.assert_close(out[2, 128:], W[2, 128:], rtol=1e-6, atol=0.0)
    else:
        # sym (repo convention): D = 2|c| / 15 puts c / D = +-7.5 exactly on a rounding tie, and the
        # grid D * {-8..7} has levels 14|c|/15 and 16|c|/15 on either side; float32 roundoff in D picks
        # one, so the invariant is an error of exactly D/2 = |c|/15 (rtol 1e-5: a few float32 roundings
        # amplified by the 14/1 cancellation in c - 14c/15).
        for got, c in ((out[1, :128], 0.37), (out[2, 128:], -1.25)):
            assert bool((got == got[0]).all()) and got[0].item() * c > 0
            assert abs(got[0].item() - c) == pytest.approx(abs(c) / 15, rel=1e-5)


def test_symmetric_grid_and_nonnegative_group():
    W = torch.randn(16, 256, generator=_gen(7))
    W[0] = torch.rand(256, generator=_gen(8))                    # a row without negative entries
    scale, zero = quant_params(W, 4, 128, sym=True)
    absmax = W.abs().reshape(16, 2, 128).amax(-1)
    assert torch.equal(scale, 2 * absmax / 15) and bool((zero == 8).all())
    W_hat = quantize_rtn(W, 4, 128, sym=True)
    k = W_hat / scale[:, torch.arange(256) // 128]
    assert (k - k.round()).abs().max().item() < 1e-4              # on the grid D * integer
    assert k.round().min().item() >= -8 and k.round().max().item() <= 7
    # The reference keeps x_min = 0 for such a group (D = a / 15, top level 7a/15); here the whole
    # range is used and the error stays below D/2 (1e-4: float32 roundoff, see the half-step test).
    assert bool(((W_hat[0] - W[0]).abs() <= scale[0].repeat_interleave(128) / 2 * (1 + 1e-4)).all())
    assert W_hat[0].max().item() > 0.9 * W[0].max().item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_dtype_is_preserved(dtype):
    W = torch.randn(8, 256, generator=_gen(9)).to(dtype)
    out = quantize_rtn(W, 4)
    assert out.dtype == dtype and out.shape == W.shape
    H = hessian(torch.randn(512, 256, generator=_gen(10)))
    assert quantize_gptq(W, H, 4).dtype == dtype
    if dtype != torch.float64:
        # half inputs are exact in float32, the compute dtype: same result as the float32 path.
        assert torch.equal(out, quantize_rtn(W.float(), 4).to(dtype))


def test_invalid_arguments():
    W = torch.randn(4, 64, generator=_gen(11))
    with pytest.raises(ValueError):
        quantize_rtn(W, 0)
    with pytest.raises(ValueError):
        quantize_rtn(torch.randn(64), 4)
    with pytest.raises(ValueError):
        quantize_rtn(W.clone().fill_(float("nan")), 4)
    with pytest.raises(ValueError):
        quantize_gptq(W, torch.eye(32, dtype=torch.float64), 4)
    H = torch.eye(64, dtype=torch.float64)
    H[5, 5] = -1.0                                                 # indefinite: Cholesky must fail
    with pytest.raises(ValueError, match="damp"):
        quantize_gptq(W, H, 4)


# --------------------------------------------------------------------------------------------
# Hessian and GPTQ
# --------------------------------------------------------------------------------------------

def test_hessian_definition():
    X = torch.randn(3, 50, 24, generator=_gen(12))
    H = hessian(X)
    X2 = X.reshape(-1, 24).double()
    assert H.dtype == torch.float64 and H.shape == (24, 24)
    assert torch.equal(H, H.T)
    # float64 sums of 150 O(1) products: roundoff ~1e-15; chunking only reorders the sum.
    torch.testing.assert_close(H, X2.T @ X2 / 150, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hessian(X, chunk_rows=7), H, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [128, 64, -1])
@pytest.mark.parametrize("sym", [False, True])
def test_gptq_with_identity_hessian_equals_rtn(bits, group_size, sym):
    W = torch.randn(64, 320, generator=_gen(13))                  # partial last group at g = 128
    ref = quantize_rtn(W, bits, group_size, sym)
    I = torch.eye(320, dtype=torch.float64)
    # Exact equality, not closeness: chol((1 + damp) I) and the factor U of its inverse are exactly
    # diagonal, so every error-propagation term is an exact zero, the group parameters see the
    # unmodified weights, and both paths apply identical float32 operations.
    for block_size in (128, 48):
        assert torch.equal(quantize_gptq(W, I, bits, group_size, block_size=block_size, sym=sym), ref)
    # The stable act-order sort keeps the natural order for a tied diagonal.
    assert torch.equal(quantize_gptq(W, I, bits, group_size, act_order=True, sym=sym), ref)
    # Any diagonal H (uncorrelated inputs) gives RTN as well: GPTQ acts only through correlations.
    h = torch.rand(320, generator=_gen(14), dtype=torch.float64) + 0.1
    assert torch.equal(quantize_gptq(W, torch.diag(h), bits, group_size, sym=sym), ref)


def test_act_order_groups_follow_processing_order():
    W = torch.randn(32, 256, generator=_gen(15))
    h = torch.logspace(-2, 2, 256, dtype=torch.float64)[torch.randperm(256, generator=_gen(16))]
    H = torch.diag(h)
    perm = torch.argsort(h, descending=True)
    inv = torch.argsort(perm)
    # Diagonal H: no error propagation, so act-order GPTQ is RTN applied in the processing order with
    # groups = consecutive runs of 64 *permuted* columns, then un-permuted (reference default) ...
    expect = quantize_rtn(W[:, perm].contiguous(), 4, 64)[:, inv]
    assert torch.equal(quantize_gptq(W, H, 4, 64, act_order=True), expect)
    assert not torch.equal(expect, quantize_rtn(W, 4, 64))        # (the grouping really differs)
    # ... while static groups keep the contiguous g64 layout of the original order: plain RTN.
    assert torch.equal(quantize_gptq(W, H, 4, 64, act_order=True, static_groups=True),
                       quantize_rtn(W, 4, 64))


@pytest.mark.parametrize("group_size,block_size,act_order,static_groups,sym", [
    (128, 128, False, False, False),    # reference default: groups aligned with blocks
    (64, 128, False, False, False),     # groups start inside a block (reference would differ)
    (48, 32, False, False, False),      # groups straddle block boundaries (pending lazy updates)
    (48, 32, True, False, False),
    (-1, 16, False, False, False),      # per-channel
    (64, 128, True, True, False),       # static groups under act order
    (64, 1, False, False, True),        # no lazy batching at all, symmetric
    (30, 7, True, False, False),
])
def test_gptq_matches_naive_obs(group_size, block_size, act_order, static_groups, sym):
    gen = _gen(17)
    n_in = 200
    W = torch.randn(40, n_in, generator=gen, dtype=torch.float64)
    X = _acts(1000, _mixing(n_in, gen, decades=2.0, channel_sigma=1.0), gen).double()
    X[:, 17] = 0.0                                                 # a dead input
    H = hessian(X)
    ref = _naive_gptq(W, H, 3, group_size, act_order=act_order, sym=sym, static_groups=static_groups)
    got = quantize_gptq(W, H, 3, group_size, block_size=block_size, act_order=act_order, sym=sym,
                        static_groups=static_groups)
    # float64 roundoff over 200 sequential O(1) updates is ~1e-13 (measured <= 3.2e-13); a single
    # differing rounding decision would show up as a full step (~0.1-1), far above 1e-9.
    assert (got - ref).abs().max().item() < 1e-9
    assert bool((got[:, 17] == 0).all())


@pytest.mark.parametrize("bits", [3, 4])
def test_gptq_beats_rtn_on_correlated_activations(bits):
    gen = _gen(18)
    n_in = 384
    W = torch.randn(192, n_in, generator=gen) / math.sqrt(n_in)
    A = _mixing(n_in, gen, decades=2.0)                            # cond(A) = 100, cond(H) = 1e4
    X_calib, X_eval = _acts(2048, A, gen), _acts(2048, A, gen)     # held-out evaluation set
    H = hessian(X_calib)
    W_rtn, W_gptq = quantize_rtn(W, bits), quantize_gptq(W, H, bits)
    e_rtn, e_gptq = _act(W_rtn, W, X_eval), _act(W_gptq, W, X_eval)
    assert e_gptq < e_rtn
    # Measured ratio 0.49-0.51 over three seeds at 3 and 4 bits; 0.7 guards against a silent
    # regression to RTN-like behaviour without being seed-fragile.
    assert e_gptq < 0.7 * e_rtn, (e_gptq, e_rtn)
    assert _act(W_gptq, W, X_calib) < _act(W_rtn, W, X_calib)     # GPTQ's own (in-sample) objective


@pytest.mark.parametrize("bits", [3, 4])
def test_act_order_at_least_as_good_on_heterogeneous_diag(bits):
    gen = _gen(19)
    n_in = 384
    W = torch.randn(192, n_in, generator=gen) / math.sqrt(n_in)
    A = _mixing(n_in, gen, decades=2.0, channel_sigma=1.0)
    X_calib, X_eval = _acts(2048, A, gen), _acts(2048, A, gen)
    H = hessian(X_calib)
    d = H.diagonal()
    assert (d.max() / d.min()).item() > 100                        # premise: heterogeneous diag(H)
    e_plain = _act(quantize_gptq(W, H, bits), W, X_eval)
    e_act = _act(quantize_gptq(W, H, bits, act_order=True), W, X_eval)
    e_static = _act(quantize_gptq(W, H, bits, act_order=True, static_groups=True), W, X_eval)
    # Act order is a heuristic, not a guarantee (greedy order + different group composition), hence
    # a 1% slack. In this regime it is in fact much better: 0.42-0.53x over five seeds, so the second
    # bound (0.8x) catches a silently disabled permutation.
    assert e_act <= 1.01 * e_plain and e_static <= 1.01 * e_plain, (e_act, e_static, e_plain)
    assert e_act < 0.8 * e_plain and e_static < 0.8 * e_plain, (e_act, e_static, e_plain)


def test_dead_inputs_are_zeroed():
    gen = _gen(20)
    W = torch.randn(16, 128, generator=gen)
    X = torch.randn(500, 128, generator=gen)
    X[:, [3, 77]] = 0.0
    H = hessian(X)
    assert H[3, 3].item() == 0.0 and H[77, 77].item() == 0.0
    for act_order in (False, True):
        Q = quantize_gptq(W, H, 4, 64, act_order=act_order)
        assert bool(torch.isfinite(Q).all())
        assert bool((Q[:, 3] == 0).all() and (Q[:, 77] == 0).all())
        assert _act(Q, W, X) < _act(quantize_rtn(W, 4, 64), W, X)


def test_gptq_does_not_modify_inputs():
    gen = _gen(21)
    W = torch.randn(16, 96, generator=gen).T.contiguous().T        # transposed layout: W.T is contiguous
    H = hessian(torch.randn(400, 96, generator=gen))
    W0, H0 = W.clone(), H.clone()
    quantize_gptq(W, H, 3, 32, act_order=True)
    assert torch.equal(W, W0) and torch.equal(H, H0)


# --------------------------------------------------------------------------------------------
# baseline table and equivalent bits
# --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def table_case():
    gen = _gen(22)
    n_in = 320
    W = torch.randn(96, n_in, generator=gen) / math.sqrt(n_in)
    A = _mixing(n_in, gen, decades=2.0, channel_sigma=0.5)
    X_calib, X_eval = _acts(2048, A, gen), _acts(1024, A, gen)
    return W, X_calib, X_eval, baseline_table(W, X_eval=X_eval, X_calib=X_calib)


def test_baseline_table_contents(table_case):
    W, X_calib, X_eval, t = table_case
    assert {"rtn", "int4_rtn", "int3_rtn", "int4_rtn_sym", "gptq4", "gptq3", "meta"} <= set(t)
    assert sorted(t["rtn"]) == [2, 3, 4, 5, 6, 8]
    W4 = quantize_rtn(W, 4, 128)
    assert t["int4_rtn"]["fro"] == _fro(W4, W) and t["int4_rtn"]["act"] == _act(W4, W, X_eval)
    assert t["int4_rtn"] == t["rtn"][4] and t["int3_rtn"] == t["rtn"][3]
    assert t["int4_rtn_sym"]["fro"] == _fro(quantize_rtn(W, 4, 128, sym=True), W)
    G4 = quantize_gptq(W, hessian(X_calib), 4, 128)
    assert t["gptq4"]["act"] == pytest.approx(_act(G4, W, X_eval), rel=1e-12)
    assert t["gptq4"]["hessian"] == t["meta"]["gptq_hessian"] == "X_calib"
    assert t["meta"]["gptq_identity_hessian"] is False
    assert t["gptq4"]["act"] < t["int4_rtn"]["act"] and t["gptq3"]["act"] < t["int3_rtn"]["act"]
    errs = [t["rtn"][b]["fro"] for b in sorted(t["rtn"])]
    assert all(a > b for a, b in zip(errs, errs[1:]))              # monotone RTN curve
    assert t["int4_rtn"]["bpw"] == pytest.approx(4 + 3 * 20 / 320)
    json.dumps(t)                                                  # serialisable for metrics.json


def test_baseline_table_fallbacks():
    gen = _gen(23)
    W = torch.randn(64, 256, generator=gen)
    t = baseline_table(W)
    assert all(e["act"] is None for e in t["rtn"].values()) and t["int4_rtn"]["act"] is None
    assert t["meta"]["gptq_hessian"] == "identity" and t["meta"]["gptq_identity_hessian"] is True
    assert t["gptq4"]["hessian"] == "identity"
    assert t["gptq4"]["fro"] == t["int4_rtn"]["fro"] and t["gptq3"]["fro"] == t["int3_rtn"]["fro"]
    with pytest.raises(ValueError):
        equivalent_bits(0.1, t, "act")
    X_eval = _acts(512, _mixing(256, gen, decades=1.0), gen)
    t2 = baseline_table(W, X_eval=X_eval, rtn_bits=(3, 4))
    assert t2["meta"]["gptq_hessian"] == "X_eval" and sorted(t2["rtn"]) == [3, 4]
    assert t2["gptq4"]["act"] < t2["int4_rtn"]["act"]


def test_equivalent_bits(table_case):
    W, X_calib, X_eval, t = table_case
    # On the curve's knots the interpolation is exact.
    assert equivalent_bits(t["int4_rtn"]["fro"], t) == pytest.approx(4.0, abs=1e-9)
    assert equivalent_bits(t["int4_rtn"]["act"], t, "act") == pytest.approx(4.0, abs=1e-9)
    assert equivalent_bits(t["int3_rtn"]["fro"], t) == pytest.approx(3.0, abs=1e-9)
    # Off the knots: drop 4 bits from the curve. The uniform-error model predicts
    # 3 + 2 log2(15/7) / log2(31/7) = 4.024 for the int4 error; 0.05 covers its <1% deviations.
    t35 = baseline_table(W, X_eval=X_eval, X_calib=X_calib, rtn_bits=(2, 3, 5, 6, 8))
    assert equivalent_bits(t35["int4_rtn"]["fro"], t35) == pytest.approx(4.0, abs=0.05)
    assert equivalent_bits(t35["int4_rtn"]["act"], t35, "act") == pytest.approx(4.0, abs=0.05)
    # JSON round trip (bit keys become strings).
    tj = json.loads(json.dumps(t))
    assert equivalent_bits(tj["int4_rtn"]["fro"], tj) == pytest.approx(4.0, abs=1e-9)
    # Extrapolation past 8 bits from the (6, 8) segment: e6 / e8 ~ 255/63 = 4.05, so a quarter of the
    # 8-bit error maps to 8 + 2 * 2 / log2(4.05) = 9.98 bits.
    assert equivalent_bits(t["rtn"][8]["fro"] / 4, t) == pytest.approx(10.0, abs=0.05)
    # GPTQ on correlated activations is worth more than its nominal 4 bits on the act metric.
    assert equivalent_bits(t["gptq4"]["act"], t, "act") > 4.5


# --------------------------------------------------------------------------------------------
# GPU smoke test and demo
# --------------------------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA/ROCm device")
def test_gpu_runs_and_agrees_with_cpu():
    gen = _gen(24)
    n_in = 320
    W = torch.randn(96, n_in, generator=gen) / math.sqrt(n_in)
    A = _mixing(n_in, gen, decades=2.0, channel_sigma=0.5)
    X_calib, X_eval = _acts(2048, A, gen), _acts(1024, A, gen)
    H = hessian(X_calib)
    Wg, Hg = W.cuda(), H.cuda()
    r = quantize_rtn(Wg, 4)
    assert r.is_cuda and r.dtype == torch.float32
    # RTN is min/max plus correctly rounded elementwise IEEE ops, so it must be bit-identical across
    # devices. (This caught PyTorch's GPU division-by-Python-scalar = multiply-by-reciprocal path.)
    for bits, sym in ((2, False), (4, False), (4, True), (8, True)):
        assert torch.equal(quantize_rtn(Wg, bits, sym=sym).cpu(), quantize_rtn(W, bits, sym=sym))
    assert torch.equal(quantize_gptq(Wg, torch.eye(n_in, dtype=torch.float64, device="cuda"), 4), r)
    g = quantize_gptq(Wg, Hg, 4)
    assert g.is_cuda
    # GPU and CPU float32 matmuls accumulate in different orders, which can flip an occasional rounding
    # decision; the activation error is a sum over all weights, so it must agree to ~1e-3.
    assert _act(g.cpu(), W, X_eval) == pytest.approx(_act(quantize_gptq(W, H, 4), W, X_eval), rel=1e-3)


def test_demo_main_prints_table(capsys):
    _main(["--out", "48", "--inp", "160", "--n-calib", "640", "--n-eval", "320", "--device", "cpu"])
    text = capsys.readouterr().out
    for name in ("rtn2", "int4_rtn", "int4_rtn_sym", "int3_rtn", "gptq4", "gptq3", "gptq4_actorder"):
        assert name in text
