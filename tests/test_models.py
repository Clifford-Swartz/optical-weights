"""Tests for owc/matrices.py, models/extract.py, models/swap.py.

Offline tests use synthetic matrices and a tiny randomly initialised Llama (CPU). Tests marked ``network``
need SmolLM2-135M / WikiText-2 / MiMo from the Hugging Face Hub (or the local HF cache); the SmolLM2 ones
also use the GPU when present (``gpu``; < 1 GB).

Floating-point tolerances follow the standard dot-product error bound (Higham, Accuracy and Stability of
Numerical Algorithms, Thm 3.1/3.4): any summation order of an n-term float32 dot product satisfies
``|fl(x.w) - x.w| <= gamma_n |x|.|w|`` with ``gamma_n = n u / (1 - n u)``, ``u = 2^-24``. Two float32
evaluations of the same exact product therefore differ by at most ``(gamma_n1 + gamma_n2) |x|.|w|``.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from models import extract as ex
from models.swap import (
    MatrixLinear,
    OpticalLinear,
    lift,
    nll_from_ids,
    quantize_rtn_fallback,
    restore_layer,
    swap_layer,
    swapped,
)
from owc.config import MatrixSpec
from owc.matrices import haar_orthogonal, load_matrix, matrix_label, synthetic_matrix

U32 = 2.0 ** -24


def gamma(n: int) -> float:
    return n * U32 / (1 - n * U32)


def dot_bound(X: torch.Tensor, W: torch.Tensor, n_terms: float) -> torch.Tensor:
    """gamma_{n_terms} * (|X| @ |W|^T) in float64: elementwise bound for float32 X @ W^T rounding."""
    return gamma(int(math.ceil(n_terms))) * (X.double().abs() @ W.double().abs().T)


# ------------------------------------------------------------------------------------------------------
# synthetic matrices
# ------------------------------------------------------------------------------------------------------

def test_gaussian_scale_and_seeding():
    m, n = 512, 256
    W, meta = synthetic_matrix("gaussian", m, n, seed=0)
    assert W.dtype == torch.float32 and W.shape == (m, n) and meta["kind"] == "gaussian"
    # E[W_ij^2] = 1/n; the estimate over m*n entries has relative std sqrt(2/(m n)) = 0.39%: 8 sigma -> 3%
    assert abs(float(W.double().pow(2).mean()) * n - 1.0) < 0.03
    assert torch.equal(W, synthetic_matrix("gaussian", m, n, seed=0)[0])
    assert not torch.equal(W, synthetic_matrix("gaussian", m, n, seed=1)[0])


@pytest.mark.parametrize("m,n", [(256, 256), (100, 300), (300, 100)])
def test_orthogonal_is_orthogonal(m, n):
    W = load_matrix(MatrixSpec(kind="orthogonal", m=m, n=n, seed=2)).W.double()
    # float32 rounding of an exactly orthogonal float64 matrix moves Gram entries by ~u = 6e-8 << 1e-5
    if m <= n:
        assert torch.allclose(W @ W.T, torch.eye(m, dtype=torch.float64), atol=1e-5, rtol=0)
    if m >= n:
        assert torch.allclose(W.T @ W, torch.eye(n, dtype=torch.float64), atol=1e-5, rtol=0)


def test_haar_moments():
    """Haar O(n), n >= 4: tr(Q) has the first n moments of N(0, 1) (Diaconis-Shahshahani), det = +-1 equally.

    400 draws of 8 x 8: std of mean(tr) = 0.05, of mean(tr^2) = sqrt(2/400) = 0.071, of mean(det) = 0.05;
    thresholds are 5 sigma. Without the sign fix the QR factor is biased (E tr Q != 0).
    """
    g = torch.Generator().manual_seed(123)
    Qs = torch.stack([haar_orthogonal(8, g) for _ in range(400)])
    tr = Qs.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert abs(float(tr.mean())) < 0.25
    assert abs(float((tr ** 2).mean()) - 1.0) < 0.36
    assert abs(float(torch.linalg.det(Qs).mean())) < 0.25
    assert torch.allclose(Qs @ Qs.transpose(1, 2), torch.eye(8, dtype=torch.float64).expand(400, 8, 8), atol=1e-12)


def test_lowrank_rank():
    r = 12
    W = load_matrix(MatrixSpec(kind="lowrank", m=200, n=150, rank=r, seed=4)).W.double()
    s = torch.linalg.svdvals(W)
    # Weyl: float32 rounding moves singular values by <= ||dW||_F ~ u ||W||_F = 2e-7
    assert torch.allclose(s[:r], torch.ones(r, dtype=torch.float64), atol=1e-5, rtol=0)
    assert float(s[r:].max()) < 1e-5
    assert int(torch.linalg.matrix_rank(W, atol=1e-4)) == r


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_heavytail_spectrum_slope(alpha):
    k = 192
    W = load_matrix(MatrixSpec(kind="heavytail", m=k, n=k, alpha=alpha, seed=5)).W.double()
    s = torch.linalg.svdvals(W)
    i = torch.arange(1, k + 1, dtype=torch.float64)
    target = i.pow(-alpha)
    # Weyl bound again: |s_i - target_i| <= ||dW||_F ~ u ||W||_F < 2e-7; 1e-6 leaves a 5x margin
    assert float((s - target).abs().max()) < 1e-6
    slope = torch.linalg.lstsq(torch.stack([i.log(), torch.ones_like(i)], 1), s.log().unsqueeze(1)).solution[0, 0]
    assert abs(float(slope) + alpha) < 1e-3


def test_synthetic_errors():
    with pytest.raises(ValueError):
        synthetic_matrix("lowrank", 10, 10, rank=11)
    with pytest.raises(ValueError):
        synthetic_matrix("nope", 10, 10)
    with pytest.raises(ValueError):
        load_matrix(MatrixSpec(kind="gaussian", m=8, n=8, block=[4, 4, 5, 2]))


def test_block_slicing_and_label():
    full = load_matrix(MatrixSpec(kind="gaussian", m=64, n=96, seed=7))
    blk = load_matrix(MatrixSpec(kind="gaussian", m=64, n=96, seed=7, block=[8, 32, 16, 48]))
    assert torch.equal(blk.W, full.W[8:24, 32:80])
    assert blk.meta["full_shape"] == [64, 96] and blk.meta["block"] == [8, 32, 16, 48]
    assert blk.X_train is None and blk.X_eval is None
    assert matrix_label(MatrixSpec(source="smollm2", layer=15, name="q_proj")) == "smollm2.L15.q_proj"


def test_file_source(tmp_path):
    g = torch.Generator().manual_seed(0)
    W = torch.randn(20, 30, generator=g)
    X = torch.randn(50, 30, generator=g)
    p = tmp_path / "m.pt"
    torch.save({"W": W, "X": X}, p)
    b = load_matrix(MatrixSpec(source="file", path=str(p), n_act_train=40, n_act_eval=10, block=[2, 5, 10, 20]))
    assert torch.equal(b.W, W[2:12, 5:25])
    assert torch.equal(b.X_train, X[:40, 5:25]) and torch.equal(b.X_eval, X[40:50, 5:25])
    torch.save({"W": W, "X_train": X[:30], "X_eval": X[30:]}, p)
    b = load_matrix(MatrixSpec(source="file", path=str(p), n_act_train=8, n_act_eval=4))
    assert torch.equal(b.X_train, X[:8]) and torch.equal(b.X_eval, X[30:34])
    import numpy as np

    np.save(tmp_path / "w.npy", W.numpy())
    b = load_matrix(MatrixSpec(source="file", path=str(tmp_path / "w.npy")))
    assert torch.equal(b.W, W) and b.X_train is None


# ------------------------------------------------------------------------------------------------------
# dequantisation (offline, exact)
# ------------------------------------------------------------------------------------------------------

def test_dequant_mxfp4_exact():
    g = torch.Generator().manual_seed(0)
    R, C, blk = 4, 64, 32
    codes = torch.randint(0, 16, (R, C), generator=g, dtype=torch.uint8)
    scales = torch.randint(110, 140, (R, C // blk), generator=g, dtype=torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)          # element 2k in the low nibble
    lut = torch.tensor(ex.FP4_E2M1_VALUES, dtype=torch.float64)
    expect = lut[codes.long()] * torch.pow(2.0, scales.double() - 127).repeat_interleave(blk, 1)
    W = ex.dequant_mxfp4(packed, scales, blk)
    assert W.dtype == torch.float32 and torch.equal(W.double(), expect)      # exact: e2m1 * 2^k
    assert torch.equal(ex.unpack_fp4_codes(packed), codes)
    assert not torch.equal(ex.unpack_fp4_codes(packed, low_nibble_first=False), codes)


def test_dequant_fp8_block_exact():
    g = torch.Generator().manual_seed(1)
    R, C = 200, 300
    w = (torch.randn(R, C, generator=g) * 50).clamp(-400, 400).to(torch.float8_e4m3fn)
    s = torch.rand(math.ceil(R / 128), math.ceil(C / 128), generator=g) + 0.5
    W = ex.dequant_fp8_block(w, s, (128, 128))
    i, j = torch.meshgrid(torch.arange(R), torch.arange(C), indexing="ij")
    assert torch.equal(W, w.float() * s[i // 128, j // 128])
    with pytest.raises(NotImplementedError):
        ex.dequant_fp8_block(w, torch.ones(3, 3), (128, 128))


def test_activation_stats_detects_outlier():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4096, 64, generator=g)
    X[:, 17] *= 20.0
    s = ex.activation_stats(X)
    assert s["outlier_channels"] == [17]
    assert s["top_channels"][0]["ch"] == 17 and 18 < s["chan_rms_max_over_median"] < 22
    assert s["max_over_rms"] > 20


# ------------------------------------------------------------------------------------------------------
# MatrixLinear / OpticalLinear (offline)
# ------------------------------------------------------------------------------------------------------

def _rand(shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_matrix_linear_exact():
    W, b, x = _rand((40, 24), 0), _rand((40,), 1), _rand((7, 5, 24), 2)
    lin = nn.Linear(24, 40)
    with torch.no_grad():
        lin.weight.copy_(W)
        lin.bias.copy_(b)
    ml = MatrixLinear(W, b)
    assert torch.equal(ml(x), lin(x))                         # same F.linear call on identical operands
    xb = x.to(torch.bfloat16)
    yb = ml(xb)
    assert yb.dtype == torch.bfloat16
    assert torch.equal(yb, F.linear(xb.float(), W, b).to(torch.bfloat16))


def test_optical_linear_signed_and_pair_reproduce_linear():
    M, N = 48, 96
    W, x = _rand((M, N), 3), _rand((64, N), 4)
    ref = x @ W.T
    for enc, n_lift in (("signed", N), ("pair", 2 * N)):
        ol = OpticalLinear.from_dense(W, enc)
        y = ol(x)
        assert y.shape == ref.shape and y.dtype == torch.float32
        # both sides are float32 dot products of the same exact value: gamma_N + gamma_{N_lift}
        assert ((y - ref).double().abs() <= dot_bound(x, W, N + n_lift)).all()
        W_odd, W_even = ol.dense_parts()
        assert torch.equal(W_odd, W) and torch.equal(W_even, torch.zeros_like(W))


def test_optical_linear_ignores_imaginary_part_and_hooks():
    M, N = 16, 20
    W, V, x = _rand((M, N), 5), _rand((M, N), 6), _rand((9, N), 7)
    calls = {"dac": 0, "det": 0}

    def dac(z):
        calls["dac"] += 1
        assert z.shape == (9, 2 * N) and not z.is_complex()
        return z

    def det(c):
        calls["det"] += 1
        assert c.dtype == torch.complex64 and c.shape == (9, M)
        return c.real

    C = torch.complex(torch.cat([W, -W], 1), torch.cat([V, V], 1))
    fast = OpticalLinear([{"r0": 0, "c0": 0, "C": C, "encoding": "pair"}])
    hooked = OpticalLinear([{"r0": 0, "c0": 0, "C": C, "encoding": "pair"}], dac=dac, detector=det)
    ref = x @ W.T
    for mod in (fast, hooked):
        assert ((mod(x) - ref).double().abs() <= dot_bound(x, W, 3 * N)).all()
    assert calls == {"dac": 1, "det": 1}
    hooked.set_noise(None, None)
    assert torch.equal(hooked(x), fast(x))
    # a noisy detector actually acts on the output
    noisy = OpticalLinear([{"r0": 0, "c0": 0, "C": C, "encoding": "pair", "detector": lambda c: c.real + 1.0}])
    # |y| <= sum|x||W| ~ 13 here: the two paths' rounding (gamma_40 * 13 ~ 3e-5 worst case) plus one ulp(14)
    assert torch.allclose(noisy(x) - fast(x), torch.ones(9, M), atol=1e-4, rtol=0)


def test_optical_linear_split_tiles_assemble():
    M, N = 70, 100
    W, x, b = _rand((M, N), 8), _rand((33, N), 9), _rand((M,), 10)
    rows, cols = [(0, 40), (40, 30)], [(0, 64), (64, 36)]
    tiles = []
    k = 0
    for r0, m in rows:
        for c0, n in cols:
            blk = W[r0:r0 + m, c0:c0 + n]
            s = torch.rand(m, generator=torch.Generator().manual_seed(k)) + 0.5 if k % 2 else 0.25
            enc = "pair" if k in (1, 2) else "signed"
            sv = s.unsqueeze(1) if isinstance(s, torch.Tensor) else s
            C = blk / sv if enc == "signed" else torch.cat([blk, -blk], 1) / sv
            tiles.append({"r0": r0, "c0": c0, "C": C.to(torch.complex64), "scale": s, "encoding": enc})
            k += 1
    ol = OpticalLinear(tiles, in_features=N, out_features=M, bias=b)
    y = ol(x)
    ref = x @ W.T + b
    # per tile: C = blk / s and s * (...) add 2 roundings, the lifted dot product has <= 2*64 terms, the
    # two column tiles are summed (1 more) and the bias added (1 more); reference: N terms + bias
    bound = dot_bound(x, W, 2 * 64 + 4 + N + 1) + 2 * U32 * b.double().abs()
    assert ((y - ref).double().abs() <= bound).all()
    W_odd, W_even = ol.dense_parts()
    assert torch.allclose(W_odd, W, rtol=4 * U32, atol=0) and torch.equal(W_even, torch.zeros_like(W))
    # residual-only module and residual + tiles
    R = _rand((M, N), 11)
    assert torch.equal(OpticalLinear([], residual=R)(x), x @ R.T)
    both = OpticalLinear(tiles, in_features=N, out_features=M, residual=R)
    assert ((both(x) - x @ (W + R).T).double().abs() <= dot_bound(x, W.abs() + R.abs(), 2 * 64 + 4 + 2 * N + 2)).all()


def test_optical_linear_pair_general_is_odd_plus_even():
    M, N = 12, 18
    A, B, x = _rand((M, N), 12), _rand((M, N), 13), _rand((40, N), 14)
    ol = OpticalLinear([{"r0": 0, "c0": 0, "C": torch.cat([A, B], 1), "encoding": "pair", "scale": 2.0}])
    W_odd, W_even = ol.dense_parts()
    assert torch.allclose(W_odd, A - B) and torch.allclose(W_even, A + B)
    ref = x @ W_odd.T + x.abs() @ W_even.T
    assert torch.allclose(ol(x), ref, rtol=1e-5, atol=1e-5)   # float32 sums of O(N) unit-scale terms
    assert torch.equal(lift(torch.tensor([[1.0, -2.0]]), "pair"), torch.tensor([[1.0, 0.0, 0.0, 2.0]]))


def test_optical_linear_validation():
    with pytest.raises(ValueError):
        OpticalLinear([{"r0": 0, "c0": 0, "C": torch.zeros(4, 5), "encoding": "pair"}])     # odd N_lift
    with pytest.raises(ValueError):
        OpticalLinear([{"r0": 0, "c0": 0, "C": torch.zeros(4, 6), "scale": torch.ones(3)}])
    with pytest.raises(ValueError):
        OpticalLinear([{"r0": 2, "c0": 0, "C": torch.zeros(4, 6)}], in_features=6, out_features=5)


def test_rtn_fallback_matches_baselines():
    B = pytest.importorskip("owc.baselines")
    W = _rand((96, 576), 15) * 0.05
    W[3, :128] = 0.0                                       # an all-zero group
    W[5, 128:256] = W[5, 128:256].abs()                    # a group without negative entries
    for bits in (3, 4):
        for sym in (False, True):
            assert torch.equal(quantize_rtn_fallback(W, bits, 128, sym), B.quantize_rtn(W, bits, 128, sym))


# ------------------------------------------------------------------------------------------------------
# tiny Llama (offline, CPU): capture hooks, swaps, NLL
# ------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=101, hidden_size=48, intermediate_size=80, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    model.requires_grad_(False)
    ids = torch.randint(0, 101, (5 * 32 + 7,), generator=torch.Generator().manual_seed(1))
    return model, ids


def _record_inputs(model, ids, seq_len, mods):
    """Forward all windows at once with pre-hooks recording (windows*seq_len, d) inputs of ``mods``."""
    rec, hooks = {}, []
    for key, mod in mods.items():
        hooks.append(mod.register_forward_pre_hook(
            lambda m, a, _k=key: rec.__setitem__(_k, a[0].reshape(-1, a[0].shape[-1]).clone())))
    nw = ids.numel() // seq_len
    try:
        with torch.no_grad():
            ex.decoder(model)(input_ids=ids[: nw * seq_len].reshape(nw, seq_len), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return rec


def test_capture_hooks_record_true_inputs(tiny):
    model, ids = tiny
    seq_len, nw = 32, 5
    T = nw * seq_len
    lks = [(0, k) for k in ex.ACT_KEYS] + [(2, k) for k in ex.ACT_KEYS]
    # n = T -> every window is run, in one batch: the computation is identical to the reference pass
    got = ex.capture_from_ids(model, ids, lks, n=T, seq_len=seq_len, seed=3, batch_size=nw)
    pos = ex.sample_positions(T, T, 3)
    for layer in (0, 2):
        ref = _record_inputs(model, ids, seq_len, {k: ex.get_linear(model, layer, ex.KEY_MODULE[k]) for k in ex.ACT_KEYS})
        for k in ex.ACT_KEYS:
            assert torch.equal(got[(layer, k)], ref[k][pos]), (layer, k)
    # smaller batches and a subset of positions: same values up to GEMM blocking differences
    sub = ex.capture_from_ids(model, ids, lks, n=50, seq_len=seq_len, seed=3, batch_size=2)
    for lk in lks:
        torch.testing.assert_close(sub[lk], got[lk][:50], rtol=1e-5, atol=1e-6)
    assert torch.equal(ex.sample_positions(T, 50, 3), pos[:50])                 # prefix consistency


def test_shared_inputs_qkv_gate_up(tiny):
    model, ids = tiny
    names = ex.LINEAR_NAMES
    rec = _record_inputs(model, ids, 32, {nm: ex.get_linear(model, 1, nm) for nm in names})
    assert torch.equal(rec["k_proj"], rec["q_proj"]) and torch.equal(rec["v_proj"], rec["q_proj"])
    assert torch.equal(rec["up_proj"], rec["gate_proj"])


def test_q_proj_of_captured_equals_module_output(tiny):
    model, ids = tiny
    seq_len, nw = 32, 5
    q = ex.get_linear(model, 1, "q_proj")
    outs = []
    h = q.register_forward_hook(lambda m, a, o: outs.append(o.reshape(-1, o.shape[-1]).clone()))
    try:
        X = ex.capture_from_ids(model, ids, [(1, "attn_in")], n=60, seq_len=seq_len, seed=0, batch_size=nw)[(1, "attn_in")]
        with torch.no_grad():
            ex.decoder(model)(input_ids=ids[: nw * seq_len].reshape(nw, seq_len), use_cache=False)
    finally:
        h.remove()
    pos = ex.sample_positions(nw * seq_len, 60, 0)
    y_hook = outs[-1][pos]
    y_cap = F.linear(X, q.weight)
    assert ((y_cap - y_hook).double().abs() <= 2 * dot_bound(X, q.weight, X.shape[1])).all()


def test_swap_matrix_and_optical_linear_tiny(tiny):
    model, ids = tiny
    x = ids[:64].reshape(2, 32)
    with torch.no_grad():
        ref = model(input_ids=x).logits
        originals_before = {nm: ex.get_linear(model, 1, nm) for nm in ex.LINEAR_NAMES}
        mods = {nm: MatrixLinear(ex.get_linear_weight(model, 1, nm)) for nm in ex.LINEAR_NAMES}
        orig = swap_layer(model, 1, mods)
        assert all(isinstance(ex.get_linear(model, 1, nm), MatrixLinear) for nm in ex.LINEAR_NAMES)
        assert torch.equal(model(input_ids=x).logits, ref)         # identical F.linear calls
        restore_layer(model, 1, orig)
        assert all(ex.get_linear(model, 1, nm) is originals_before[nm] for nm in ex.LINEAR_NAMES)
        opt = {nm: OpticalLinear.from_dense(ex.get_linear_weight(model, 1, nm), "pair") for nm in ex.LINEAR_NAMES}
        with swapped(model, 1, opt):
            out = model(input_ids=x).logits
        # each linear output moves by <= (gamma_N + gamma_2N)|x||W| ~ 1e-5 relative; the random-init network
        # does not amplify perturbations (logit Lipschitz ~ 1), so 1e-4 relative is a safe float32 margin
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        assert torch.equal(model(input_ids=x).logits, ref)          # restored by the context manager
        with pytest.raises(ValueError):
            swap_layer(model, 1, {"q_proj": MatrixLinear(torch.zeros(48, 48)), "k_proj": MatrixLinear(torch.zeros(7, 48))})
        assert ex.get_linear(model, 1, "q_proj") is originals_before["q_proj"]     # rolled back


def test_nll_matches_hf_loss_and_is_deterministic(tiny):
    model, ids = tiny
    seq_len = 32
    total, count, nw = nll_from_ids(model, ids, seq_len=seq_len, batch_size=2)
    assert nw == 5 and count == 5 * 31
    with torch.no_grad():
        x = ids[: nw * seq_len].reshape(nw, seq_len)
        hf = model(input_ids=x, labels=x).loss       # mean NLL over the same 5 * 31 predicted tokens
    assert abs(total / count - float(hf)) < 1e-5 * float(hf)   # float32 logits, different summation order
    assert nll_from_ids(model, ids, seq_len=seq_len, batch_size=2) == (total, count, nw)
    t2, c2, _ = nll_from_ids(model, ids, seq_len=seq_len, max_windows=2)
    assert c2 == 2 * 31 and t2 < total


# ------------------------------------------------------------------------------------------------------
# SmolLM2-135M (network; GPU when available)
# ------------------------------------------------------------------------------------------------------

def _require_hub(repo: str) -> None:
    """Skip when the Hub is unreachable and nothing is cached (probe only; real failures are not masked)."""
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(repo, "config.json")
    except Exception as e:
        pytest.skip(f"{repo} unavailable (offline, no cache): {type(e).__name__}")


@pytest.fixture(scope="module")
def smollm2():
    _require_hub("HuggingFaceTB/SmolLM2-135M")
    model, tok = ex.load_model("smollm2")
    yield model, tok
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.network
@pytest.mark.gpu
def test_smollm2_range_read_matches_model(smollm2):
    model, _ = smollm2
    for layer, nm in ((0, "q_proj"), (15, "k_proj"), (29, "down_proj")):
        W = ex.read_weight("smollm2", layer, nm, cache=False)
        assert torch.equal(W, ex.get_linear_weight(model, layer, nm).cpu())    # bf16 -> fp32 is exact


@pytest.mark.network
@pytest.mark.gpu
def test_smollm2_hooks_capture_true_inputs(smollm2):
    model, tok = smollm2
    seq_len, nw = 128, 4
    ids = ex.wikitext2_ids(tok, "validation")[: nw * seq_len]
    q = ex.get_linear(model, 15, "q_proj")
    outs = []
    h = q.register_forward_hook(lambda m, a, o: outs.append(o.reshape(-1, o.shape[-1]).float().cpu()))
    try:
        X = ex.capture_from_ids(model, ids, [(15, "attn_in")], n=96, seq_len=seq_len, seed=0, batch_size=nw)[(15, "attn_in")]
        with torch.no_grad():
            ex.decoder(model)(input_ids=ids.reshape(nw, seq_len).to(q.weight.device), use_cache=False)
    finally:
        h.remove()
    y_hook = outs[-1][ex.sample_positions(nw * seq_len, 96, 0)]
    Wq = q.weight.detach().float().cpu()
    y_cap = (X.double() @ Wq.double().T)                     # exact-ish reference of q_proj(X_captured)
    # the GPU GEMM inside the model is within gamma_576 |X||W| of the exact product of the same operands
    assert ((y_hook.double() - y_cap).abs() <= dot_bound(X, Wq, X.shape[1]) + 1e-30).all()


@pytest.mark.network
@pytest.mark.gpu
def test_smollm2_swaps_preserve_logits(smollm2):
    model, tok = smollm2
    dev = next(model.parameters()).device
    x = ex.wikitext2_ids(tok, "validation")[:512].reshape(2, 256).to(dev)
    with torch.no_grad():
        ref = model(input_ids=x).logits
        mods = {nm: MatrixLinear(ex.get_linear_weight(model, 15, nm)) for nm in ex.LINEAR_NAMES}
        with swapped(model, 15, mods):
            assert torch.equal(model(input_ids=x).logits, ref)   # same F.linear kernel on identical operands
        opt = {"q_proj": OpticalLinear.from_dense(ex.get_linear_weight(model, 0, "q_proj"), "pair"),
               "down_proj": OpticalLinear.from_dense(ex.get_linear_weight(model, 0, "down_proj"), "signed")}
        with swapped(model, 0, opt):
            out = model(input_ids=x).logits
    # q/down outputs move by float32 rounding only (pair: 2N-term sums vs N-term); propagated through 30
    # layers this gave max |dlogit| = 9.4e-5 (rms 1.2e-5) on these windows, logits up to |39| (rms 8.6).
    # atol 2e-3 is a 20x margin; relative error is meaningless for logits near 0, hence the small rtol.
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-3)


@pytest.mark.network
@pytest.mark.gpu
def test_smollm2_perplexity_short_slice(smollm2):
    from models.swap import perplexity

    model, tok = smollm2
    p1 = perplexity(model, tok, seq_len=256, max_windows=4)
    p2 = perplexity(model, tok, seq_len=256, max_windows=4)
    assert math.isfinite(p1) and 1.0 < p1 < 200.0
    assert p1 == p2                                            # deterministic
    ids = ex.wikitext2_ids(tok, "test")[: 4 * 256].reshape(4, 256).to(next(model.parameters()).device)
    with torch.no_grad():
        hf = float(model(input_ids=ids, labels=ids).loss)    # HF's own mean NLL on the same windows
    assert abs(math.log(p1) - hf) < 1e-5 * hf                 # chunked float32 head vs full logits


@pytest.mark.network
def test_load_matrix_smollm2_with_cached_activations():
    if not all(ex._act_cache_ok(ex.act_path("smollm2", 0, "attn_in", s), n, 512, 0, "float32")
               for s, n in (("train", 8192), ("eval", 2048))):
        pytest.skip("activation cache missing: run `python -m models.extract --model smollm2 --layers 0 15 29`")
    b = load_matrix(MatrixSpec(source="smollm2", layer=0, name="q_proj", n_act_train=1024, n_act_eval=256,
                               block=[0, 64, 128, 256]))
    assert b.W.shape == (128, 256) and b.X_train.shape == (1024, 256) and b.X_eval.shape == (256, 256)
    full = ex.load_activations("smollm2", 0, "attn_in", "train", n=1024, compute=False)
    assert torch.equal(b.X_train, full[:, 64:320])
    assert b.meta["act_key"] == "attn_in" and b.meta["repo"] == "HuggingFaceTB/SmolLM2-135M"
    wo = ex.act_positions("smollm2", 0, "q_proj", "train", n=1024)
    assert wo.shape == (1024, 2) and int(wo[:, 1].max()) < 512 and int(wo[:, 1].min()) >= 0
    # sampling without replacement: no (window, offset) pair repeats
    assert torch.unique(wo[:, 0] * 512 + wo[:, 1]).numel() == 1024


@pytest.mark.network
def test_mimo_expert_dequant():
    _require_hub(ex.MIMO_REPO)
    b = load_matrix(MatrixSpec(source="mimo", layer=5, name="experts.0.gate_proj", block=[0, 0, 256, 512]))
    assert b.W.shape == (256, 512) and b.X_train is None and b.meta["stored_format"] == "mxfp4"
    W, _ = ex.read_mimo_weight(5, "experts.0.gate_proj")
    assert W.shape == (2048, 6144) and torch.isfinite(W).all()
    # OCP MX scale choice: every 32-block's absmax is 4 or 6 times its power-of-two scale
    sc = ex.read_tensor(ex.MIMO_REPO, "model.layers.5.mlp.experts.0.gate_proj.weight_scale")
    ratio = W.view(2048, 192, 32).abs().amax(-1) / torch.pow(2.0, sc.float() - 127)
    assert set(torch.unique(ratio).tolist()) <= {4.0, 6.0}
