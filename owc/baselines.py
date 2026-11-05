"""Quantisation baselines (plan section 6): INT-k round-to-nearest with g128 groups, GPTQ, the baseline
table every optical result is reported against, and the equivalent bit-width.

Conventions
-----------
* ``W`` is (out, in) like ``nn.Linear.weight``: ``y = W x``; activations ``X`` are (n, in), ``Y = X W^T``.
* **Groups ("g128").** Each output row is split along the *input* dimension into consecutive groups
  ``[0, g), [g, 2g), ...``; every (row, group) pair has its own scale and zero point (the GPTQ / AWQ
  "g128" convention). When ``in`` is not a multiple of ``g`` the last group is partial
  (576 = 4 x 128 + 64). ``group_size <= 0`` or ``group_size >= in`` means one group per row
  (per-channel).
* **Quantiser.** Min-max, b bits, ``maxq = 2^b - 1``; a port of ``Quantizer.find_params`` /
  ``quantize`` in the GPTQ reference code (IST-DASLab/gptq, ``quant.py``). For the values w of one group::

      x_min = min(0, min w),   x_max = max(0, max w)        (the range always contains 0)
      x_min, x_max = -1, +1    if x_min == x_max == 0       (all-zero group; reproduced as 0)
      asymmetric:  D = (x_max - x_min) / maxq,   z = clamp(round(-x_min / D), 0, maxq)   (integer)
      symmetric:   a = max(-x_min, x_max),       D = 2 a / maxq,   z = (maxq + 1) / 2 = 2^(b-1)
      q = clamp(round(w / D) + z, 0, maxq),      w_hat = D (q - z)

  ``round`` is round-half-to-even (``torch.round``, as in the reference). Because z is an integer the
  asymmetric grid contains 0 exactly; a constant group c is reproduced (to an ulp) as c.
  The symmetric grid is D * {-2^(b-1), ..., 2^(b-1) - 1} = [-a 2^b / maxq, a (2^b - 2) / maxq]: the
  repo's convention, under which the largest positive values are clipped by at most D/2.
  *Deviation (symmetric only):* the reference sets ``x_min = -a`` only where ``x_min < 0``, so a group
  without negative entries keeps ``x_min = 0``, ``D = a / maxq`` with ``z = 2^(b-1)`` and loses the
  upper half of its range to clipping. We use ``x_min = -a`` unconditionally (the evident intent).
  Groups containing a negative value, i.e. every realistic weight group, are unaffected.
* **Errors** are relative and not squared, computed by ``owc.metrics`` with ``fit_scale=False`` (the
  baselines carry their own scales; there is no detector gain to fit):
  ``"fro" = ||W_hat - W||_F / ||W||_F``, ``"act" = ||X_eval (W_hat - W)^T||_F / ||X_eval W^T||_F``.
* **Storage cost** (``storage_bits_per_weight``, the table's ``"bpw"``): b bits per weight plus, per
  group, an fp16 scale and (asymmetric only) a b-bit integer zero point:
  ``bpw = b + ceil(in / g) (16 + b [asym]) / in``; INT4 g128 at in = 576 is 4.174 bits per weight.

Precision: RTN and GPTQ compute in float32 (float64 when ``W`` is float64) on ``W``'s device and return
``W``'s dtype; Hessians, damping and the Cholesky factorisations are float64.

References
----------
* E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for
  Generative Pre-trained Transformers", ICLR 2023, arXiv:2210.17323; code github.com/IST-DASLab/gptq
  (``quant.py``: ``Quantizer``, ``quantize``; ``gptq.py``: ``GPTQ.fasterquant``).
* E. Frantar, D. Alistarh, "Optimal Brain Compression", NeurIPS 2022 (OBQ, the greedy OBS quantiser
  GPTQ accelerates); B. Hassibi, D. Stork, "Optimal Brain Surgeon", NeurIPS 1992.
* J. Lin et al., "AWQ: Activation-aware Weight Quantization", MLSys 2024 (g128 along the input dim).
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Iterable, Optional, Sequence

import torch
from torch import Tensor

from owc import metrics

__all__ = [
    "quantize_rtn",
    "quant_params",
    "hessian",
    "quantize_gptq",
    "baseline_table",
    "equivalent_bits",
    "storage_bits_per_weight",
    "resolve_group_size",
]

#: Default GPTQ settings used by ``baseline_table`` (the GPTQ paper's / reference repo's defaults).
GPTQ_DEFAULTS: dict = {"damp": 0.01, "act_order": False, "block_size": 128, "sym": False,
                       "static_groups": False}


# --------------------------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------------------------

def _check_matrix(W, name: str = "W") -> Tensor:
    W = torch.as_tensor(W)
    if W.ndim != 2 or W.shape[0] == 0 or W.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty (out, in) matrix, got shape {tuple(W.shape)}")
    if not W.is_floating_point():
        raise TypeError(f"{name} must be a real floating-point tensor, got {W.dtype}")
    if not bool(torch.isfinite(W).all()):
        raise ValueError(f"{name} contains non-finite values")
    return W.detach()


def _maxq(bits: int) -> int:
    if int(bits) != bits or not 1 <= int(bits) <= 16:
        raise ValueError(f"bits must be an integer in [1, 16], got {bits}")
    return 2 ** int(bits) - 1


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """float64 inputs are processed in float64, everything else (fp32/fp16/bf16) in float32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def resolve_group_size(group_size: int, in_features: int) -> int:
    """Effective group length along the input dimension: ``group_size <= 0`` or ``>= in`` -> ``in``
    (per-channel), otherwise ``group_size``."""
    g = int(group_size)
    return in_features if g <= 0 or g >= in_features else g


# --------------------------------------------------------------------------------------------
# min-max quantiser (GPTQ reference conventions)
# --------------------------------------------------------------------------------------------

def _minmax_params(x: Tensor, maxq: int, sym: bool, dim: int) -> tuple[Tensor, Tensor]:
    """Scale D and integer zero point z of the min-max quantiser, reducing ``x`` over ``dim``.

    Implements the module-docstring equations (port of ``Quantizer.find_params``, ``weight=True``).
    ``maxq`` is divided as a 0-dim tensor on ``x``'s device: PyTorch's CUDA/HIP kernel turns division
    by a Python scalar into multiplication by its reciprocal (up to 1 ulp off), which made GPU and CPU
    scales differ; with true division both devices give bit-identical RTN results."""
    xmin = x.amin(dim=dim).clamp(max=0.0)
    xmax = x.amax(dim=dim).clamp(min=0.0)
    if sym:
        xmax = torch.maximum(-xmin, xmax)
        xmin = -xmax
    flat = (xmin == 0) & (xmax == 0)
    xmin = torch.where(flat, -1.0, xmin)
    xmax = torch.where(flat, 1.0, xmax)
    scale = (xmax - xmin) / xmax.new_full((), float(maxq))
    if sym:
        zero = torch.full_like(scale, float((maxq + 1) // 2))
    else:
        zero = torch.round(-xmin / scale).clamp_(0, maxq)
    return scale, zero


def _quantize(x: Tensor, scale: Tensor, zero: Tensor, maxq: int) -> Tensor:
    """``D (clamp(round(x / D) + z, 0, maxq) - z)``: the reference ``quantize`` (dequantised output)."""
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def quant_params(W: Tensor, bits: int, group_size: int = 128, sym: bool = False) -> tuple[Tensor, Tensor]:
    """Per-(row, group) scale D and zero point z of the RTN quantiser.

    Returns ``(scale, zero)``, each (out, n_groups) in the compute dtype (float32, or float64 for a
    float64 ``W``), ``n_groups = ceil(in / g)``; the last group may be partial."""
    W = _check_matrix(W)
    maxq = _maxq(bits)
    out_f, in_f = W.shape
    g = resolve_group_size(group_size, in_f)
    Wc = W.to(_compute_dtype(W.dtype))
    n_full, rem = divmod(in_f, g)
    scales, zeros = [], []
    if n_full:
        s, z = _minmax_params(Wc[:, : n_full * g].reshape(out_f, n_full, g), maxq, sym, dim=-1)
        scales.append(s)
        zeros.append(z)
    if rem:
        s, z = _minmax_params(Wc[:, n_full * g:], maxq, sym, dim=-1)
        scales.append(s.unsqueeze(-1))
        zeros.append(z.unsqueeze(-1))
    return torch.cat(scales, dim=1), torch.cat(zeros, dim=1)


def quantize_rtn(W: Tensor, bits: int, group_size: int = 128, sym: bool = False) -> Tensor:
    """Round-to-nearest INT-``bits`` quantisation with per-(row, group) min-max parameters.

    ``W`` (out, in); groups of ``group_size`` consecutive input columns within each output row (last
    group partial if needed; ``group_size <= 0`` or ``>= in`` -> per-channel). Asymmetric by default,
    ``sym=True`` for the symmetric variant; see the module docstring for the equations
    (GPTQ reference ``quant.py`` conventions). Returns the dequantised matrix ``W_hat`` with ``W``'s
    dtype and device (computed in float32, or float64 for float64 input)."""
    W = _check_matrix(W)
    maxq = _maxq(bits)
    in_f = W.shape[1]
    g = resolve_group_size(group_size, in_f)
    scale, zero = quant_params(W, bits, g, sym)
    gidx = torch.arange(in_f, device=W.device) // g          # group index of every input column
    W_hat = _quantize(W.to(scale.dtype), scale[:, gidx], zero[:, gidx], maxq)
    return W_hat.to(W.dtype)


def storage_bits_per_weight(bits: int, group_size: int, in_features: int, sym: bool = False,
                            scale_bits: int = 16) -> float:
    """Storage cost of the g-grouped INT-b format in bits per weight, metadata included:
    ``b + ceil(in / g) * (scale_bits + (b if asymmetric else 0)) / in`` (fp16 scale and, for the
    asymmetric quantiser, a b-bit integer zero point per (row, group)). The group index of GPTQ act
    order without static groups (one per input column, shared by all rows) is not counted: as int32
    it adds 32 / out bits per weight (0.056 at out = 576)."""
    g = resolve_group_size(group_size, in_features)
    n_groups = math.ceil(in_features / g)
    meta = scale_bits + (0 if sym else int(bits))
    return float(bits + n_groups * meta / in_features)


# --------------------------------------------------------------------------------------------
# GPTQ
# --------------------------------------------------------------------------------------------

def hessian(X: Tensor, chunk_rows: int = 16384) -> Tensor:
    """Layer Hessian proxy ``H = X^T X / n`` in float64 (on ``X``'s device).

    ``X`` is (n, in) or (..., in) (leading dims are flattened into samples). The GPTQ objective
    ``||X W^T - X W_hat^T||_F^2 = n * sum_r (w_r - w_hat_r)^T H (w_r - w_hat_r)`` uses this H; the
    reference accumulates ``2 X^T X / n``, a factor GPTQ is invariant to (it rescales the inverse
    Cholesky factor and the error terms reciprocally, and damping is relative to mean(diag H)).
    Rows are accumulated in float64 chunks of ``chunk_rows`` to bound memory; the result is
    symmetrised exactly."""
    X = torch.as_tensor(X).detach()
    if X.ndim < 1 or X.shape[-1] == 0:
        raise ValueError(f"X must be (..., in) with in > 0, got shape {tuple(X.shape)}")
    X2 = X.reshape(-1, X.shape[-1])
    n, d = X2.shape
    if n == 0:
        raise ValueError("X has no samples")
    H = torch.zeros(d, d, dtype=torch.float64, device=X2.device)
    step = max(1, int(chunk_rows))
    for s in range(0, n, step):                     # chunks of samples (memory bound), not samples
        xb = X2[s: s + step].to(torch.float64)
        H.addmm_(xb.T, xb)
    H /= n
    return 0.5 * (H + H.T)


def _inverse_cholesky_upper(H: Tensor) -> Tensor:
    """Upper Cholesky factor U of ``H^{-1}`` (``H^{-1} = U^T U``), as the reference computes it:
    ``cholesky(cholesky_inverse(cholesky(H)), upper=True)``, in H's dtype (float64 here)."""
    L, info = torch.linalg.cholesky_ex(H)
    if int(info) != 0:
        raise ValueError(f"damped Hessian is not positive definite (leading minor {int(info)} fails); "
                         "increase damp")
    U, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
    if int(info) != 0:
        raise ValueError(f"inverse Hessian is not positive definite (leading minor {int(info)} fails); "
                         "increase damp")
    return U


def quantize_gptq(W: Tensor, H: Tensor, bits: int, group_size: int = 128, damp: float = 0.01,
                  act_order: bool = False, block_size: int = 128, sym: bool = False, *,
                  static_groups: bool = False) -> Tensor:
    r"""GPTQ (Frantar et al. 2022): port of ``GPTQ.fasterquant`` from the reference repository.

    Minimises, row by row with the shared Hessian ``H = X^T X / n`` (see ``hessian``),
    ``||X (W - W_hat)^T||_F^2 = n sum_r (w_r - w_hat_r)^T H (w_r - w_hat_r)`` greedily, one input column
    at a time (Optimal Brain Surgeon / OBQ update with a fixed column order):

    1. Dead inputs: where ``H_jj == 0`` (input j is identically zero on the calibration set) set
       ``H_jj = 1`` and ``W[:, j] = 0``.
    2. ``act_order``: process columns in order of decreasing ``H_jj`` (``perm``); permute ``W``'s
       columns and ``H``'s rows and columns, and undo the permutation on the output.
    3. Damping: ``H <- H + lambda I``, ``lambda = damp * mean(diag H)``.
    4. ``U = chol(H^{-1})`` upper (``H^{-1} = U^T U``), float64. Row j of U is
       ``[H_F^{-1}]_{j, j:} / sqrt([H_F^{-1}]_{jj})``, where ``H_F^{-1}`` is the inverse Hessian of the
       columns not yet quantised, so one Cholesky replaces the OBS sequence of inverse downdates.
    5. For each column j in order: ``q_j = quant(w_j)``, ``e_j = (w_j - q_j) / U_jj`` and
       ``W[:, k] -= e_j U_jk`` for k > j: the OBS-optimal compensation of the remaining columns.
    6. Lazy batch updates: inside a block of ``block_size`` columns the update is applied to the
       block only; the block's errors ``E`` (out x B) reach the trailing columns once per block,
       ``W[:, i2:] -= E U[i1:i2, i2:]``. Mathematically identical to step 5.

    Groups: a group is ``group_size`` consecutive columns in *processing* order. Its scale and zero
    point (module-docstring quantiser) are computed when its first column is reached, from the
    current error-compensated values of all its columns. The reference reads those values from the
    lazily updated ``W``, which misses the current block's pending in-block updates when a group starts
    inside a block. The two agree for the default aligned case (``group_size = block_size = 128``).
    Here the pending updates are applied (``W[:, i2:g_end] - E[:, :i] U[i1:i1+i, i2:g_end]``), so the
    result does not depend on ``block_size`` and equals the plain column-by-column OBS algorithm
    (tested against a naive implementation). Per-channel parameters are therefore taken from ``W``
    after the dead columns are zeroed; the reference takes them before.

    Group handling under ``act_order`` (documented choice, same as the reference default
    ``static_groups=False``, AutoGPTQ ``desc_act=True``): groups are consecutive runs of
    ``group_size`` columns in the permuted order. Each group is the set of ``group_size`` input
    channels with the next-largest ``H_jj``, which in general is not a contiguous range of the
    input dimension. The scale/zero count equals that of contiguous groups, plus one group index per
    input column (``g_idx``). With ``static_groups=True`` (keyword-only extension, reference
    ``static_groups``), groups are the contiguous ranges of the original order. Their parameters are
    computed up front from the dead-zeroed original weights, and columns are still processed in act
    order: the plain contiguous g128 layout.

    Other deviations from the reference: float64 Hessian/Cholesky (reference: float32);
    ``argsort(stable=True)`` so tied ``H_jj`` keep their natural order (determinism; with ``H = I`` and
    act order the output equals RTN); ``H`` is symmetrised; a non-PD damped Hessian raises
    ``ValueError`` instead of crashing. The column loop is inherently sequential (one Python
    iteration per input column, each a vectorised update of all rows). It runs in float32 on ``W``'s
    device (pass a CUDA tensor for the GPU), or float64 for a float64 ``W``.

    Args:
        W: (out, in) weights. H: (in, in) Hessian, e.g. ``hessian(X_calib)``; ``torch.eye`` gives RTN.
        bits: 1..16. group_size: as in ``quantize_rtn``. damp: relative dampening (>= 0).
        act_order: descending-``H_jj`` column order. block_size: lazy-update block (>= 1).
        sym: symmetric quantiser. static_groups: contiguous groups with up-front parameters.
    Returns:
        Dequantised ``W_hat`` (out, in), ``W``'s dtype and device.
    """
    W = _check_matrix(W)
    maxq = _maxq(bits)
    if int(block_size) < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if not damp >= 0:
        raise ValueError(f"damp must be >= 0, got {damp}")
    block_size = int(block_size)
    out_f, in_f = W.shape
    dev = W.device
    cdt = _compute_dtype(W.dtype)
    g = resolve_group_size(group_size, in_f)

    Hd = torch.as_tensor(H).detach().to(device=dev, dtype=torch.float64)
    if tuple(Hd.shape) != (in_f, in_f):
        raise ValueError(f"H must be ({in_f}, {in_f}) for W {tuple(W.shape)}, got {tuple(Hd.shape)}")
    if not bool(torch.isfinite(Hd).all()):
        raise ValueError("H contains non-finite values")
    Hd = 0.5 * (Hd + Hd.T)                                  # fresh copy, exactly symmetric

    # Work on W^T (in, out): row j is input column j, so column slices are contiguous rows. Always a copy.
    Wt = W.T.to(dtype=cdt, copy=True).contiguous()

    dead = torch.nonzero(Hd.diagonal() == 0, as_tuple=True)[0]
    if dead.numel():
        Hd[dead, dead] = 1.0
        Wt[dead] = 0.0

    if static_groups:                                       # contiguous groups, parameters up front
        s, z = quant_params(Wt.T, bits, g, sym)            # (out, n_groups)
        static_scale, static_zero = s.T.contiguous(), z.T.contiguous()

    perm: Optional[Tensor] = None
    if act_order:
        perm = torch.argsort(Hd.diagonal(), descending=True, stable=True)
        Wt = Wt[perm]
        Hd = Hd[perm][:, perm]
    if static_groups:
        orig_cols = perm if perm is not None else torch.arange(in_f, device=dev)
        static_gid: list = (orig_cols // g).tolist()       # group of the column processed at position j

    Hd.diagonal().add_(damp * Hd.diagonal().mean())
    U = _inverse_cholesky_upper(Hd).to(cdt)
    del Hd

    Qt = torch.empty_like(Wt)
    scale: Optional[Tensor] = None
    zero: Optional[Tensor] = None
    cur_gid = -1
    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = Wt[i1:i2].clone()                              # (count, out), receives in-block updates
        Q1 = torch.empty_like(W1)
        E1 = torch.empty_like(W1)                           # scaled errors e_j of this block
        U1 = U[i1:i2, i1:i2]
        for i in range(count):
            col = i1 + i
            if static_groups:
                if static_gid[col] != cur_gid:
                    cur_gid = static_gid[col]
                    scale, zero = static_scale[cur_gid], static_zero[cur_gid]
            elif col % g == 0:                              # a group starts: current compensated values
                g_end = min(col + g, in_f)
                cur = W1[i: min(count, g_end - i1)]
                if g_end > i2:                              # group extends past this block
                    ext = Wt[i2:g_end]
                    if i > 0:                               # apply the block's pending lazy updates
                        ext = ext - U[i1:col, i2:g_end].T @ E1[:i]
                    cur = torch.cat((cur, ext), dim=0)
                scale, zero = _minmax_params(cur, maxq, sym, dim=0)
            w = W1[i]
            q = _quantize(w, scale, zero, maxq)
            Q1[i] = q
            err = (w - q) / U1[i, i]
            E1[i] = err
            if i + 1 < count:
                W1[i + 1:].addr_(U1[i, i + 1:], err, alpha=-1.0)   # W[:, k] -= e_j U_jk, k in block
        Qt[i1:i2] = Q1
        if i2 < in_f:
            Wt[i2:].addmm_(U[i1:i2, i2:].T, E1, alpha=-1.0)       # lazy update of trailing columns

    if perm is not None:
        Qt = Qt[torch.argsort(perm)]
    return Qt.T.contiguous().to(W.dtype)


# --------------------------------------------------------------------------------------------
# baseline table and equivalent bit-width
# --------------------------------------------------------------------------------------------

def _prep_acts(X, in_f: int, device: torch.device) -> Optional[Tensor]:
    if X is None:
        return None
    X = torch.as_tensor(X).detach()
    if X.shape[-1] != in_f:
        raise ValueError(f"activations must have last dim {in_f}, got shape {tuple(X.shape)}")
    return X.reshape(-1, in_f).to(device)


def baseline_table(W: Tensor, X_eval: Optional[Tensor] = None, X_calib: Optional[Tensor] = None,
                   rtn_bits: Sequence[int] = (2, 3, 4, 5, 6, 8), group_size: int = 128, *,
                   gptq_kwargs: Optional[dict] = None) -> dict:
    """Baselines every optical result is reported against (plan section 6).

    Returns a JSON-serialisable dict::

        {"rtn": {bits: entry for bits in rtn_bits},     # asymmetric RTN curve (equivalent_bits)
         "int4_rtn": entry, "int3_rtn": entry,          # asymmetric RTN, group_size
         "int4_rtn_sym": entry,                         # symmetric RTN, group_size
         "gptq4": entry, "gptq3": entry,                # GPTQ, asymmetric, group_size
         "meta": {...}}
        entry = {"fro": float, "act": float | None, "bits": int, "bpw": float}   (+ "hessian" for GPTQ)

    ``"fro"`` / ``"act"`` are ``owc.metrics.matrix_rel_error`` / ``act_rel_error`` with
    ``fit_scale=False``; ``"act"`` is evaluated on ``X_eval`` and is None without it. GPTQ's Hessian
    comes from ``X_calib``, else from ``X_eval`` (then the act error is in-sample), else
    ``H = I``, which makes GPTQ equal to RTN. The source is flagged as ``entry["hessian"]`` and
    ``meta["gptq_hessian"]`` in {"X_calib", "X_eval", "identity"}, with ``meta["gptq_identity_hessian"]``
    True in the last case. GPTQ uses ``GPTQ_DEFAULTS`` (damp 0.01, no act order, block 128, asymmetric)
    updated by ``gptq_kwargs`` (keyword-only extension, e.g. ``{"act_order": True}``). Everything runs
    on ``W``'s device; activations are moved there.
    """
    W = _check_matrix(W)
    out_f, in_f = W.shape
    dev = W.device
    Xe = _prep_acts(X_eval, in_f, dev)
    Xc = _prep_acts(X_calib, in_f, dev)
    g = resolve_group_size(group_size, in_f)

    def errors(W_hat: Tensor) -> dict:
        fro = metrics.matrix_rel_error(W_hat, W, fit_scale=False)[0]
        act = None if Xe is None else metrics.act_rel_error(W_hat, W, Xe, fit_scale=False)[0]
        return {"fro": float(fro), "act": None if act is None else float(act)}

    cache: dict = {}

    def rtn_entry(bits: int, sym: bool = False) -> dict:
        if (bits, sym) not in cache:
            e = errors(quantize_rtn(W, bits, group_size, sym))
            e.update(bits=int(bits), bpw=storage_bits_per_weight(bits, group_size, in_f, sym))
            cache[(bits, sym)] = e
        return dict(cache[(bits, sym)])

    t_start = time.perf_counter()
    table: dict = {"rtn": {int(b): rtn_entry(int(b)) for b in sorted(set(int(b) for b in rtn_bits))}}
    table["int4_rtn"] = rtn_entry(4)
    table["int3_rtn"] = rtn_entry(3)
    table["int4_rtn_sym"] = rtn_entry(4, sym=True)

    if Xc is not None:
        H, src = hessian(Xc), "X_calib"
    elif Xe is not None:
        H, src = hessian(Xe), "X_eval"
    else:
        H, src = torch.eye(in_f, dtype=torch.float64, device=dev), "identity"
    kw = dict(GPTQ_DEFAULTS)
    kw.update(gptq_kwargs or {})
    gptq_time = {}
    for bits in (4, 3):
        t0 = time.perf_counter()
        W_hat = quantize_gptq(W, H, bits, group_size=group_size, **kw)
        if W_hat.is_cuda:
            torch.cuda.synchronize(W_hat.device)
        gptq_time[f"gptq{bits}"] = time.perf_counter() - t0
        e = errors(W_hat)
        e.update(bits=bits, bpw=storage_bits_per_weight(bits, group_size, in_f, bool(kw["sym"])),
                 hessian=src)
        table[f"gptq{bits}"] = e

    table["meta"] = {
        "shape": [int(out_f), int(in_f)],
        "group_size": int(g),
        "group_size_requested": int(group_size),
        "n_eval": None if Xe is None else int(Xe.shape[0]),
        "n_calib": None if Xc is None else int(Xc.shape[0]),
        "gptq_hessian": src,
        "gptq_identity_hessian": src == "identity",
        "gptq": dict(kw),
        "gptq_time_s": gptq_time,
        "time_s": time.perf_counter() - t_start,
        "bpw_convention": "bits + ceil(in/g)*(16 [fp16 scale] + bits [asym int zero]) / in",
    }
    return table


def equivalent_bits(err: float, table: dict, metric: str = "fro") -> float:
    """Equivalent bit-width of an error: the INT-k of the asymmetric RTN g-grouped curve
    ``table["rtn"]`` whose ``metric`` error equals ``err``, by ``owc.metrics.equivalent_bits``
    (piecewise-linear in log2(err) vs bits, linear extrapolation outside the curve). Larger is better.
    ``table`` may come from ``baseline_table`` or its JSON round trip (string bit keys)."""
    if err is None:
        raise ValueError("err is None (no activation set for this metric?)")
    curve = table["rtn"]
    pts = sorted((float(b), v.get(metric) if isinstance(v, dict) else None) for b, v in curve.items())
    if len(pts) < 2:
        raise ValueError("the RTN curve needs at least two bit-widths")
    if any(e is None for _, e in pts):
        raise ValueError(f"the RTN curve has no '{metric}' errors (act needs X_eval)")
    return metrics.equivalent_bits(float(err), [b for b, _ in pts], [e for _, e in pts])


# --------------------------------------------------------------------------------------------
# demo: python -m owc.baselines
# --------------------------------------------------------------------------------------------

def correlated_activations(n: int, A: Tensor, generator: torch.Generator) -> Tensor:
    """``X = G A`` with ``G`` (n, d) i.i.d. N(0, 1): rows ~ N(0, A^T A)."""
    G = torch.randn(n, A.shape[0], generator=generator, dtype=A.dtype)
    return G @ A


def synthetic_mixing(d: int, generator: torch.Generator, decades: float = 2.0,
                     channel_sigma: float = 0.5) -> Tensor:
    """Ill-conditioned mixing matrix ``A = U diag(s) V^T diag(c)`` (d x d, float32): U, V Haar
    orthogonal, singular values s log-spaced over ``decades`` decades, per-channel gains
    ``c = exp(channel_sigma * N(0, 1))`` (heterogeneous ``diag(H)``, a mild stand-in for LLM outlier
    channels)."""
    def haar(k: int) -> Tensor:
        Q, R = torch.linalg.qr(torch.randn(k, k, generator=generator, dtype=torch.float64))
        return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)

    s = torch.logspace(0.0, -decades, d, dtype=torch.float64)
    c = torch.exp(channel_sigma * torch.randn(d, generator=generator, dtype=torch.float64))
    A = haar(d) @ torch.diag(s) @ haar(d).T * c.unsqueeze(0)
    return A.to(torch.float32)


def _format_table(table: dict, extra: Optional[dict] = None) -> str:
    has_act = table["int4_rtn"]["act"] is not None
    rows = [(f"rtn{b}", e) for b, e in table["rtn"].items()]
    rows += [(k, table[k]) for k in ("int4_rtn", "int4_rtn_sym", "int3_rtn", "gptq4", "gptq3")]
    rows += list((extra or {}).items())
    head = f"{'baseline':<20}{'bits':>5}{'bpw':>8}{'fro err':>11}{'eq.bits':>9}"
    if has_act:
        head += f"{'act err':>11}{'eq.bits':>9}"
    lines = [head, "-" * len(head)]
    for name, e in rows:
        line = (f"{name:<20}{e['bits']:>5d}{e['bpw']:>8.3f}{e['fro']:>11.5f}"
                f"{equivalent_bits(e['fro'], table, 'fro'):>9.3f}")
        if has_act:
            line += f"{e['act']:>11.5f}{equivalent_bits(e['act'], table, 'act'):>9.3f}"
        lines.append(line)
    return "\n".join(lines)


def _main(argv: Optional[Iterable[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Print the quantisation baseline table for a synthetic "
                                            "Gaussian matrix with correlated activations.")
    p.add_argument("--out", type=int, default=576)
    p.add_argument("--inp", type=int, default=576)
    p.add_argument("--n-calib", type=int, default=4096)
    p.add_argument("--n-eval", type=int, default=2048)
    p.add_argument("--decades", type=float, default=2.0, help="log10 condition number of the mixing")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    a = p.parse_args(list(argv) if argv is not None else None)

    from owc.utils import get_device
    dev = get_device(a.device)
    gen = torch.Generator().manual_seed(a.seed)
    W = (torch.randn(a.out, a.inp, generator=gen) / math.sqrt(a.inp)).to(dev)
    A = synthetic_mixing(a.inp, gen, decades=a.decades)
    X_calib = correlated_activations(a.n_calib, A, gen).to(dev)
    X_eval = correlated_activations(a.n_eval, A, gen).to(dev)

    table = baseline_table(W, X_eval=X_eval, X_calib=X_calib, group_size=a.group_size)
    H = hessian(X_calib)
    extra = {}
    for bits in (4, 3):
        Wq = quantize_gptq(W, H, bits, group_size=a.group_size, act_order=True)
        extra[f"gptq{bits}_actorder"] = {
            "bits": bits, "bpw": storage_bits_per_weight(bits, a.group_size, a.inp),
            "fro": metrics.matrix_rel_error(Wq, W, fit_scale=False)[0],
            "act": metrics.act_rel_error(Wq, W, X_eval, fit_scale=False)[0]}
    m = table["meta"]
    print(f"W {a.out}x{a.inp} ~ N(0, 1/{a.inp}); X = G A, A = U diag(s) V^T diag(c), s over "
          f"{a.decades:g} decades, log c ~ N(0, 0.5^2); n_calib={a.n_calib}, n_eval={a.n_eval}; "
          f"group {m['group_size']}; GPTQ H from {m['gptq_hessian']}; device {dev}; seed {a.seed}")
    print(_format_table(table, extra))
    print("GPTQ time: " + ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in m["gptq_time_s"].items())
          + f"; table total {m['time_s']:.2f} s")


if __name__ == "__main__":
    _main()
