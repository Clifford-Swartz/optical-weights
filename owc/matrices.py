"""Test matrices (plan §6): synthetic families and real pretrained projection matrices.

``load_matrix(spec, device) -> MatrixBundle(W, X_train, X_eval, meta)``

Conventions
-----------
* ``W`` is float32 (M, N) = (out, in), like ``nn.Linear.weight``: ``y = W x``, batched ``Y = X W^T``.
* ``X_train`` / ``X_eval`` are float32 (n, N): layer inputs at sampled token positions (real models), or
  ``None`` (synthetic and MiMo matrices; the compiler then uses Gaussian probes ``x ~ N(0, I)``).
* ``spec.block = [r0, c0, m, n]`` selects the tile ``W[r0:r0+m, c0:c0+n]`` and the matching input slice
  ``X[:, c0:c0+n]`` (a tile only sees its slice of the input vector).
* ``device=None`` keeps everything on the CPU.

Synthetic families (``source="synthetic"``)
-------------------------------------------
Drawn in float64 on the CPU from ``torch.Generator().manual_seed(spec.seed)`` and cast to float32, so a
(kind, m, n, rank, alpha, seed) tuple gives the same matrix on every device. Scale convention: the Gaussian
family has i.i.d. entries ``N(0, 1/n)`` (``E||W x||^2 = (m/n) E||x||^2``, ``||W||_2 ~ 1 + sqrt(m/n)``); the
spectral families are normalised to largest singular value 1 (square orthogonal and Gaussian matrices then
share the entry RMS ``1/sqrt(n)``). Errors are relative and the optical scale is fitted, so only the shape
of the spectrum matters.

* ``gaussian``:   ``W_ij ~ N(0, 1/n)``.
* ``orthogonal``: ``Q`` Haar on O(k), k = max(m, n), ``W = Q[:m, :n]``; all min(m, n) singular values are 1
  (``W W^T = I_m`` if m <= n, ``W^T W = I_n`` if m >= n).
* ``lowrank``:    ``W = U V^T``, U (m x r), V (n x r) independent Haar-Stiefel, r = spec.rank singular values 1.
* ``heavytail``:  ``W = U diag(sigma) V^T``, ``sigma_i = (i+1)^-alpha`` (i = 0..k-1, k = min(m, n)), U, V Haar.

Haar sampling: QR of a standard Gaussian matrix with the sign fix ``Q <- Q diag(sign(diag R))`` (Mezzadri
2007, "How to generate random matrices from the classical compact groups"); without the fix the LAPACK
Householder QR returns a biased Q.

Real matrices
-------------
* ``"smollm2"`` (SmolLM2-135M) and ``"llama32_1b"`` (Llama-3.2-1B, ungated mirror when meta-llama is
  gated): ``spec.layer``, ``spec.name`` in q/k/v/o/gate/up/down_proj. W is range-read from the bf16
  checkpoint (exact in float32, cached in data/matrices/). Activations: the layer's input captured on
  WikiText-2 (train split -> X_train, validation split -> X_eval; see models/extract.py), first
  ``spec.n_act_train`` / ``spec.n_act_eval`` rows of the canonical cache (seq_len 512, sampling seed 0;
  ``spec.seed`` does not change the activation sample, so every run on a real matrix sees the same vectors).
  The cache is filled on first use (loads the model on the GPU for about a minute).
* ``"mimo"`` (XiaomiMiMo/MiMo-V2.6-Pro-RL, the flagship V2.6-Pro checkpoint): one matrix read with range
  reads from the 573 GB sharded checkpoint and dequantised (routed experts are MXFP4, the dense layer-0 MLP
  FP8 with 128x128 block scales, o_proj bf16). ``spec.name``: ``gate_proj|up_proj|down_proj`` (expert 0 of a
  MoE layer, dense MLP for layer 0), ``experts.<e>.<proj>``, ``o_proj``, or a full tensor name. Expert
  shapes: gate/up 2048 x 6144, down 6144 x 2048. No activations. Note the expert weights are *stored* in
  4 bits, so INT-k baselines on them measure re-quantisation of an already 4-bit grid.
* ``"file"``: ``spec.path`` to ``.pt`` / ``.safetensors`` (a tensor, or a dict with ``W`` [or ``weight``] and
  optional ``X_train``, ``X_eval``, or ``X`` which is split into ``X[:n_act_train]`` and the next
  ``n_act_eval`` rows), ``.npy`` (W only) or ``.npz`` (same keys as the dict). Relative paths are tried
  against the working directory, then the repo root.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
from torch import Tensor

from owc.config import MatrixSpec
from owc.utils import REPO_ROOT

SYNTHETIC_KINDS = ("gaussian", "orthogonal", "lowrank", "heavytail")
HF_SOURCES = ("smollm2", "llama32_1b")
SOURCES = ("synthetic",) + HF_SOURCES + ("mimo", "file")


@dataclass
class MatrixBundle:
    W: Tensor                       # (M, N) float32
    X_train: Optional[Tensor]       # (n_train, N) float32 or None
    X_eval: Optional[Tensor]        # (n_eval, N) float32 or None
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------
# synthetic
# ----------------------------------------------------------------------------------------------------------

def haar_stiefel(p: int, q: int, generator: torch.Generator) -> Tensor:
    """(p, q) float64 matrix with orthonormal columns, Haar-distributed on the Stiefel manifold (p >= q).

    QR of a p x q standard Gaussian, then ``Q <- Q diag(sign(diag(R)))`` so that R has a positive diagonal;
    the factorisation with positive diag(R) is unique, which makes Q Haar (Mezzadri 2007).
    """
    if q > p:
        raise ValueError(f"haar_stiefel needs p >= q, got {p} x {q}")
    A = torch.randn(p, q, dtype=torch.float64, generator=generator)
    Q, R = torch.linalg.qr(A, mode="reduced")
    d = torch.diagonal(R)
    sign = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
    return Q * sign.unsqueeze(0)


def haar_orthogonal(k: int, generator: torch.Generator) -> Tensor:
    """(k, k) float64 Haar-distributed orthogonal matrix."""
    return haar_stiefel(k, k, generator)


def synthetic_matrix(kind: str, m: int, n: int, rank: int = 32, alpha: float = 1.0,
                     seed: int = 0) -> tuple[Tensor, dict]:
    """(W float32 (m, n) CPU, meta) for one of SYNTHETIC_KINDS (conventions in the module docstring)."""
    if m < 1 or n < 1:
        raise ValueError(f"matrix shape must be positive, got {m} x {n}")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    meta: dict[str, Any] = {"source": "synthetic", "kind": kind, "seed": int(seed)}
    if kind == "gaussian":
        W = torch.randn(m, n, dtype=torch.float64, generator=g) / math.sqrt(n)
        meta["scale"] = "W_ij ~ N(0, 1/n)"
    elif kind == "orthogonal":
        W = haar_orthogonal(max(m, n), g)[:m, :n]
        meta["scale"] = "Haar O(max(m,n)) sliced; singular values 1"
    elif kind == "lowrank":
        r = int(rank)
        if not 1 <= r <= min(m, n):
            raise ValueError(f"rank must be in [1, {min(m, n)}], got {r}")
        U = haar_stiefel(m, r, g)
        V = haar_stiefel(n, r, g)
        W = U @ V.T
        meta.update(rank=r, scale="U V^T, r singular values 1")
    elif kind == "heavytail":
        k = min(m, n)
        sig = torch.arange(1, k + 1, dtype=torch.float64).pow(-float(alpha))
        U = haar_stiefel(m, k, g)
        V = haar_stiefel(n, k, g)
        W = (U * sig.unsqueeze(0)) @ V.T
        meta.update(alpha=float(alpha), scale="sigma_i = (i+1)^-alpha, sigma_max = 1")
    else:
        raise ValueError(f"unknown synthetic kind {kind!r}; expected one of {SYNTHETIC_KINDS}")
    return W.to(torch.float32).contiguous(), meta


# ----------------------------------------------------------------------------------------------------------
# real sources
# ----------------------------------------------------------------------------------------------------------

def _load_hf_linear(spec: MatrixSpec) -> tuple[Tensor, Optional[Tensor], Optional[Tensor], dict]:
    from models import extract as ex

    if spec.name not in ex.LINEAR_NAMES:
        raise ValueError(f"{spec.source}: name must be one of {ex.LINEAR_NAMES}, got {spec.name!r}")
    info = ex.MODEL_REGISTRY[spec.source]
    if not 0 <= spec.layer < info.layers:
        raise IndexError(f"{spec.source} layer {spec.layer} out of range [0, {info.layers})")
    W, wmeta = ex.read_weight(spec.source, spec.layer, spec.name, return_meta=True)
    key = ex.INPUT_KEY[spec.name]
    n_tr, n_ev = int(spec.n_act_train), int(spec.n_act_eval)
    X_train = X_eval = None
    if n_tr > 0 or n_ev > 0:
        ex.ensure_activations(spec.source, [spec.layer], n_train=max(n_tr, 8192), n_eval=max(n_ev, 2048))
        if n_tr > 0:
            X_train = ex.load_activations(spec.source, spec.layer, key, "train", n=n_tr, compute=False)
        if n_ev > 0:
            X_eval = ex.load_activations(spec.source, spec.layer, key, "eval", n=n_ev, compute=False)
    meta = {
        "source": spec.source, "repo": wmeta.get("repo"), "layer": spec.layer, "name": spec.name,
        "tensor": wmeta.get("tensor"), "stored_dtype": wmeta.get("stored_dtype"), "act_key": key,
        "act": {"dataset": ex.WIKITEXT_CONFIG, "train_split": "train", "eval_split": "validation",
                "seq_len": 512, "sample_seed": 0, "n_train": n_tr, "n_eval": n_ev,
                "train_cache": str(ex.act_path(spec.source, spec.layer, key, "train").relative_to(REPO_ROOT)),
                "eval_cache": str(ex.act_path(spec.source, spec.layer, key, "eval").relative_to(REPO_ROOT))},
    }
    return W, X_train, X_eval, meta


def _load_mimo(spec: MatrixSpec) -> tuple[Tensor, dict]:
    from models import extract as ex

    W, wmeta = ex.read_mimo_weight(spec.layer, spec.name)
    meta = {"source": "mimo", "repo": wmeta.get("repo"), "layer": spec.layer, "name": spec.name,
            "tensor": wmeta.get("tensor"), "stored_dtype": wmeta.get("stored_dtype"),
            "stored_format": wmeta.get("format"),
            "activations": "none (573 GB MoE checkpoint cannot be run locally); use Gaussian probes"}
    return W, meta


def _resolve_path(p: str) -> Path:
    path = Path(p)
    if path.exists():
        return path
    alt = REPO_ROOT / p
    if alt.exists():
        return alt
    raise FileNotFoundError(f"matrix file {p!r} not found (also tried {alt})")


def _as_tensor(x: Any) -> Optional[Tensor]:
    if x is None:
        return None
    if isinstance(x, Tensor):
        return x.detach().to(torch.float32)
    import numpy as np

    return torch.from_numpy(np.asarray(x, dtype=np.float32))


def _load_file(spec: MatrixSpec) -> tuple[Tensor, Optional[Tensor], Optional[Tensor], dict]:
    if not spec.path:
        raise ValueError("source='file' needs spec.path")
    path = _resolve_path(spec.path)
    suf = path.suffix.lower()
    if suf in (".pt", ".pth"):
        obj = torch.load(path, weights_only=True, map_location="cpu")
    elif suf == ".safetensors":
        from safetensors.torch import load_file

        obj = load_file(str(path))
    elif suf == ".npy":
        import numpy as np

        obj = np.load(path)
    elif suf == ".npz":
        import numpy as np

        with np.load(path) as z:
            obj = {k: z[k] for k in z.files}
    else:
        raise ValueError(f"unsupported matrix file type {suf!r}")
    if isinstance(obj, dict):
        W = obj.get("W", obj.get("weight"))
        if W is None:
            raise KeyError(f"{path} has no 'W' or 'weight' entry (keys: {sorted(obj)})")
        X_train, X_eval = obj.get("X_train"), obj.get("X_eval")
        if X_train is None and X_eval is None and obj.get("X") is not None:
            X = _as_tensor(obj["X"])
            n_tr, n_ev = int(spec.n_act_train), int(spec.n_act_eval)
            X_train, X_eval = X[:n_tr], X[n_tr:n_tr + n_ev]
            if X_eval.shape[0] == 0:
                raise ValueError(f"{path}: X has {X.shape[0]} rows, none left for X_eval after {n_tr} train rows")
        else:
            X_train = _as_tensor(X_train)
            X_eval = _as_tensor(X_eval)
            if X_train is not None and spec.n_act_train > 0:
                X_train = X_train[: spec.n_act_train]
            if X_eval is not None and spec.n_act_eval > 0:
                X_eval = X_eval[: spec.n_act_eval]
    else:
        W, X_train, X_eval = obj, None, None
    W = _as_tensor(W)
    if W.ndim != 2:
        raise ValueError(f"{path}: W must be 2-D, got shape {tuple(W.shape)}")
    for nm, X in (("X_train", X_train), ("X_eval", X_eval)):
        if X is not None and (X.ndim != 2 or X.shape[1] != W.shape[1]):
            raise ValueError(f"{path}: {nm} shape {tuple(X.shape)} incompatible with W {tuple(W.shape)}")
    return W, _as_tensor(X_train), _as_tensor(X_eval), {"source": "file", "path": str(path)}


# ----------------------------------------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------------------------------------

def _apply_block(block: Optional[list], W: Tensor, X_train: Optional[Tensor], X_eval: Optional[Tensor],
                 meta: dict) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    if block is None:
        return W, X_train, X_eval
    if len(block) != 4:
        raise ValueError(f"block must be [row0, col0, m, n], got {block}")
    r0, c0, m, n = (int(v) for v in block)
    M, N = W.shape
    if r0 < 0 or c0 < 0 or m < 1 or n < 1 or r0 + m > M or c0 + n > N:
        raise ValueError(f"block {block} out of range for a {M} x {N} matrix")
    meta["full_shape"] = [M, N]
    meta["block"] = [r0, c0, m, n]
    W = W[r0:r0 + m, c0:c0 + n]
    X_train = None if X_train is None else X_train[:, c0:c0 + n]
    X_eval = None if X_eval is None else X_eval[:, c0:c0 + n]
    return W, X_train, X_eval


def load_matrix(spec: MatrixSpec, device=None) -> MatrixBundle:
    """Load / generate the matrix described by ``spec`` (see the module docstring for every source)."""
    src = spec.source.lower()
    if src == "synthetic":
        W, meta = synthetic_matrix(spec.kind, spec.m, spec.n, rank=spec.rank, alpha=spec.alpha, seed=spec.seed)
        X_train = X_eval = None
    elif src in HF_SOURCES:
        W, X_train, X_eval, meta = _load_hf_linear(spec)
    elif src == "mimo":
        W, meta = _load_mimo(spec)
        X_train = X_eval = None
    elif src == "file":
        W, X_train, X_eval, meta = _load_file(spec)
    else:
        raise ValueError(f"unknown matrix source {spec.source!r}; expected one of {SOURCES}")
    W, X_train, X_eval = _apply_block(spec.block, W, X_train, X_eval, meta)

    dev = torch.device("cpu") if device is None else torch.device(device)

    def fin(t: Optional[Tensor]) -> Optional[Tensor]:
        return None if t is None else t.to(device=dev, dtype=torch.float32).contiguous()

    W, X_train, X_eval = fin(W), fin(X_train), fin(X_eval)
    meta["shape"] = list(W.shape)
    meta["fro_norm"] = float(torch.linalg.norm(W.double()))
    meta["n_train"] = 0 if X_train is None else int(X_train.shape[0])
    meta["n_eval"] = 0 if X_eval is None else int(X_eval.shape[0])
    meta["label"] = matrix_label(spec)
    return MatrixBundle(W=W, X_train=X_train, X_eval=X_eval, meta=meta)


def matrix_label(spec: MatrixSpec) -> str:
    """Short human-readable identifier, e.g. ``smollm2.L15.q_proj`` or ``synthetic.gaussian.256x256.s0``."""
    src = spec.source.lower()
    if src == "synthetic":
        extra = {"lowrank": f".r{spec.rank}", "heavytail": f".a{spec.alpha:g}"}.get(spec.kind, "")
        lab = f"synthetic.{spec.kind}.{spec.m}x{spec.n}{extra}.s{spec.seed}"
    elif src == "file":
        lab = f"file.{Path(spec.path or '').stem}"
    else:
        lab = f"{src}.L{spec.layer}.{spec.name}"
    if spec.block is not None:
        lab += ".blk" + "_".join(str(int(v)) for v in spec.block)
    return lab
