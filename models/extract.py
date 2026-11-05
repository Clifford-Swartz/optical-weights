"""Pull weight matrices and capture layer-input activations from Hugging Face models (plan §6, §5.1).

Models
------
``MODEL_REGISTRY`` maps short names to Hugging Face repos (first accessible repo wins):

* ``"smollm2"``    HuggingFaceTB/SmolLM2-135M: Llama architecture, hidden 576, intermediate 1536, 30 layers,
  9 query heads / 3 KV heads of dim 64, so q/o_proj 576x576, k/v_proj 192x576, gate/up_proj 1536x576,
  down_proj 576x1536. Checkpoint dtype bfloat16 (upcast to float32 exactly).
* ``"llama32_1b"`` meta-llama/Llama-3.2-1B (gated; no HF token is configured on this machine, so the
  byte-identical ungated mirror unsloth/Llama-3.2-1B is used): hidden 2048, intermediate 8192, 16 layers,
  32 / 8 heads of dim 64 -> q/o 2048x2048, k/v 512x2048, gate/up 8192x2048, down 2048x8192.
  Activation capture loads the whole model (a ~2.5 GB bf16 download on first use, 5 GB as float32 on the GPU).
* MiMo-V2.6-Pro (``MIMO_REPO`` = XiaomiMiMo/MiMo-V2.6-Pro-RL, the flagship V2.6 checkpoint): 70 layers,
  hidden 6144, 384 routed experts of width 2048 per MoE layer. 573 GB on the Hub, so only single tensors are
  read (``read_mimo_weight``); no activations (the model cannot be run here).

Weights are read with safetensors *range reads*: the 8-byte header length and the JSON header of the shard
that holds the tensor (found through ``model.safetensors.index.json`` when the checkpoint is sharded), then
exactly the tensor's byte range (``HfFileSystem.cat_file``). A file already in the local HF cache is read
from disk instead. Results are cached as float32 under ``data/matrices/<model>/``.

Quantised checkpoints are dequantised to float32:

* FP8 E4M3 with block scales (DeepSeek-V3 style ``<w>.weight_scale_inv``, block 128x128):
  ``W[i, j] = fp8(w[i, j]) * s[i // 128, j // 128]``.
* MXFP4 (OCP Microscaling, MiMo's ``store_dtype: mxfp4`` routed experts): ``<w>.weight`` is uint8 with two
  FP4 E2M1 codes per byte along the input axis, ``<w>.weight_scale`` is uint8 E8M0 per 32-element block:
  ``W[i, 32 b + t] = e2m1(code[i, 32 b + t]) * 2**(scale[i, b] - 127)``, E2M1 values
  {0, .5, 1, 1.5, 2, 3, 4, 6} with bit 3 the sign, code of element 2k in the low nibble of byte k and element
  2k+1 in the high nibble (the convention of the OCP-MX / gpt-oss loaders; checked on this checkpoint, see
  ``mxfp4_pairing_check``).

Activations (plan §5.1, "activation fit")
-----------------------------------------
``capture_activations`` records the *input* of nn.Linear modules with forward pre-hooks while the model
(float32 by default, eval mode, no KV cache) runs over WikiText-2 raw:

* text = ``"\\n\\n".join(rows)`` of a split, tokenised once with the model's tokenizer (cached in
  ``data/tokens/``), cut into non-overlapping windows of ``seq_len`` tokens (the remainder is dropped);
* token positions are sampled uniformly at random without replacement from all window positions,
  ``positions = randperm(n_windows * seq_len)[:n]`` with ``torch.Generator().manual_seed(2*seed)`` for the
  train split and ``2*seed + 1`` for the validation split, and stored in that (random) order. Hence the first
  k rows of a capture are themselves a uniform sample and equal the capture made with ``n = k``;
* WikiText-2 *train* -> ``X_train``, *validation* -> ``X_eval``; the *test* split is reserved for perplexity
  (models/swap.py), so calibration, evaluation and perplexity text are disjoint.

q/k/v_proj share one input tensor (the input-RMSNorm output) and gate/up_proj share one (the
post-attention-RMSNorm output) in the Llama code, so inputs are cached once per unique input key:
``attn_in`` (q/k/v_proj), ``o_in`` (o_proj, attention output before projection), ``mlp_in`` (gate/up_proj),
``down_in`` (down_proj, silu(gate) * up), as ``data/acts/<model>/L{layer}_{key}_{split}.pt`` with split in
{"train", "eval"} (dict: ``X`` float32 (n, d) and ``meta``).

CLI (prefetch matrices, tokens and activations, print activation statistics)::

    python -m models.extract --model smollm2 --layers 0 15 29
    python -m models.extract --model mimo --layers 5 --experts 0
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from owc.utils import REPO_ROOT, get_device

# ----------------------------------------------------------------------------------------------------------
# registry and naming
# ----------------------------------------------------------------------------------------------------------

DATA_DIR = REPO_ROOT / "data"
ACTS_DIR = DATA_DIR / "acts"
MATRICES_DIR = DATA_DIR / "matrices"
TOKENS_DIR = DATA_DIR / "tokens"

ACT_CACHE_VERSION = 1
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_JOIN = "\n\n"

LINEAR_NAMES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_NAMES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_NAMES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
INPUT_KEY: dict[str, str] = {
    "q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in", "up_proj": "mlp_in",
    "down_proj": "down_in",
}
ACT_KEYS: tuple[str, ...] = ("attn_in", "o_in", "mlp_in", "down_in")
# module whose forward-pre-hook input defines each key
KEY_MODULE: dict[str, str] = {"attn_in": "q_proj", "o_in": "o_proj", "mlp_in": "gate_proj", "down_in": "down_proj"}
SPLIT_SOURCE: dict[str, str] = {"train": "train", "eval": "validation"}


@dataclass(frozen=True)
class ModelInfo:
    key: str
    repos: tuple[str, ...]          # candidates in order of preference (first accessible wins)
    hidden: int
    intermediate: int
    layers: int


MODEL_REGISTRY: dict[str, ModelInfo] = {
    "smollm2": ModelInfo("smollm2", ("HuggingFaceTB/SmolLM2-135M",), 576, 1536, 30),
    "llama32_1b": ModelInfo("llama32_1b", ("meta-llama/Llama-3.2-1B", "unsloth/Llama-3.2-1B"), 2048, 8192, 16),
}
MIMO_REPO = "XiaomiMiMo/MiMo-V2.6-Pro-RL"


def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", s)


def model_slug(name_or_repo: str) -> str:
    """Cache directory name: the registry key when the name or repo is registered, else the sanitised id."""
    if name_or_repo in MODEL_REGISTRY:
        return name_or_repo
    for info in MODEL_REGISTRY.values():
        if name_or_repo in info.repos:
            return info.key
    return _sanitize(name_or_repo)


@functools.lru_cache(maxsize=None)
def resolve_repo(name: str) -> str:
    """Registry key or repo id -> the first accessible repo id.

    Accessibility is probed by fetching ``config.json`` (served from the local HF cache when present).
    Gated or missing repos (``GatedRepoError`` / ``RepositoryNotFoundError``, e.g. meta-llama without a
    token) fall through to the next candidate.
    """
    if name not in MODEL_REGISTRY:
        return name
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError  # GatedRepoError is a subclass

    errors = []
    for repo in MODEL_REGISTRY[name].repos:
        try:
            hf_hub_download(repo, "config.json")
            return repo
        except RepositoryNotFoundError as e:   # includes GatedRepoError
            errors.append(f"{repo}: {type(e).__name__}")
        except Exception as e:  # offline without cache, HTTP 401/403, ...
            errors.append(f"{repo}: {type(e).__name__}: {str(e)[:120]}")
    raise RuntimeError(f"no accessible repo for {name!r}: " + "; ".join(errors))


def _model_key_from_model(model: nn.Module) -> str:
    path = getattr(model, "name_or_path", None) or getattr(model.config, "_name_or_path", "") or "model"
    return model_slug(str(path))


# ----------------------------------------------------------------------------------------------------------
# model loading and module access
# ----------------------------------------------------------------------------------------------------------

def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(resolve_repo(name))


def load_model(name: str, dtype: torch.dtype = torch.float32, device=None, attn_implementation: str = "sdpa"):
    """Load a causal LM and its tokenizer (transformers 5.x API: ``dtype=``).

    Returns ``(model, tokenizer)``; the model is in eval mode, gradients off, on ``device``
    (default: ``owc.utils.get_device()``).
    """
    from transformers import AutoModelForCausalLM

    repo = resolve_repo(name)
    tok = load_tokenizer(name)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, attn_implementation=attn_implementation)
    model.to(get_device() if device is None else torch.device(device))
    model.eval()
    model.requires_grad_(False)
    return model, tok


def decoder(model: nn.Module) -> nn.Module:
    """The base transformer (embeddings + decoder layers + final norm) of a *ForCausalLM."""
    prefix = getattr(model, "base_model_prefix", "model")
    base = getattr(model, prefix, None)
    if base is None or not hasattr(base, "layers"):
        raise TypeError(f"cannot find the decoder of {type(model).__name__}")
    return base


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    return decoder(model).layers


def linear_parent(model: nn.Module, layer: int, name: str) -> nn.Module:
    """Module that owns the projection ``name`` (``self_attn`` for q/k/v/o, ``mlp`` for gate/up/down)."""
    if name not in LINEAR_NAMES:
        raise ValueError(f"unknown projection {name!r}; expected one of {LINEAR_NAMES}")
    layers = decoder_layers(model)
    if not 0 <= layer < len(layers):
        raise IndexError(f"layer {layer} out of range [0, {len(layers)})")
    blk = layers[layer]
    return blk.self_attn if name in ATTN_NAMES else blk.mlp


def get_linear(model: nn.Module, layer: int, name: str) -> nn.Module:
    return getattr(linear_parent(model, layer, name), name)


def get_linear_weight(model: nn.Module, layer: int, name: str) -> Tensor:
    """float32 copy (detached, same device) of the (out, in) weight of projection ``name`` in ``layer``."""
    mod = get_linear(model, layer, name)
    if not hasattr(mod, "weight"):
        raise TypeError(f"layer {layer} {name} is a {type(mod).__name__} without a dense weight (swapped?)")
    return mod.weight.detach().to(torch.float32).clone()


def hf_tensor_name(layer: int, name: str) -> str:
    sub = "self_attn" if name in ATTN_NAMES else "mlp"
    return f"model.layers.{layer}.{sub}.{name}.weight"


# ----------------------------------------------------------------------------------------------------------
# safetensors range reads
# ----------------------------------------------------------------------------------------------------------

_ST_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}
_HEADER_PREFETCH = 1 << 20


def _local_file(repo: str, filename: str) -> Optional[str]:
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(repo, filename)
    return p if isinstance(p, str) and os.path.exists(p) else None


def _read_range(repo: str, filename: str, start: int, end: int) -> bytes:
    """Bytes [start, end) of a repo file: from the local HF cache if present, else one HTTP range request."""
    local = _local_file(repo, filename)
    if local is not None:
        with open(local, "rb") as f:
            f.seek(start)
            data = f.read(end - start)
    else:
        from huggingface_hub import HfFileSystem

        data = HfFileSystem().cat_file(f"{repo}/{filename}", start=start, end=end)
    if len(data) != end - start:
        raise IOError(f"short read from {repo}/{filename}: wanted {end - start} bytes, got {len(data)}")
    return data


@functools.lru_cache(maxsize=64)
def safetensors_header(repo: str, filename: str) -> tuple[dict, int]:
    """(header dict, byte offset of the data section) of a safetensors file, via range reads."""
    head = _read_range_prefix(repo, filename, _HEADER_PREFETCH)
    (n,) = struct.unpack("<Q", head[:8])
    if 8 + n > len(head):
        head = _read_range(repo, filename, 0, 8 + n)
    header = json.loads(head[8:8 + n])
    return header, 8 + n


def _read_range_prefix(repo: str, filename: str, nbytes: int) -> bytes:
    """First min(nbytes, file size) bytes (the header prefetch must not run past EOF on tiny files)."""
    local = _local_file(repo, filename)
    if local is not None:
        with open(local, "rb") as f:
            return f.read(nbytes)
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    size = fs.size(f"{repo}/{filename}")
    return fs.cat_file(f"{repo}/{filename}", start=0, end=min(nbytes, size))


@functools.lru_cache(maxsize=16)
def weight_map(repo: str) -> dict[str, str]:
    """tensor name -> shard filename (``model.safetensors.index.json``), or {} for a single-file checkpoint."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        p = hf_hub_download(repo, "model.safetensors.index.json")
    except LocalEntryNotFoundError:
        # offline and the index is not cached: fine only for a cached single-file checkpoint
        if _local_file(repo, "model.safetensors") is not None:
            return {}
        raise
    except EntryNotFoundError:          # the repo has no index -> single model.safetensors
        return {}
    with open(p) as f:
        return dict(json.load(f)["weight_map"])


def tensor_file(repo: str, tensor: str) -> str:
    wm = weight_map(repo)
    if not wm:
        return "model.safetensors"
    if tensor not in wm:
        raise KeyError(f"{tensor!r} not in {repo} index")
    return wm[tensor]


def has_tensor(repo: str, tensor: str) -> bool:
    wm = weight_map(repo)
    if wm:
        return tensor in wm
    header, _ = safetensors_header(repo, "model.safetensors")
    return tensor in header


def read_tensor(repo: str, tensor: str) -> Tensor:
    """Read one tensor (raw checkpoint dtype, CPU) with a safetensors range read."""
    filename = tensor_file(repo, tensor)
    header, base = safetensors_header(repo, filename)
    if tensor not in header:
        raise KeyError(f"{tensor!r} not in {repo}/{filename}")
    entry = header[tensor]
    dtype = _ST_DTYPES.get(entry["dtype"])
    if dtype is None:
        raise NotImplementedError(f"safetensors dtype {entry['dtype']} of {tensor}")
    start, end = entry["data_offsets"]
    raw = _read_range(repo, filename, base + start, base + end)
    flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    shape = tuple(int(s) for s in entry["shape"])
    if dtype == torch.bool:
        return flat.to(torch.bool).reshape(shape)
    return flat.view(dtype).reshape(shape).clone()


# ----------------------------------------------------------------------------------------------------------
# dequantisation
# ----------------------------------------------------------------------------------------------------------

FP4_E2M1_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def unpack_fp4_codes(packed: Tensor, low_nibble_first: bool = True) -> Tensor:
    """uint8 (..., C/2) -> uint8 codes (..., C); element 2k from the low nibble of byte k by default."""
    lo = packed & 0x0F
    hi = packed >> 4
    pair = (lo, hi) if low_nibble_first else (hi, lo)
    return torch.stack(pair, dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def dequant_mxfp4(packed: Tensor, scales: Tensor, block: int = 32, low_nibble_first: bool = True) -> Tensor:
    """MXFP4 -> float32. ``packed`` uint8 (R, C/2), ``scales`` uint8 E8M0 (R, C/block).

    ``W[i, block*b + t] = e2m1(code) * 2**(scales[i, b] - 127)`` (exact in float32). E8M0 code 255 is NaN.
    """
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 tensors must be uint8")
    R, half = packed.shape
    C = 2 * half
    if scales.shape != (R, C // block) or C % block:
        raise ValueError(f"MXFP4 scale shape {tuple(scales.shape)} does not match ({R}, {C}/{block})")
    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)
    vals = lut[unpack_fp4_codes(packed, low_nibble_first).long()].view(R, C // block, block)
    exp = scales.to(torch.int32) - 127
    W = torch.ldexp(vals, exp.unsqueeze(-1).to(torch.float32)).reshape(R, C)
    if (scales == 255).any():
        W = W.view(R, C // block, block)
        W[scales == 255] = float("nan")
        W = W.reshape(R, C)
    return W


def dequant_fp8_block(w: Tensor, scale_inv: Tensor, block: Sequence[int] = (128, 128)) -> Tensor:
    """FP8 with per-block inverse scales -> float32: ``W[i, j] = float(w[i, j]) * scale_inv[i//b0, j//b1]``."""
    R, C = w.shape
    b0, b1 = int(block[0]), int(block[1])
    expect = (math.ceil(R / b0), math.ceil(C / b1))
    if tuple(scale_inv.shape) != expect:
        raise NotImplementedError(
            f"FP8 scale grid {tuple(scale_inv.shape)} != ceil(shape/block) {expect}: fused or "
            "tensor-parallel-padded layout (e.g. MiMo's qkv_proj), not supported")
    s = scale_inv.to(torch.float32).repeat_interleave(b0, 0)[:R].repeat_interleave(b1, 1)[:, :C]
    return w.to(torch.float32) * s


def read_dequant(repo: str, tensor: str, block_fp8: Sequence[int] = (128, 128), mx_block: int = 32,
                 low_nibble_first: bool = True) -> tuple[Tensor, dict]:
    """Read a weight tensor and dequantise it to float32. Returns (W, info)."""
    raw = read_tensor(repo, tensor)
    base = tensor[: -len(".weight")] if tensor.endswith(".weight") else tensor
    info: dict[str, Any] = {"repo": repo, "tensor": tensor, "stored_dtype": str(raw.dtype).replace("torch.", "")}
    if raw.dtype == torch.uint8 and has_tensor(repo, base + ".weight_scale"):
        scales = read_tensor(repo, base + ".weight_scale")
        W = dequant_mxfp4(raw, scales, block=mx_block, low_nibble_first=low_nibble_first)
        info.update(format="mxfp4", block=mx_block, low_nibble_first=low_nibble_first)
    elif raw.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        if not has_tensor(repo, base + ".weight_scale_inv"):
            raise NotImplementedError(f"FP8 tensor {tensor} without weight_scale_inv")
        W = dequant_fp8_block(raw, read_tensor(repo, base + ".weight_scale_inv"), block_fp8)
        info.update(format="fp8_block", block=list(block_fp8))
    elif raw.is_floating_point():
        W = raw.to(torch.float32)
        info.update(format="dense")
    else:
        raise NotImplementedError(f"don't know how to dequantise {tensor} ({raw.dtype})")
    if not torch.isfinite(W).all():
        raise ValueError(f"non-finite values after dequantising {tensor}")
    return W, info


# ----------------------------------------------------------------------------------------------------------
# cached weight reads
# ----------------------------------------------------------------------------------------------------------

def _atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_weight(model: str, layer: int, name: str, cache: bool = True, return_meta: bool = False):
    """float32 (out, in) weight of projection ``name`` of ``layer`` for a registered dense model.

    Range-read from the checkpoint (no full download), cached at ``data/matrices/<model>/L{layer}_{name}.pt``.
    """
    if name not in LINEAR_NAMES:
        raise ValueError(f"unknown projection {name!r}")
    slug = model_slug(model)
    path = MATRICES_DIR / slug / f"L{layer}_{name}.pt"
    if cache and path.exists():
        d = torch.load(path, weights_only=True)
        return (d["W"], d["meta"]) if return_meta else d["W"]
    repo = resolve_repo(model)
    W, info = read_dequant(repo, hf_tensor_name(layer, name))
    meta = {**info, "model": slug, "layer": layer, "name": name, "shape": list(W.shape)}
    if cache:
        _atomic_save({"W": W, "meta": meta}, path)
    return (W, meta) if return_meta else W


@functools.lru_cache(maxsize=4)
def _mimo_config(repo: str) -> dict:
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json")) as f:
        return json.load(f)


def mimo_tensor_name(layer: int, name: str, repo: str = MIMO_REPO) -> str:
    """Map (layer, name) to a MiMo checkpoint tensor.

    ``name``: ``"gate_proj" | "up_proj" | "down_proj"`` (routed expert 0 in MoE layers, the dense MLP in
    dense layers, e.g. layer 0), ``"experts.<e>.<proj>"`` (routed expert e), ``"o_proj"`` (attention output,
    stored unquantised), or a full tensor name starting with ``"model."``.
    """
    if name.startswith("model.") or name.startswith("lm_head"):
        return name if name.endswith(".weight") else name + ".weight"
    cfg = _mimo_config(repo)
    n_layers = int(cfg["num_hidden_layers"])
    if not 0 <= layer < n_layers:
        raise IndexError(f"MiMo layer {layer} out of range [0, {n_layers})")
    moe = bool(cfg.get("moe_layer_freq", [1] * n_layers)[layer])
    m = re.fullmatch(r"experts\.(\d+)\.(gate_proj|up_proj|down_proj)", name)
    if m:
        if not moe:
            raise ValueError(f"MiMo layer {layer} is dense (no routed experts)")
        e = int(m.group(1))
        if not 0 <= e < int(cfg["n_routed_experts"]):
            raise IndexError(f"expert {e} out of range")
        return f"model.layers.{layer}.mlp.experts.{e}.{m.group(2)}.weight"
    if name in MLP_NAMES:
        return (f"model.layers.{layer}.mlp.experts.0.{name}.weight" if moe
                else f"model.layers.{layer}.mlp.{name}.weight")
    if name == "o_proj":
        return f"model.layers.{layer}.self_attn.o_proj.weight"
    if name in ("q_proj", "k_proj", "v_proj"):
        raise NotImplementedError(
            "MiMo stores q/k/v as one fused FP8 qkv_proj whose block-scale grid is tensor-parallel padded "
            "(216 x 48 scales for 27136 x 6144); use an expert matrix or o_proj")
    raise ValueError(f"unknown MiMo matrix name {name!r}")


def read_mimo_weight(layer: int, name: str, repo: str = MIMO_REPO, cache: bool = True) -> tuple[Tensor, dict]:
    """One MiMo-V2.6-Pro matrix as float32 (out, in), dequantised, cached under data/matrices/mimo/."""
    tensor = mimo_tensor_name(layer, name, repo)
    path = MATRICES_DIR / "mimo" / _sanitize(repo) / f"{_sanitize(tensor)}.pt"
    if cache and path.exists():
        d = torch.load(path, weights_only=True)
        return d["W"], d["meta"]
    cfg = _mimo_config(repo)
    q = cfg.get("quantization_config") or {}
    W, info = read_dequant(repo, tensor, block_fp8=q.get("weight_block_size", (128, 128)),
                           mx_block=int(q.get("mxfp4_block_size", 32)))
    meta = {**info, "model": "mimo", "layer": layer, "name": name, "shape": list(W.shape)}
    if cache:
        _atomic_save({"W": W, "meta": meta}, path)
    return W, meta


def mxfp4_pairing_check(layer: int = 5, expert: int = 0, repo: str = MIMO_REPO) -> dict:
    """Evidence for the FP4 nibble order of the MXFP4 experts (no reference dequantiser is published).

    A routed expert computes down @ (silu(gate x) * up x): intermediate neuron i is row i of gate/up and
    column i of down, and the packed axis of down_proj is that neuron axis. Neuron importance is shared
    across the three matrices, so ``corr(||down[:, i]||, ||gate[i, :]|| * ||up[i, :]||)`` is high for the
    right pairing and drops when columns 2k and 2k+1 of down are swapped (wrong nibble order).
    The input axis of gate/up is checked against the (unquantised, bf16) router ``mlp.gate.weight``, which
    reads the same normalised hidden state: corr of per-input-column norms.
    """
    base = f"model.layers.{layer}.mlp.experts.{expert}"
    out: dict[str, Any] = {}
    gate = {o: read_dequant(repo, f"{base}.gate_proj.weight", low_nibble_first=o)[0] for o in (True, False)}
    up = read_dequant(repo, f"{base}.up_proj.weight")[0]
    down = {o: read_dequant(repo, f"{base}.down_proj.weight", low_nibble_first=o)[0] for o in (True, False)}
    router = read_tensor(repo, f"model.layers.{layer}.mlp.gate.weight").to(torch.float32)

    def corr(a: Tensor, b: Tensor) -> float:
        a = (a - a.mean()) / a.std()
        b = (b - b.mean()) / b.std()
        return float((a * b).mean())

    imp = gate[True].norm(dim=1) * up.norm(dim=1)
    rcol = router.norm(dim=0)
    for o in (True, False):
        tag = "low_nibble_first" if o else "high_nibble_first"
        out[tag] = {
            "corr_down_col_vs_neuron_importance": corr(down[o].norm(dim=0), imp),
            "corr_gate_col_vs_router_col": corr(gate[o].norm(dim=0), rcol),
        }
    return out


# ----------------------------------------------------------------------------------------------------------
# WikiText-2
# ----------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def wikitext2_texts(split: str) -> tuple[str, ...]:
    """Rows of WikiText-2 raw (``split`` in train | validation | test).

    datasets ``("wikitext", "wikitext-2-raw-v1")`` first (fails on datasets>=4 that require a namespace),
    then ``Salesforce/wikitext`` (its canonical home), then the parquet file fetched directly from the Hub.
    All three serve the same parquet rows in the same order.
    """
    if split not in ("train", "validation", "test"):
        raise ValueError(f"split must be train|validation|test, got {split!r}")
    errors = []
    try:
        import datasets

        try:
            datasets.disable_progress_bars()
        except Exception:
            pass
        for path in ("wikitext", "Salesforce/wikitext"):
            try:
                ds = datasets.load_dataset(path, WIKITEXT_CONFIG, split=split)
                return tuple(ds["text"])
            except Exception as e:
                errors.append(f"{path}: {type(e).__name__}")
    except ImportError as e:
        errors.append(f"datasets: {e}")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("Salesforce/wikitext", f"{WIKITEXT_CONFIG}/{split}-00000-of-00001.parquet",
                        repo_type="dataset")
    return tuple(pq.read_table(p).column("text").to_pylist())


def _tokenizer_slug(tokenizer) -> str:
    return _sanitize(str(getattr(tokenizer, "name_or_path", None) or type(tokenizer).__name__))


def wikitext2_ids(tokenizer, split: str, cache: bool = True) -> Tensor:
    """Token ids (1-D int64, CPU) of ``"\\n\\n".join(rows)`` of a WikiText-2 raw split, tokenised once with
    the tokenizer's default special-token handling; cached at ``data/tokens/<tokenizer>__wikitext2_<split>.pt``.
    """
    import hashlib

    path = TOKENS_DIR / f"{_tokenizer_slug(tokenizer)}__wikitext2_{split}.pt"
    vocab = int(len(tokenizer))
    if cache and path.exists():
        d = torch.load(path, weights_only=True)
        if d["meta"].get("vocab") == vocab:
            return d["ids"].to(torch.int64)
    text = WIKITEXT_JOIN.join(wikitext2_texts(split))
    ids = tokenizer(text, return_attention_mask=False, verbose=False)["input_ids"]
    t = torch.tensor(ids, dtype=torch.int64)
    if cache:
        meta = {"tokenizer": str(getattr(tokenizer, "name_or_path", "")), "vocab": vocab, "split": split,
                "dataset": WIKITEXT_CONFIG, "join": WIKITEXT_JOIN, "n_tokens": int(t.numel()),
                "text_sha1": hashlib.sha1(text.encode()).hexdigest()}
        _atomic_save({"ids": t.to(torch.int32), "meta": meta}, path)
    return t


# ----------------------------------------------------------------------------------------------------------
# activation capture
# ----------------------------------------------------------------------------------------------------------

class _StopForward(Exception):
    """Raised by a hook after the last layer whose inputs are needed (skips the rest of the forward)."""


def sample_positions(n_positions: int, n: int, seed: int) -> Tensor:
    """``randperm(n_positions)[:n]`` with ``torch.Generator().manual_seed(seed)`` (uniform, no replacement)."""
    if n > n_positions:
        raise ValueError(f"requested {n} positions but only {n_positions} are available")
    g = torch.Generator().manual_seed(int(seed))
    return torch.randperm(n_positions, generator=g)[:n]


def split_seed(seed: int, split: str) -> int:
    return 2 * int(seed) + (0 if split == "train" else 1)


def _layer_keys(layers: Iterable[int], names: Iterable[str]) -> list[tuple[int, str]]:
    keys = []
    for name in names:
        if name in ACT_KEYS:
            keys.append(name)
        elif name in INPUT_KEY:
            keys.append(INPUT_KEY[name])
        else:
            raise ValueError(f"unknown projection / key {name!r}")
    ukeys = [k for k in ACT_KEYS if k in set(keys)]
    return [(int(layer), k) for layer in sorted(set(int(x) for x in layers)) for k in ukeys]


@torch.no_grad()
def capture_from_ids(model: nn.Module, ids: Tensor, layer_keys: Sequence[tuple[int, str]], n: int,
                     seq_len: int, seed: int, batch_size: Optional[int] = None) -> dict[tuple[int, str], Tensor]:
    """Inputs of the key modules at ``n`` random token positions of the non-overlapping windows of ``ids``.

    Row r of each returned (n, d) float32 CPU tensor is the input at global position
    ``p = sample_positions(n_windows * seq_len, n, seed)[r]``, i.e. window ``p // seq_len``, offset
    ``p % seq_len``. Only windows that contain a sampled position are run, ``batch_size`` windows per
    forward (default: 8192 tokens per batch), and the forward stops after the deepest requested layer.
    """
    if not layer_keys:
        return {}
    device = next(model.parameters()).device
    n_windows = int(ids.numel()) // seq_len
    if n_windows == 0:
        raise ValueError(f"{ids.numel()} tokens < seq_len {seq_len}")
    windows = ids[: n_windows * seq_len].reshape(n_windows, seq_len)
    pos = sample_positions(n_windows * seq_len, n, seed)
    order = torch.argsort(pos)
    pos_sorted = pos[order]
    win_sorted = pos_sorted // seq_len
    off_sorted = pos_sorted % seq_len
    wins = torch.unique_consecutive(win_sorted)
    bs = batch_size or max(1, 8192 // seq_len)

    out: dict[tuple[int, str], Tensor] = {}
    state: dict[str, Tensor] = {}
    hooks = []

    def make_hook(lk: tuple[int, str]):
        def pre_hook(module: nn.Module, args: tuple) -> None:
            x = args[0]
            flat = x.reshape(-1, x.shape[-1])
            if lk not in out:
                out[lk] = torch.empty(n, flat.shape[-1], dtype=torch.float32, device=flat.device)
            out[lk][state["dest"]] = flat.index_select(0, state["local"]).to(torch.float32)
        return pre_hook

    def stop_hook(module: nn.Module, args: tuple, output: Any) -> None:
        raise _StopForward

    base = decoder(model)
    was_training = model.training
    model.eval()                                    # no dropout: capture the inference-time inputs
    try:
        for layer, key in layer_keys:
            hooks.append(get_linear(model, layer, KEY_MODULE[key]).register_forward_pre_hook(make_hook((layer, key))))
        last = max(layer for layer, _ in layer_keys)
        hooks.append(decoder_layers(model)[last].register_forward_hook(stop_hook))
        start = 0
        for b0 in range(0, len(wins), bs):
            bw = wins[b0:b0 + bs]
            end = int(torch.searchsorted(win_sorted, bw[-1], right=True))
            local_row = torch.searchsorted(bw, win_sorted[start:end])
            state["local"] = (local_row * seq_len + off_sorted[start:end]).to(device)
            state["dest"] = order[start:end].to(device)
            try:
                base(input_ids=windows[bw].to(device), use_cache=False)
            except _StopForward:
                pass
            start = end
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    if start != n:
        raise RuntimeError(f"internal error: filled {start} of {n} positions")
    return {lk: X.cpu() for lk, X in out.items()}


def act_path(model: str, layer: int, key: str, split: str) -> Path:
    if split not in SPLIT_SOURCE:
        raise ValueError(f"split must be train|eval, got {split!r}")
    return ACTS_DIR / model_slug(model) / f"L{layer}_{key}_{split}.pt"


def _act_cache_ok(path: Path, n: int, seq_len: int, seed: int, dtype: str) -> bool:
    if not path.exists():
        return False
    try:
        meta = torch.load(path, weights_only=True, mmap=True)["meta"]   # mmap: tensor data is not read
    except Exception:
        return False
    return (meta.get("version") == ACT_CACHE_VERSION and meta.get("seq_len") == seq_len
            and meta.get("seed") == seed and meta.get("dtype") == dtype and meta.get("n", 0) >= n)


def capture_activations(model: nn.Module, tokenizer, layers: Iterable[int], names: Iterable[str] = LINEAR_NAMES,
                        n_train: int = 8192, n_eval: int = 2048, seq_len: int = 512, seed: int = 0, *,
                        batch_size: Optional[int] = None, cache: bool = True,
                        model_name: Optional[str] = None) -> dict[int, dict[str, dict[str, Tensor]]]:
    """Capture layer inputs on WikiText-2 (train -> "train", validation -> "eval"); see the module docstring.

    Returns ``acts[layer][key] = {"train": X_train (n_train, d), "eval": X_eval (n_eval, d)}`` (float32 CPU)
    for every unique input key of ``names`` and writes the cache files unless ``cache=False``.
    """
    slug = model_slug(model_name) if model_name else _model_key_from_model(model)
    lks = _layer_keys(layers, names)
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    result: dict[int, dict[str, dict[str, Tensor]]] = {}
    for split, n in (("train", n_train), ("eval", n_eval)):
        if n <= 0:
            continue
        src = SPLIT_SOURCE[split]
        ids = wikitext2_ids(tokenizer, src)
        sseed = split_seed(seed, split)
        t0 = time.perf_counter()
        X = capture_from_ids(model, ids, lks, n, seq_len, sseed, batch_size)
        dt = time.perf_counter() - t0
        n_windows = int(ids.numel()) // seq_len
        for (layer, key), Xk in X.items():
            result.setdefault(layer, {}).setdefault(key, {})[split] = Xk
            if cache:
                meta = {
                    "version": ACT_CACHE_VERSION, "model": slug,
                    "repo": str(getattr(model, "name_or_path", "")), "dtype": dtype,
                    "layer": layer, "key": key, "module": f"model.layers.{layer}.{KEY_MODULE[key]} (input)",
                    "split": split, "source_split": src, "dataset": WIKITEXT_CONFIG, "join": WIKITEXT_JOIN,
                    "seq_len": seq_len, "seed": seed, "sample_seed": sseed, "n": n,
                    "n_windows": n_windows, "n_positions": n_windows * seq_len,
                    "tokenizer": str(getattr(tokenizer, "name_or_path", "")), "capture_s": dt,
                }
                _atomic_save({"X": Xk.contiguous(), "meta": meta}, act_path(slug, layer, key, split))
    return result


def ensure_activations(model: str, layers: Iterable[int], n_train: int = 8192, n_eval: int = 2048,
                       seq_len: int = 512, seed: int = 0, dtype: torch.dtype = torch.float32, device=None,
                       log=print) -> None:
    """Make sure the activation cache holds >= n_train / n_eval rows for every key of ``layers``.

    Loads the model only if something is missing, then captures all keys of the missing layers at once.
    """
    dname = str(dtype).replace("torch.", "")
    missing = sorted({int(layer) for layer in layers for key in ACT_KEYS
                      if not (_act_cache_ok(act_path(model, layer, key, "train"), n_train, seq_len, seed, dname)
                              and _act_cache_ok(act_path(model, layer, key, "eval"), n_eval, seq_len, seed, dname))})
    if not missing:
        return
    log(f"[extract] capturing {model} activations for layers {missing} (n_train={n_train}, n_eval={n_eval}, "
        f"seq_len={seq_len}, seed={seed})")
    m, tok = load_model(model, dtype=dtype, device=device)
    try:
        capture_activations(m, tok, missing, LINEAR_NAMES, n_train=n_train, n_eval=n_eval, seq_len=seq_len,
                            seed=seed, model_name=model)
    finally:
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_activations(model: str, layer: int, key: str, split: str, n: Optional[int] = None,
                     seq_len: int = 512, seed: int = 0, compute: bool = True,
                     dtype: torch.dtype = torch.float32) -> Tensor:
    """First ``n`` rows (all if None) of the cached inputs ``key`` of ``layer`` ("train" | "eval" split).

    A missing or too-small cache is (re)captured when ``compute`` (prefix-consistent: see module docstring).
    """
    if key in INPUT_KEY:
        key = INPUT_KEY[key]
    path = act_path(model, layer, key, split)
    dname = str(dtype).replace("torch.", "")
    need = n if n is not None else 1
    if not _act_cache_ok(path, need, seq_len, seed, dname):
        if not compute:
            raise FileNotFoundError(f"no activation cache {path} with >= {need} rows")
        defaults = {"train": 8192, "eval": 2048}
        n_tr = max(defaults["train"], n if (split == "train" and n) else 0)
        n_ev = max(defaults["eval"], n if (split == "eval" and n) else 0)
        ensure_activations(model, [layer], n_train=n_tr, n_eval=n_ev, seq_len=seq_len, seed=seed, dtype=dtype)
    X = torch.load(path, weights_only=True)["X"]
    return X if n is None else X[:n].contiguous()


def act_positions(model: str, layer: int, key: str, split: str, n: Optional[int] = None) -> Tensor:
    """(n, 2) int64 ``[window, offset]`` of the cached rows, recomputed from the cache meta.

    Useful to separate window-start tokens (offset 0, where Llama-family models put their "massive
    activations"; they occur at their natural rate 1/seq_len in the sample) from the rest.
    """
    if key in INPUT_KEY:
        key = INPUT_KEY[key]
    meta = torch.load(act_path(model, layer, key, split), weights_only=True, mmap=True)["meta"]
    pos = sample_positions(meta["n_positions"], meta["n"], meta["sample_seed"])
    pos = pos if n is None else pos[:n]
    return torch.stack([pos // meta["seq_len"], pos % meta["seq_len"]], dim=1)


# ----------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------

def activation_stats(X: Tensor, outlier_factor: float = 6.0, top: int = 8) -> dict:
    """Outlier statistics of an activation sample X (n, d).

    * per-channel RMS ``r_j = sqrt(mean_i X_ij^2)``; spread = max/median, max/min, p99/median of r;
    * outlier channels: ``r_j > outlier_factor * median(r)``;
    * crest factor ``max|X| / RMS(X)`` (global) and median over tokens of ``max_j|x_j| / rms(x)``;
    * share of ``sum X^2`` carried by the top 1% channels; excess kurtosis of all entries;
    * per-channel mean / RMS (DC offsets).
    """
    X = X.to(torch.float64)
    n, d = X.shape
    rms_c = X.pow(2).mean(0).sqrt()
    med = float(rms_c.median())
    rms = float(X.pow(2).mean().sqrt())
    order = torch.argsort(rms_c, descending=True)
    k1 = max(1, math.ceil(0.01 * d))
    energy = rms_c.pow(2)
    tok_rms = X.pow(2).mean(1).sqrt().clamp_min(1e-300)
    tok_crest = X.abs().amax(1) / tok_rms
    mu, var = X.mean(), X.var()
    kurt = float(((X - mu) ** 4).mean() / var ** 2) - 3.0
    mean_c = X.mean(0)
    outl = torch.nonzero(rms_c > outlier_factor * med).flatten()
    return {
        "n": n, "d": d, "rms": rms, "absmax": float(X.abs().max()), "max_over_rms": float(X.abs().max()) / rms,
        "token_crest_median": float(tok_crest.median()), "token_crest_max": float(tok_crest.max()),
        "chan_rms_median": med, "chan_rms_max": float(rms_c.max()), "chan_rms_min": float(rms_c.min()),
        "chan_rms_max_over_median": float(rms_c.max()) / med, "chan_rms_max_over_min": float(rms_c.max() / rms_c.min()),
        "chan_rms_p99_over_median": float(torch.quantile(rms_c, 0.99)) / med,
        "top1pct_energy_share": float(energy[order[:k1]].sum() / energy.sum()),
        "excess_kurtosis": kurt,
        "outlier_factor": outlier_factor,
        "outlier_channels": [int(i) for i in outl[torch.argsort(rms_c[outl], descending=True)]],
        "top_channels": [{"ch": int(i), "rms_over_median": float(rms_c[i]) / med,
                          "mean_over_rms": float(mean_c[i] / rms_c[i])} for i in order[:top]],
        "max_abs_mean_over_rms": float((mean_c.abs() / rms_c.clamp_min(1e-300)).max()),
    }


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------

def _fmt_stats(layer: int, key: str, s: dict) -> str:
    return (f"L{layer:>2} {key:<8} rms={s['rms']:.3g} max/rms={s['max_over_rms']:7.1f}  "
            f"chanRMS max/med={s['chan_rms_max_over_median']:6.1f} max/min={s['chan_rms_max_over_min']:8.1f} "
            f"p99/med={s['chan_rms_p99_over_median']:5.2f}  top1%E={s['top1pct_energy_share']:.3f}  "
            f"kurt={s['excess_kurtosis']:7.1f}  outliers(>{s['outlier_factor']:g}x med)={s['outlier_channels'][:10]}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m models.extract", description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="smollm2", help="smollm2 | llama32_1b | mimo | HF repo id")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 29])
    ap.add_argument("--n-train", type=int, default=8192)
    ap.add_argument("--n-eval", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--experts", type=int, nargs="*", default=[0], help="mimo: routed experts to fetch")
    ap.add_argument("--no-stats", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.model == "mimo":
        for layer in args.layers:
            for e in args.experts:
                for proj in MLP_NAMES:
                    name = f"experts.{e}.{proj}" if _mimo_config(MIMO_REPO)["moe_layer_freq"][layer] else proj
                    W, meta = read_mimo_weight(layer, name)
                    print(f"[extract] mimo L{layer} {name}: {tuple(W.shape)} {meta['format']} "
                          f"std={W.std():.4g} absmax={W.abs().max():.4g}")
        print(f"[extract] done in {time.perf_counter() - t0:.1f}s")
        return 0

    for layer in args.layers:
        for name in LINEAR_NAMES:
            read_weight(args.model, layer, name)
    print(f"[extract] weights cached under {MATRICES_DIR / model_slug(args.model)}")
    tok = load_tokenizer(args.model)
    for split in ("train", "validation", "test"):
        ids = wikitext2_ids(tok, split)
        print(f"[extract] wikitext-2 {split}: {ids.numel()} tokens")
    dtype = getattr(torch, args.dtype)
    ensure_activations(args.model, args.layers, n_train=args.n_train, n_eval=args.n_eval, seq_len=args.seq_len,
                       seed=args.seed, dtype=dtype, device=args.device)
    print(f"[extract] activations cached under {ACTS_DIR / model_slug(args.model)} "
          f"({time.perf_counter() - t0:.1f}s)")
    if not args.no_stats:
        stats: dict[str, Any] = {}
        stats_path = ACTS_DIR / model_slug(args.model) / "stats.json"
        if stats_path.exists():
            try:
                stats = json.loads(stats_path.read_text())
            except Exception:
                stats = {}
        for layer in args.layers:
            for key in ACT_KEYS:
                X = load_activations(args.model, layer, key, "train", seq_len=args.seq_len, seed=args.seed,
                                     dtype=dtype, compute=False)
                s = activation_stats(X)
                stats[f"L{layer}_{key}"] = s
                print(_fmt_stats(layer, key, s))
        stats_path.write_text(json.dumps(stats, indent=1))
        print(f"[extract] stats -> {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
