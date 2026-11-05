"""Replace a decoder layer's nn.Linear modules by simulated optics or quantised matrices; perplexity (plan §8.6, G3).

Modules
-------
* ``MatrixLinear(W_eff, bias)``: ``y = x W_eff^T + b`` with a fixed dense matrix (INT4 / GPTQ baselines,
  noise-free optical effective matrices). Computed in float32 whatever the model dtype; output cast back.
* ``OpticalLinear(tiles, ...)``: a linear layer realised by one or more optical blocks (tiles, plan §4).
  Tile t covers inputs ``[c0, c0 + n)`` and outputs ``[r0, r0 + m)`` and carries the complex effective
  matrix ``C`` (m, N_lift) of its optics (DESIGN §1: ``C[k, j] = c_k(e_j)``, the complex homodyne mode
  amplitude of detector k for lifted unit input j), a detector gain ``scale`` (float or (m,)) and an
  encoding (DESIGN §1 "Input encoder"):

      signed:  N_lift = n,   z = x[:, c0:c0+n]
      pair:    N_lift = 2n,  z = [relu(x_t), relu(-x_t)]       (A rail, B rail with the fixed pi step)

      c   = z C^T                           complex (B, m), computed in complex64 (float32 for Re only)
      y_t = Re(c)  or  detector(c)          homodyne readout; ``detector`` adds dynamic noise
      y[:, r0:r0+m] += scale * y_t          tile outputs are summed electronically

  plus an optional digital residual ``x R^T`` (architecture C) and the original bias. ``dac(z) -> z`` is
  applied to the lifted input of every tile (input-DAC quantisation, per-vector absmax in owc.noise).
  Hooks can be set per module or per tile (``tile["dac"]``, ``tile["detector"]``): each tile is its own
  optical block with its own detectors, so a calibrated ``owc.noise.DetectorNoise`` belongs to one tile.
  ``owc.noise.DetectorNoise.__call__(c, generator)`` needs a generator: pass
  ``functools.partial(det, generator=g)``. owc.noise is never imported here.

  With noise-free readout the tile is linear in z; with the pair encoding the map x -> y is
  ``y = W_odd x + W_even |x|`` where, for ``C = [A | B]`` (real parts), ``W_odd = s (A - B) / 2`` and
  ``W_even = s (A + B) / 2``: it is linear in x exactly when B = -A (the ideal lifted target [W, -W]).
  ``dense_parts()`` returns (W_odd, W_even) for analysis.

Swapping
--------
``swap_layer(model, layer, {"q_proj": module, ...})`` installs modules (moved to the layer's device) and
returns the originals; ``restore_layer(model, layer, originals)`` puts them back; ``swapped(...)`` is the
context-manager form.

Perplexity
----------
``perplexity(model, tokenizer, seq_len=1024, max_windows=None, split="test")``: WikiText-2 raw ``split``
joined with "\\n\\n" and tokenised once (cached in data/tokens/), cut into non-overlapping windows of
``seq_len`` tokens (remainder dropped; ``max_windows`` keeps the first windows: a fixed slice). In every
window, tokens 1..seq_len-1 are predicted from their prefix; ``PPL = exp(sum NLL / count)`` over all
predicted tokens of all windows. Batched on the model's device, logits in float32 in chunks, per-token NLL
summed in float64; deterministic for a given model and batch size.

CLI (G3 reference deltas)::

    python -m models.swap baselines --layers 0 15 29     # -> reports/g3_baselines.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.extract import (
    INPUT_KEY,
    LINEAR_NAMES,
    decoder,
    get_linear,
    get_linear_weight,
    linear_parent,
    load_activations,
    load_model,
    resolve_repo,
    wikitext2_ids,
)
from owc.utils import REPO_ROOT

# ----------------------------------------------------------------------------------------------------------
# modules
# ----------------------------------------------------------------------------------------------------------


class MatrixLinear(nn.Module):
    """``y = x W_eff^T (+ bias)`` with a fixed float32 matrix; computed in float32, output in the input dtype."""

    def __init__(self, W_eff: Tensor, bias: Optional[Tensor] = None) -> None:
        super().__init__()
        if W_eff.ndim != 2:
            raise ValueError(f"W_eff must be 2-D, got {tuple(W_eff.shape)}")
        W = W_eff.detach().to(torch.float32).contiguous()
        self.out_features, self.in_features = (int(s) for s in W.shape)
        self.register_buffer("weight", W)
        b = None if bias is None else bias.detach().to(device=W.device, dtype=torch.float32).contiguous()
        if b is not None and b.shape != (self.out_features,):
            raise ValueError(f"bias shape {tuple(b.shape)} != ({self.out_features},)")
        self.register_buffer("bias", b)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x.to(torch.float32), self.weight, self.bias).to(x.dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


@dataclass
class _Tile:
    r0: int
    c0: int
    m: int
    n: int
    encoding: str
    dac: Optional[Callable[[Tensor], Tensor]]
    detector: Optional[Callable[[Tensor], Tensor]]


def lift(x: Tensor, encoding: str) -> Tensor:
    """DESIGN §1 encoder lift: signed -> x; pair -> [relu(x), relu(-x)] (last axis doubles)."""
    if encoding == "signed":
        return x
    if encoding == "pair":
        return torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)
    raise ValueError(f"encoding must be 'signed' or 'pair', got {encoding!r}")


class OpticalLinear(nn.Module):
    """Linear layer computed by optical tiles (see the module docstring for the equations).

    Args:
        tiles: sequence of dicts with keys ``r0``, ``c0``, ``C`` (complex or real (m, N_lift)), ``scale``
            (float or (m,) tensor, default 1), ``encoding`` ("signed" | "pair", default "signed"), and
            optionally ``dac`` / ``detector`` callables overriding the module-level hooks for that tile.
        in_features / out_features: layer shape (default: the extent covered by the tiles).
        bias: (out,) added digitally after the tiles.
        residual: (out, in) dense matrix computed digitally, ``y += x R^T`` (e.g. architecture C residual).
        dac: ``z -> z`` applied to every tile's lifted input (dynamic input-DAC noise).
        detector: ``c (B, m) complex -> y (B, m) real`` replacing ``Re(c)`` (dynamic detector noise).
    """

    def __init__(self, tiles: Sequence[dict], in_features: Optional[int] = None,
                 out_features: Optional[int] = None, *, bias: Optional[Tensor] = None,
                 residual: Optional[Tensor] = None, dac: Optional[Callable[[Tensor], Tensor]] = None,
                 detector: Optional[Callable[[Tensor], Tensor]] = None) -> None:
        super().__init__()
        if len(tiles) == 0 and residual is None:
            raise ValueError("OpticalLinear needs at least one tile or a residual")
        self._tiles: list[_Tile] = []
        max_r = max_c = 0
        for i, t in enumerate(tiles):
            missing = {"r0", "c0", "C"} - set(t)
            if missing:
                raise KeyError(f"tile {i} missing keys {sorted(missing)}")
            enc = t.get("encoding", "signed")
            C = torch.as_tensor(t["C"]).detach()
            if C.ndim != 2:
                raise ValueError(f"tile {i}: C must be 2-D, got {tuple(C.shape)}")
            C = C.to(torch.complex64)                  # real C -> zero imaginary part
            m, n_lift = (int(s) for s in C.shape)
            if enc == "signed":
                n = n_lift
            elif enc == "pair":
                if n_lift % 2:
                    raise ValueError(f"tile {i}: pair encoding needs an even N_lift, got {n_lift}")
                n = n_lift // 2
            else:
                raise ValueError(f"tile {i}: unknown encoding {enc!r}")
            s = torch.as_tensor(t.get("scale", 1.0), dtype=torch.float32).detach()
            if s.ndim > 1 or (s.ndim == 1 and s.shape[0] != m):
                raise ValueError(f"tile {i}: scale must be a scalar or ({m},), got {tuple(s.shape)}")
            r0, c0 = int(t["r0"]), int(t["c0"])
            if r0 < 0 or c0 < 0:
                raise ValueError(f"tile {i}: negative offset")
            self.register_buffer(f"C{i}", C.contiguous())
            self.register_buffer(f"Cr{i}", C.real.contiguous())   # Re(C): fast path when z is real
            self.register_buffer(f"s{i}", s.to(device=C.device))
            self._tiles.append(_Tile(r0, c0, m, n, enc, t.get("dac"), t.get("detector")))
            max_r, max_c = max(max_r, r0 + m), max(max_c, c0 + n)
        if residual is not None:
            residual = residual.detach().to(torch.float32).contiguous()
            max_r, max_c = max(max_r, residual.shape[0]), max(max_c, residual.shape[1])
        self.in_features = int(in_features) if in_features is not None else max_c
        self.out_features = int(out_features) if out_features is not None else max_r
        if max_c > self.in_features or max_r > self.out_features:
            raise ValueError(f"tiles cover {max_r} x {max_c}, larger than the layer "
                             f"{self.out_features} x {self.in_features}")
        if residual is not None and tuple(residual.shape) != (self.out_features, self.in_features):
            raise ValueError(f"residual shape {tuple(residual.shape)} != {(self.out_features, self.in_features)}")
        self.register_buffer("residual", residual)
        b = None if bias is None else bias.detach().to(torch.float32).contiguous()
        if b is not None and b.shape != (self.out_features,):
            raise ValueError(f"bias shape {tuple(b.shape)} != ({self.out_features},)")
        self.register_buffer("bias", b)
        self.dac = dac
        self.detector = detector

    # -- construction helpers --------------------------------------------------------------------------
    @classmethod
    def from_dense(cls, W: Tensor, encoding: str = "signed", scale: Union[float, Tensor] = 1.0,
                   bias: Optional[Tensor] = None, **kw) -> "OpticalLinear":
        """Single tile with the ideal lifted target: C = W (signed) or [W, -W] (pair)."""
        W = W.detach().to(torch.float32)
        C = W if encoding == "signed" else torch.cat([W, -W], dim=1)
        return cls([{"r0": 0, "c0": 0, "C": C, "scale": scale, "encoding": encoding}],
                   in_features=W.shape[1], out_features=W.shape[0], bias=bias, **kw)

    @property
    def tiles(self) -> list[dict]:
        """Tile descriptions (r0, c0, m, n, encoding, C, scale) as stored."""
        return [{"r0": t.r0, "c0": t.c0, "m": t.m, "n": t.n, "encoding": t.encoding,
                 "C": getattr(self, f"C{i}"), "scale": getattr(self, f"s{i}")} for i, t in enumerate(self._tiles)]

    def set_noise(self, dac: Optional[Callable] = None, detector: Optional[Callable] = None) -> None:
        """Set (or clear, with None) the module-level dynamic noise hooks."""
        self.dac = dac
        self.detector = detector

    # -- forward ---------------------------------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"input has {x.shape[-1]} features, expected {self.in_features}")
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.in_features).to(torch.float32)
        y = torch.zeros(xf.shape[0], self.out_features, dtype=torch.float32, device=xf.device)
        for i, t in enumerate(self._tiles):
            z = lift(xf[:, t.c0:t.c0 + t.n], t.encoding)
            dac = t.dac if t.dac is not None else self.dac
            if dac is not None:
                z = dac(z)
            det = t.detector if t.detector is not None else self.detector
            if det is None and not z.is_complex():
                yt = z @ getattr(self, f"Cr{i}").T                       # = Re(z C^T) for real z
            else:
                c = z.to(torch.complex64) @ getattr(self, f"C{i}").T     # complex mode amplitudes
                yt = c.real if det is None else det(c)
            y[:, t.r0:t.r0 + t.m] += getattr(self, f"s{i}") * yt.to(torch.float32)
        if self.residual is not None:
            y = y + xf @ self.residual.T
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_features).to(x.dtype)

    # -- analysis --------------------------------------------------------------------------------------
    @torch.no_grad()
    def dense_parts(self) -> tuple[Tensor, Tensor]:
        """(W_odd, W_even), float32 (out, in): noise-free ``y = W_odd x + W_even |x| (+ bias)``."""
        dev = self.Cr0.device if self._tiles else self.residual.device
        W_odd = torch.zeros(self.out_features, self.in_features, dtype=torch.float32, device=dev)
        W_even = torch.zeros_like(W_odd)
        for i, t in enumerate(self._tiles):
            Cr = getattr(self, f"Cr{i}")
            s = getattr(self, f"s{i}")
            s = s.unsqueeze(1) if s.ndim == 1 else s
            if t.encoding == "signed":
                W_odd[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n] += s * Cr
            else:
                A, B = Cr[:, :t.n], Cr[:, t.n:]
                W_odd[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n] += s * (A - B) / 2
                W_even[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n] += s * (A + B) / 2
        if self.residual is not None:
            W_odd += self.residual
        return W_odd, W_even

    def extra_repr(self) -> str:
        encs = sorted({t.encoding for t in self._tiles})
        return (f"in_features={self.in_features}, out_features={self.out_features}, tiles={len(self._tiles)}, "
                f"encoding={encs}, residual={self.residual is not None}, dac={self.dac is not None}, "
                f"detector={self.detector is not None}")


# ----------------------------------------------------------------------------------------------------------
# swapping
# ----------------------------------------------------------------------------------------------------------

def swap_layer(model: nn.Module, layer: int, modules: dict[str, nn.Module]) -> dict[str, nn.Module]:
    """Install ``modules`` (projection name -> module) into decoder layer ``layer``; returns the originals.

    Each module is moved to the device of the module it replaces (dtype untouched). Shapes are checked
    against ``in_features`` / ``out_features`` when the new module has them.
    """
    originals: dict[str, nn.Module] = {}
    try:
        for name, new in modules.items():
            parent = linear_parent(model, layer, name)
            old = getattr(parent, name)
            for attr in ("in_features", "out_features"):
                if hasattr(new, attr) and hasattr(old, attr) and getattr(new, attr) != getattr(old, attr):
                    raise ValueError(f"layer {layer} {name}: {attr} {getattr(new, attr)} != {getattr(old, attr)}")
            ref = next(iter(old.parameters()), None)
            if ref is None:
                ref = next(iter(old.buffers()), None)
            if ref is not None:
                new.to(device=ref.device)
            setattr(parent, name, new)
            originals[name] = old
    except Exception:
        restore_layer(model, layer, originals)
        raise
    return originals


def restore_layer(model: nn.Module, layer: int, originals: dict[str, nn.Module]) -> None:
    """Undo ``swap_layer``."""
    for name, old in originals.items():
        setattr(linear_parent(model, layer, name), name, old)


@contextlib.contextmanager
def swapped(model: nn.Module, layer: int, modules: dict[str, nn.Module]) -> Iterator[dict[str, nn.Module]]:
    originals = swap_layer(model, layer, modules)
    try:
        yield originals
    finally:
        restore_layer(model, layer, originals)


# ----------------------------------------------------------------------------------------------------------
# perplexity
# ----------------------------------------------------------------------------------------------------------

# model types whose logits are exactly lm_head(final hidden state) (no softcapping / logit scaling)
_PLAIN_HEAD_TYPES = {"llama", "mistral", "qwen2", "qwen3"}
_LOGIT_CHUNK_BYTES = 1 << 28        # 256 MB of float32 logits per head chunk


@torch.no_grad()
def nll_from_ids(model: nn.Module, ids: Tensor, seq_len: int = 1024, max_windows: Optional[int] = None,
                 batch_size: Optional[int] = None, device=None) -> tuple[float, int, int]:
    """(sum of token NLL in nats, number of predicted tokens, number of windows) over non-overlapping windows."""
    n_windows = int(ids.numel()) // seq_len
    if max_windows is not None:
        n_windows = min(n_windows, int(max_windows))
    if n_windows < 1:
        raise ValueError(f"need at least one window of {seq_len} tokens")
    windows = ids[: n_windows * seq_len].reshape(n_windows, seq_len).to(torch.int64)
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    bs = batch_size or max(1, 8192 // seq_len)
    plain = getattr(model.config, "model_type", None) in _PLAIN_HEAD_TYPES
    head = model.get_output_embeddings() if plain else None
    vocab = int(model.config.vocab_size)
    chunk = max(64, _LOGIT_CHUNK_BYTES // (4 * vocab))
    was_training = model.training
    model.eval()
    sums = []
    try:
        for b0 in range(0, n_windows, bs):
            x = windows[b0:b0 + bs].to(dev)
            tgt = x[:, 1:].reshape(-1)
            if plain:
                h = decoder(model)(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
                h = h.reshape(-1, h.shape[-1])
                for c0 in range(0, h.shape[0], chunk):
                    logits = head(h[c0:c0 + chunk]).float()
                    nll = F.cross_entropy(logits, tgt[c0:c0 + chunk], reduction="none")
                    sums.append(nll.double().sum())
            else:
                logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt, reduction="none")
                sums.append(nll.double().sum())
    finally:
        model.train(was_training)
    total = float(torch.stack(sums).cpu().sum())
    return total, n_windows * (seq_len - 1), n_windows


def perplexity(model: nn.Module, tokenizer, seq_len: int = 1024, max_windows: Optional[int] = None,
               split: str = "test", device=None, batch_size: Optional[int] = None) -> float:
    """WikiText-2 raw perplexity (see the module docstring)."""
    ids = wikitext2_ids(tokenizer, split)
    total, count, _ = nll_from_ids(model, ids, seq_len=seq_len, max_windows=max_windows,
                                   batch_size=batch_size, device=device)
    return math.exp(total / count)


# ----------------------------------------------------------------------------------------------------------
# quantisation baselines (G3 reference)
# ----------------------------------------------------------------------------------------------------------

def _rtn_lastdim(x: Tensor, bits: int, sym: bool) -> Tensor:
    """Round-to-nearest of each row of x (..., g) on its own grid (GPTQ reference ``Quantizer``, with the
    same conventions as owc.baselines.quantize_rtn, so results are bitwise identical).

    asym: range [min(x_min, 0), max(x_max, 0)], ``scale = (x_max - x_min) / (2^b - 1)``,
    ``zero = clamp(round(-x_min / scale), 0, 2^b - 1)``; sym: ``x_max = max(-x_min, x_max)``,
    ``x_min = -x_max`` (unconditionally), ``zero = 2^(b-1)``; ``q = clamp(round(x / scale) + zero, 0, 2^b - 1)``,
    ``x_hat = scale (q - zero)``. All-zero rows use the range [-1, 1].
    """
    maxq = 2 ** bits - 1
    xmin = x.amin(-1, keepdim=True).clamp(max=0)
    xmax = x.amax(-1, keepdim=True).clamp(min=0)
    if sym:
        xmax = torch.maximum(-xmin, xmax)
        xmin = -xmax
    deg = (xmin == 0) & (xmax == 0)
    xmin = torch.where(deg, -torch.ones_like(xmin), xmin)
    xmax = torch.where(deg, torch.ones_like(xmax), xmax)
    scale = (xmax - xmin) / maxq
    zero = (torch.full_like(scale, float((maxq + 1) // 2)) if sym
            else torch.round(-xmin / scale).clamp(0, maxq))
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def quantize_rtn_fallback(W: Tensor, bits: int, group_size: int = 128, sym: bool = False) -> Tensor:
    """INT-b RTN, per output row, groups of ``group_size`` consecutive inputs (last group may be shorter).

    Used only when owc.baselines is not importable; follows the GPTQ reference quantiser (see _rtn_lastdim).
    """
    Wf = W.detach().to(torch.float32)
    M, N = Wf.shape
    gs = N if (group_size is None or group_size <= 0 or group_size >= N) else int(group_size)
    nfull = (N // gs) * gs
    out = torch.empty_like(Wf)
    if nfull:
        out[:, :nfull] = _rtn_lastdim(Wf[:, :nfull].reshape(M, nfull // gs, gs), bits, sym).reshape(M, nfull)
    if nfull < N:
        out[:, nfull:] = _rtn_lastdim(Wf[:, nfull:], bits, sym)
    return out


def get_quantizers(log=print) -> dict[str, Any]:
    """owc.baselines quantisers when importable, else the local RTN fallback (no GPTQ)."""
    try:
        from owc import baselines as B

        return {"rtn": B.quantize_rtn, "gptq": getattr(B, "quantize_gptq", None),
                "hessian": getattr(B, "hessian", None), "source": "owc.baselines"}
    except Exception as e:  # missing module or import-time failure
        log(f"[swap] owc.baselines not importable ({type(e).__name__}: {e}); using the local RTN fallback, no GPTQ")
        return {"rtn": quantize_rtn_fallback, "gptq": None, "hessian": None, "source": "models.swap fallback"}


def _rel_errors(Wq: Tensor, W: Tensor, X_eval: Optional[Tensor]) -> dict:
    from owc.metrics import act_rel_error, matrix_rel_error

    fro, _ = matrix_rel_error(Wq, W, fit_scale=False)
    act = act_rel_error(Wq, W, X_eval, fit_scale=False)[0] if X_eval is not None else None
    return {"fro": fro, "act": act}


def run_baselines(model_name: str = "smollm2", layers: Sequence[int] = (0, 15, 29), seq_len: int = 1024,
                  max_windows: Optional[int] = None, group_size: int = 128, out_path=None, device=None,
                  log=print) -> dict:
    """G3 reference: PPL with one layer's linears replaced by INT4-RTN / GPTQ-INT4 / INT3-RTN (and q_proj only)."""
    from owc.utils import provenance

    t_start = time.perf_counter()
    model, tok = load_model(model_name, dtype=torch.float32, device=device)
    dev = next(model.parameters()).device
    q = get_quantizers(log)
    rtn, gptq, hessian = q["rtn"], q["gptq"], q["hessian"]
    ids = wikitext2_ids(tok, "test")
    total, count, n_win = nll_from_ids(model, ids, seq_len=seq_len, max_windows=max_windows)
    ppl0 = math.exp(total / count)
    log(f"[swap] {model_name} fp32 baseline PPL = {ppl0:.4f}  ({n_win} windows x {seq_len}, {count} tokens)")

    def ppl_with(layer: int, mods: dict[str, nn.Module]) -> float:
        with swapped(model, layer, mods):
            t, c, _ = nll_from_ids(model, ids, seq_len=seq_len, max_windows=max_windows)
        return math.exp(t / c)

    res: dict[str, Any] = {
        "model": model_name, "repo": resolve_repo(model_name), "dtype": "float32",
        "eval": {"dataset": "wikitext-2-raw-v1", "split": "test", "join": "\\n\\n", "seq_len": seq_len,
                 "n_windows": n_win, "n_predicted_tokens": count, "max_windows": max_windows},
        "quantizer": {"source": q["source"], "group_size": group_size, "sym": False,
                      "gptq": "quantize_gptq(W, hessian(X_train), bits, group_size)" if gptq else None,
                      "gptq_calibration": "cached layer inputs, WikiText-2 train, 8192 random token positions "
                                          "(seq_len 512), captured from the unquantised fp32 model"},
        "ppl_base": ppl0, "layers": {},
    }
    for layer in layers:
        t0 = time.perf_counter()
        Ws = {nm: get_linear_weight(model, layer, nm) for nm in LINEAR_NAMES}
        keys = sorted({INPUT_KEY[nm] for nm in LINEAR_NAMES})
        X_ev = {k: load_activations(model_name, layer, k, "eval").to(dev) for k in keys}
        X_tr = {k: load_activations(model_name, layer, k, "train").to(dev) for k in keys} if gptq else {}
        H = {k: hessian(X_tr[k]) for k in keys} if gptq else {}
        Q: dict[str, dict[str, Tensor]] = {"rtn4": {}, "rtn3": {}}
        if gptq:
            Q["gptq4"] = {}
        merr: dict[str, dict] = {}
        for nm, W in Ws.items():
            Q["rtn4"][nm] = rtn(W, 4, group_size).to(torch.float32)
            Q["rtn3"][nm] = rtn(W, 3, group_size).to(torch.float32)
            if gptq:
                Q["gptq4"][nm] = gptq(W, H[INPUT_KEY[nm]], 4, group_size).to(torch.float32)
            merr[nm] = {v: _rel_errors(Q[v][nm], W, X_ev[INPUT_KEY[nm]]) for v in Q}
        entry: dict[str, Any] = {"matrix_errors": merr, "ppl": {}, "delta": {}}
        runs = {f"{v}_all": {nm: MatrixLinear(Q[v][nm]) for nm in LINEAR_NAMES} for v in Q}
        runs.update({f"{v}_q": {"q_proj": MatrixLinear(Q[v]["q_proj"])} for v in Q if v != "rtn3"})
        for tag, mods in runs.items():
            p = ppl_with(layer, mods)
            entry["ppl"][tag] = p
            entry["delta"][tag] = p - ppl0
        entry["g3_threshold_delta"] = entry["delta"]["rtn4_all"]
        entry["time_s"] = time.perf_counter() - t0
        res["layers"][str(layer)] = entry
        log(f"[swap] layer {layer}: " + "  ".join(f"{k}={v:.4f} ({entry['delta'][k]:+.4f})"
                                                  for k, v in entry["ppl"].items()) + f"  [{entry['time_s']:.0f}s]")
        del X_ev, X_tr, H
    res["runtime_s"] = time.perf_counter() - t_start
    res["provenance"] = provenance()
    out = REPO_ROOT / "reports" / "g3_baselines.json" if out_path is None else out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    log(f"[swap] wrote {out}")
    print(format_table(res))
    return res


def format_table(res: dict) -> str:
    variants = ["rtn4_all", "gptq4_all", "rtn3_all", "rtn4_q", "gptq4_q"]
    lines = [f"{res['model']} WikiText-2 test PPL (seq {res['eval']['seq_len']}, "
             f"{res['eval']['n_predicted_tokens']} tokens): fp32 baseline {res['ppl_base']:.4f}",
             f"{'layer':>5} | " + " | ".join(f"{v:>18}" for v in variants) + " | q_proj INT4 err fro / act",
             "-" * 140]
    for layer, e in res["layers"].items():
        cells = []
        for v in variants:
            cells.append(f"{e['ppl'][v]:8.4f} ({e['delta'][v]:+.4f})" if v in e["ppl"] else f"{'-':>18}")
        me = e["matrix_errors"]["q_proj"]["rtn4"]
        act = "n/a" if me["act"] is None else f"{me['act']:.4f}"
        lines.append(f"{layer:>5} | " + " | ".join(cells) + f" | {me['fro']:.4f} / {act}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m models.swap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines", help="G3 reference: PPL deltas of INT4-RTN / GPTQ layer swaps")
    b.add_argument("--model", default="smollm2")
    b.add_argument("--layers", type=int, nargs="+", default=[0, 15, 29])
    b.add_argument("--seq-len", type=int, default=1024)
    b.add_argument("--max-windows", type=int, default=None)
    b.add_argument("--group-size", type=int, default=128)
    b.add_argument("--device", default=None)
    b.add_argument("--out", default=None)
    p = sub.add_parser("ppl", help="baseline perplexity only")
    p.add_argument("--model", default="smollm2")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "baselines":
        from pathlib import Path

        run_baselines(args.model, args.layers, seq_len=args.seq_len, max_windows=args.max_windows,
                      group_size=args.group_size, out_path=Path(args.out) if args.out else None,
                      device=args.device)
    elif args.cmd == "ppl":
        model, tok = load_model(args.model, device=args.device)
        print(f"{args.model} PPL = {perplexity(model, tok, args.seq_len, args.max_windows):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
