"""Optical weight compiler (DESIGN.md section 4; plan section 5): objectives, quantisation-aware phase
training, wavefront-matching warm start, evaluation, checkpoint / resume.

Problem
-------
An optical block (the ``OpticalSystem`` protocol; architecture A unless ``arch`` says otherwise) maps lifted
inputs ``z = lift(x)`` to homodyne outputs ``y = Re(C z) = W_opt z`` with ``C`` the complex (M, N_lift) effective
matrix (DESIGN.md section 1). Compiling W means choosing the plate phases (and, with ``gain="per_channel"``,
electronic detector gains) such that ``g * y ~ W x`` for the inputs that matter, i.e. ``s W_opt ~ W_target``
with ``W_target = system.target_lift(W)`` (``[W, -W]`` for the pair encoding).

Objectives (plan 5.1)
---------------------
For a batch of B input vectors x_b (rows of X)::

    L = sum_b || g * y_b - t_b ||^2 / sum_b || t_b ||^2,      y_b = system(lift(x_b)),   t_b = W x_b

* ``"matrix"``: ``x_b ~ N(0, I_N)``. For the signed encoding ``E L = ||g W_opt - W||_F^2 / ||W||_F^2``
  (relative Frobenius error, every input direction weighted equally). For the pair encoding it is the true
  output error for Gaussian inputs: with ``W_opt = [A, B]``, ``y = (A - B)/2 x + (A + B)/2 |x|``, so the
  common-mode part ``(A + B)/2`` is penalised as it acts on real inputs.
* ``"activation"``: ``x_b`` = random rows of ``X_train`` (captured layer inputs; GPTQ/AWQ-style weighting of
  the input space). Without ``X_train`` it falls back to Gaussian inputs and warns.

Detector gain ``g``:

* ``gain="global"``: ``g = s* = <y, t> / <y, y>``, the closed-form least-squares scale of the batch, used
  detached. Since ``dL/ds = 0`` at ``s*`` (envelope theorem) the phase gradient with ``s*`` detached equals the
  gradient of ``min_s L = 1 - <y, t>^2 / (|y|^2 |t|^2)``.
* ``gain="per_channel"``: ``g_k = s* sigma_k exp(a_k - mean(a))``: a learned log-gain vector ``a`` (M,) sets the
  relative channel gains and the overall level is the closed-form scale ``s*`` of the re-weighted batch
  outputs ``sigma_k exp(a_k - mean a) y_k`` (detached, envelope theorem as above). ``a`` is trained by Adam with
  the phases at ``gain_lr_mult`` (default 0.3) times their learning rate. Initialisation (``gain_init``):
  ``"equal"`` (default) ``a = 0, sigma = +1``, i.e. training starts as the global-gain method;
  ``"closed_form"``: per-channel least-squares gains ``s_k = <y_k, t_k> / <y_k, y_k>`` of the initial plates on
  a calibration set (4096 rows of ``X_train``, or Gaussian inputs), ``sigma_k = sign(s_k)`` fixed and
  ``a_k = log|s_k|`` (floored at 1e-3 of the median). Design measurements (16 x 16 Gaussian W with row norms
  spanning 100x, 300 steps, median over 6 seeds, matrix_err after the per-channel refit):

  ===========================================  ==================  ==================
  variant                                      P=24 K=3 (fppw 6.8) P=16 K=2 (fppw 2)
  ===========================================  ==================  ==================
  global gain                                  0.0055              0.185
  absolute log-gains from closed form, lr x1   0.036 (max 0.084)   0.087
  per-batch closed-form per-channel gains      0.026               0.082
  hybrid, closed-form init, lr x1              0.030               0.067
  hybrid, equal init, lr x0.3 (default)        0.0081              0.083
  ===========================================  ==================  ==================

  The per-channel closed form of a random initial system is dominated by its random correlations, so
  starting from it injects a random channel weighting that the optics then fit; learning the absolute level
  lags the optics. With spare capacity the optics balance the channel powers themselves and global training
  is as good or better; when capacity is short, electronic per-channel gains halve the error.

Optimiser (plan 5.2): Adam on every trainable parameter of the system (the phase plates) and ``a``. Learning
rate ``lr_t = lr (t+1)/warmup`` for ``t < warmup``, then a cosine from ``lr`` down to ``lr * lr_final_frac``
reached at the last step (``WarmupCosine``; the same factor for the gain group).

Quantisation-aware training (plan 5.2): the plates use the straight-through blend
``phi + beta (q(phi) - phi).detach()`` (``owc.system.quantize_phase``) with ``beta(t) = 0`` before
``anneal_start * steps``, a linear ramp to 1 at ``anneal_end * steps``, and 1 afterwards (``quant_beta``;
continuous plates, ``levels == 0``, keep ``beta = 0``). ``system.set_quant_beta`` is called every step.

Noise injection (plan 5.2, "QAT applied to glass"): with ``ccfg.noise_train`` and a ``NoiseConfig`` every step
uses a fresh static ``DeviceDraw`` from ``owc.noise.sample_draw(noise, system, gen, scale=noise_train_scale)``
(lazy import; requesting it without ``owc.noise`` raises). With the global gain the closed-form scale is
refitted per draw, i.e. the solution is trained for per-device gain recalibration (``NoiseConfig.recalibrate``
default ``"scale"``).

Evaluation (``evaluate``)
-------------------------
Always on the fabricated plate: ``beta = 1`` when ``levels > 0``. Metrics (relative errors, NOT squared, each
with its own least-squares gain, the ``owc.metrics`` convention; per-output gains for ``gain="per_channel"``):

* ``matrix_err = ||s W_opt - W_target||_F / ||W_target||_F`` (lifted Frobenius; ``scale`` = that s);
* ``act_err = ||s Y - X W^T||_F / ||X W^T||_F`` with ``Y = lift(X) W_opt^T`` on ``X_eval``; without ``X_eval``,
  on ``n_probe`` (default 2048) Gaussian probes and ``gaussian_eval = True`` (``act_scale`` = that s);
* ``eta, eta_signal, eta_plane`` from ``system.efficiency`` on up to ``eta_samples`` evaluation inputs;
* ``imag_frac = ||Im C||_F / ||C||_F`` (light in the unread quadrature);
* ``matrix_err_cont``, ``act_err_cont``: the same at ``beta = 0`` (continuous phases); ``quant_penalty =
  matrix_err - matrix_err_cont`` and ``quant_penalty_act`` likewise: the cost of quantising the plates. Before
  the anneal it is the penalty of rounding a continuous design; after QAT the latent continuous phases are
  tuned for the quantiser and the penalty is typically negative (measured, P=192 K=4 L=16, 64 x 64 Gaussian:
  quantised 0.018 vs latent continuous 0.066 at the end; continuous 0.011 vs quantised 0.068 before the
  anneal). The fair continuous reference is a separate ``levels=0`` compile;
* pair encoding only: ``matrix_err_signed`` (error of the signed-equivalent part ``(A - B)/2``) and
  ``common_mode = ||s (A + B)/2||_F / ||W||_F``.

The objective is invariant to the overall optical power (the gain absorbs it), so nothing in it rewards
efficiency: ``eta`` is whatever the error-minimising plates happen to couple. Measured at P=192 K=4 (64 x 64
Gaussian, 300 steps): eta = 3.3e-4 from random phases, 9.2e-3 from a WFM start (0.12 right after WFM),
for errors 0.018 and 0.011. Track it; it sets the laser-power line of the cost tally.

``CompileResult.scale`` is the deployed detector gain: ``act_scale`` for the activation objective, ``scale``
(the Frobenius one) for the matrix objective; a float, or an (M,) tensor for per-channel gains.
Evaluations happen at step 0, every ``eval_every`` steps, at the auto-prune step and at the end.

Auto-prune (plan 12): at step ``round(prune_at * steps)`` the run stops (``pruned = True``) when
``min(err, err_cont) > prune_factor * baseline_err``, where err is ``act_err`` for the activation objective
with ``X_eval`` and ``matrix_err`` otherwise (the runner's metric). The continuous error is included because at
20 % of training the plates are usually not annealed yet: a run is pruned only if even its continuous phases
are clearly losing.

Initialisation (plan 5.3)
-------------------------
``"random"`` (``phi ~ U(0, 2 pi init_scale)``) and ``"zeros"`` come from the system. ``"wfm"`` is wavefront matching
(Hashimoto et al., Opt. Lett. 30, 2620 (2005); Fontaine et al., Nat. Commun. 10, 1865 (2019), MPLC design),
see ``wavefront_matching``. Its plates start from zero; quantisation is off during WFM. The WFM modes are the
encoder basis functions (Frobenius fit) or, for the activation objective with ``X_train``
(``wfm_inputs="auto"``), lifted training activations (activation-weighted fit). Measured step-0 errors:
0.65-0.76 (WFM, 10 sweeps) vs 0.98-1.00 (random) at P=24 K=3 for two 8 x 8 Gaussian W; 0.82 vs 1.00 at
P=192 K=4 for 64 x 64 (0.0106 vs 0.0185 after 300 steps at L=16). The per-mode phase rule of MPLC mode sorters
gives 0.97-1.00, no better than random; see ``wavefront_matching``.

Checkpoints
-----------
With ``run_dir``, ``run_dir/ckpt.pt`` is written atomically after initialisation, every ``checkpoint_every``
steps and at the end (with the final result): system state, optimizer, scheduler, step, history, loss EMA, all
RNG states (data / noise generators, torch CPU and initialised CUDA generators, numpy, python) and a
fingerprint of the problem. ``compile_matrix`` resumes from it (a finished checkpoint returns the stored
result without recomputation) and ends with exactly the result of an uninterrupted run (bitwise on CPU;
phase gradients are bitwise deterministic on the GPU as well). A checkpoint whose fingerprint (W, X, optics,
training settings) differs is moved to ``ckpt.pt.stale`` and the compile starts fresh. The system's optional
``prepare`` hook (e.g. arch B's block pre-fit) runs on fresh starts only; a resume restores its outcome from
the checkpointed state dict.

Large problems: ``ccfg.grad_checkpoint`` is forwarded to the system, effective matrices are extracted in
chunks of ``ccfg.probe_chunk`` probes (capped by ``eval_chunk`` to a memory budget), evaluation runs under
``torch.no_grad``, and nothing is accumulated per step (the loss EMA is a single device scalar, synchronised
only at evaluation points). Each evaluation extracts two effective matrices (quantised and continuous) and runs
``eta_samples`` full forwards; at P=576 that is ~7 s.

Grid refinement (``ccfg.refine_oversample``, ``refine_steps``; appended by the integration step)
-----------------------------------------------------------------------------------------------
At ``oversample = 2`` a plate pixel is 2 x 2 field samples, so the field grid's Nyquist frequency is exactly
``1 / pitch``, the first zero of a sharp pixel's sinc spectrum. Everything the pixel edges diffract beyond it is
aliased back into the band instead of leaving (or being removed by the band limit, whose cut-off is ~``1/pitch``
at ``d_rel = 1`` on every grid). Plates trained on that grid partly fit the aliasing: measured on a 32 x 32
Gaussian W, P = 64, K = 4, L = 16, pitch 4 lambda, d_rel = 1, 400 steps, the same plates give

=================  ===========  ===========  ===========  ============================
trained at         eval os = 2  eval os = 4  eval os = 8  ``|C(os=8)|`` / ``|C(train)|``
=================  ===========  ===========  ===========  ============================
os = 2             0.0365       0.0658       0.0748       0.78
os = 3 (0.0369)    0.0544       0.0390       0.0436       0.91
os = 4             0.0637       0.0383       0.0401       0.96
os = 2, then 40    -            0.0381       0.0396       -
steps at os = 4
os = 2, then 100   -            0.0332       0.0352       -
steps at os = 4
=================  ===========  ===========  ===========  ============================

(matrix_err after a scale fit; pitch 2 lambda behaves the same: 0.0377 -> 0.0738). So an os = 2 compile
overstates the accuracy of the physical plates about twofold, i.e. by the size of the INT4 error itself, and
also overstates eta (more light stays in the band). A short refinement on a converged grid fixes it at a
fraction of the cost of training there: after the main compile, ``refine_steps`` quantised steps on the
``refine_oversample`` grid (``_refine``). A full os = 4 compile at P = 576 costs 1.98 s per step at batch 16
(n = 4608) against 0.28 s at os = 2 and batch 32, so 2000 os = 2 steps plus a few hundred os = 4 steps is ~3x
cheaper than training at os = 4 and ends lower. ``owc.transfer`` re-evaluates any compiled plates on another
grid (the runner's ``check_oversample``).

Extensions beyond DESIGN.md section 4 (additive): ``evaluate`` keywords (``n_probe``, ``probe_seed``,
``eta_samples``, ``chunk``, ``cont``; ``gain`` may also be a fixed float or (M,) tensor), ``compile_matrix``
keywords (``wfm_modes``, ``wfm_inputs``, ``wfm_phase``, ``eta_samples``, ``gain_init``, ``gain_lr_mult``), and the
helpers ``quant_beta``, ``WarmupCosine``, ``stream_seed``, ``wavefront_matching``, ``wfm_supported``,
``build_system``, ``eval_chunk``, ``eval_inputs``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from .config import CompileConfig, NoiseConfig, OpticsConfig, to_dict
from .metrics import per_channel_scale, rel_error
from .propagate import propagate_segment
from .system import OpticalSystem
from .utils import complex_dtype, get_device, real_dtype

__all__ = [
    "CompileResult",
    "compile_matrix",
    "evaluate",
    "wavefront_matching",
    "wfm_supported",
    "build_system",
    "quant_beta",
    "WarmupCosine",
    "stream_seed",
    "eval_chunk",
    "eval_inputs",
    "OBJECTIVES",
    "GAINS",
    "INITS",
]

TWO_PI = 2.0 * math.pi
OBJECTIVES = ("matrix", "activation")
GAINS = ("global", "per_channel")
GAIN_INITS = ("equal", "closed_form")
INITS = ("random", "zeros", "wfm")
WFM_PHASE_MODES = ("common", "per_mode")
WFM_INPUTS = ("auto", "basis", "activations")
CKPT_VERSION = 1
_EMA = 0.98                                # loss EMA decay (bias-corrected): ~50-step window
#: Evaluation memory budget: probe / efficiency chunks are capped so that ~4 grid fields per probe fit in it
#: (measured effective-matrix peak ~1.7 fields per probe at P = 576; the full-field efficiency pass is larger).
#: At n = 4096 (P = 1024) a chunk of 64 probes would need ~15 GB. Override with OWC_EVAL_MEM_GB.
EVAL_MEM_BYTES = float(os.environ.get("OWC_EVAL_MEM_GB", "4")) * 2 ** 30
_N_CAL = 4096                              # calibration rows for the per-channel gain initialisation
# independent random streams of one compile (stream_seed)
_S_INIT, _S_DATA, _S_NOISE, _S_EVAL, _S_WFM, _S_CAL = range(6)
# compile settings that do not change the training trajectory (excluded from the checkpoint fingerprint); the
# refine_* settings only shape the separate refinement stage, which has its own checkpoint and fingerprint
_NON_TRAJECTORY = ("eval_every", "eval_samples", "checkpoint_every", "probe_chunk", "grad_checkpoint",
                   "refine_oversample", "refine_steps", "refine_lr_frac", "refine_batch")

PathLike = Union[str, Path]
LogFn = Callable[..., Any]


# ------------------------------------------------------------------------------------------------
# result
# ------------------------------------------------------------------------------------------------

@dataclass
class CompileResult:
    """Outcome of ``compile_matrix`` (DESIGN.md section 4).

    ``system``: the compiled system, left in the fabricated state (``beta = 1`` if ``levels > 0``).
    ``W`` (M, N) as given; ``W_target`` (M, N_lift) the lifted target. ``scale``: deployed detector gain (float or
    (M,) tensor), ``y_hat = scale * W_opt lift(x)``. ``metrics``: final evaluation plus bookkeeping (JSON-able).
    ``history``: one dict per evaluation point. ``W_opt = Re(C_opt)``, ``C_opt`` (M, N_lift) complex, both
    at ``beta = 1`` (quantised) when ``levels > 0``.
    """

    system: nn.Module
    W: Tensor
    W_target: Tensor
    scale: Union[float, Tensor]
    metrics: dict
    history: List[dict]
    pruned: bool
    W_opt: Tensor
    C_opt: Tensor


# ------------------------------------------------------------------------------------------------
# schedules and seeds
# ------------------------------------------------------------------------------------------------

def quant_beta(step: int, steps: int, levels: int, anneal_start: float, anneal_end: float) -> float:
    """Quantisation blend for training step ``step`` (0-based) of ``steps``.

    ``0`` for ``levels <= 0`` (continuous plates). Otherwise ``0`` for ``step < anneal_start * steps``, rising
    linearly to ``1`` at ``anneal_end * steps`` and ``1`` from there on (a step function at ``anneal_start * steps``
    if ``anneal_end <= anneal_start``).
    """
    if int(levels) <= 0:
        return 0.0
    T = max(1, int(steps))
    a, b = float(anneal_start) * T, float(anneal_end) * T
    if step < a:
        return 0.0
    if b <= a:
        return 1.0
    return float(min(1.0, (step - a) / (b - a)))


class WarmupCosine:
    """Learning-rate factor for ``torch.optim.lr_scheduler.LambdaLR`` (a picklable callable).

    ``f(t) = (t + 1) / warmup`` for ``t < warmup``; then ``f = frac + (1 - frac) (1 + cos(pi p)) / 2`` with
    ``p = (t - warmup) / (steps - 1 - warmup)`` clipped to [0, 1], so ``f = 1`` at the end of the warm-up and
    ``f = frac`` at the last step ``t = steps - 1``.
    """

    def __init__(self, steps: int, warmup: int, final_frac: float):
        self.steps = int(steps)
        self.warmup = max(0, int(warmup))
        self.final_frac = float(final_frac)

    def __call__(self, t: int) -> float:
        w = self.warmup
        if t < w:
            return (t + 1) / w
        span = self.steps - 1 - w
        if span <= 0:
            p = 0.0 if t <= w else 1.0
        else:
            p = min(1.0, max(0.0, (t - w) / span))
        return self.final_frac + (1.0 - self.final_frac) * 0.5 * (1.0 + math.cos(math.pi * p))


def stream_seed(seed: int, stream: int) -> int:
    """Seed of one independent random stream of a compile (SplitMix64 finaliser of ``(seed, stream)``)."""
    mask = (1 << 64) - 1
    x = (int(seed) * 0x9E3779B97F4A7C15 + (int(stream) + 1) * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return x & 0x7FFFFFFFFFFFFFFF


def _generator(seed: int, stream: int) -> torch.Generator:
    return torch.Generator().manual_seed(stream_seed(seed, stream))


# ------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------

def _stacks(system: nn.Module) -> list:
    fn = getattr(system, "plate_stacks", None)
    if callable(fn):
        return list(fn())
    st = getattr(system, "stack", None)
    return [st] if st is not None else []


def _levels(system: nn.Module) -> int:
    Ls = [int(getattr(s, "levels", 0)) for s in _stacks(system)]
    if Ls:
        return max(Ls)
    return int(getattr(getattr(system, "cfg", None), "levels", 0) or 0)


def _beta(system: nn.Module) -> Optional[float]:
    st = _stacks(system)
    return float(st[0].beta) if st and hasattr(st[0], "beta") else None


def _device_dtype(system: nn.Module) -> Tuple[torch.device, torch.dtype]:
    ps = list(system.phase_parameters()) if hasattr(system, "phase_parameters") else []
    if not ps:
        ps = list(system.parameters())
    if not ps:
        raise ValueError("system has no parameters; cannot infer its device and dtype")
    p = ps[0]
    dt = p.dtype
    if dt.is_complex:
        dt = real_dtype(dt)
    return p.device, dt


def _phase_numel(system: nn.Module) -> int:
    ps = system.phase_parameters() if hasattr(system, "phase_parameters") else []
    return int(sum(p.numel() for p in ps))


def _trainable(system: nn.Module) -> List[nn.Parameter]:
    """Phase parameters first, then any other trainable parameter of the system (deduplicated)."""
    out: List[nn.Parameter] = []
    seen = set()
    first = list(system.phase_parameters()) if hasattr(system, "phase_parameters") else []
    for p in first + list(system.parameters()):
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def _is_pair(system: nn.Module, N: int) -> bool:
    enc = getattr(getattr(system, "encoder", None), "encoding", None) or \
        getattr(getattr(system, "cfg", None), "encoding", None)
    return enc == "pair" and int(getattr(system, "N_lift", -1)) == 2 * int(N)


def _plain(x: Any) -> Any:
    """Tensors / numpy scalars -> Python (lists for vectors), recursively (JSON-able metrics)."""
    if isinstance(x, Tensor):
        x = x.detach().cpu()
        return x.item() if x.numel() == 1 else x.tolist()
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _scalar_row(d: dict) -> dict:
    """Keep the scalar (or None) entries of a metrics dict, for history rows."""
    out = {}
    for k, v in d.items():
        if isinstance(v, Tensor) and v.numel() == 1:
            v = v.item()
        if v is None or isinstance(v, (bool, int, float, str)):
            out[k] = v
    return out


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _gpu_peak_gb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device)) / 2 ** 30


def _takes_kw(fn: Callable, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _tensor_digest(t: Optional[Tensor]) -> Optional[str]:
    if t is None:
        return None
    a = t.detach().to("cpu").contiguous()
    h = hashlib.sha1(str((tuple(a.shape), str(a.dtype))).encode())
    h.update(a.view(torch.uint8).numpy().tobytes() if a.numel() else b"")
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------
# system construction
# ------------------------------------------------------------------------------------------------

def build_system(arch: str, optics: OpticsConfig, M: int, N: int, W: Optional[Tensor] = None,
                 arch_params: Optional[dict] = None, device: Any = None,
                 generator: Optional[torch.Generator] = None, init: str = "random", init_scale: float = 1.0,
                 log: Optional[LogFn] = None) -> nn.Module:
    """``owc.archs.build_system`` when that package imports cleanly, else ``OpticalSystem`` for arch "A".

    The architecture package is optional for arch A: if importing it fails for any reason the compiler falls
    back to ``owc.system.OpticalSystem`` (with a log line when the failure is not a plain ImportError, since
    that indicates a broken package). Other architectures need ``owc.archs`` and raise.
    """
    arch = str(arch)
    builder = None
    err: Optional[BaseException] = None
    try:
        from .archs import build_system as builder  # type: ignore[no-redef]
    except ImportError as e:              # package or function not there (yet)
        err = e
    except Exception as e:                # SyntaxError or any import-time failure of a half-written package
        err = e
        if log is not None:
            log(f"compile: owc.archs failed to import ({type(e).__name__}: {e}); "
                f"{'using OpticalSystem' if arch == 'A' else 'cannot build arch ' + arch}")
    if builder is not None:
        return builder(arch, optics, int(M), int(N), W=W, arch_params=arch_params, device=device,
                       generator=generator, init=init, init_scale=init_scale)
    if arch != "A":
        raise RuntimeError(f"arch {arch!r} needs owc.archs.build_system, which is unavailable ({err!r})")
    if arch_params and log is not None:
        log(f"compile: arch_params {arch_params} ignored by the built-in architecture A")
    return OpticalSystem(optics, int(N), int(M), device=device, generator=generator, init=init,
                         init_scale=init_scale)


# ------------------------------------------------------------------------------------------------
# evaluation
# ------------------------------------------------------------------------------------------------

def _scale_out(s: Any) -> Any:
    if isinstance(s, Tensor):
        s = s.detach().to("cpu", torch.float64)
        return float(s) if s.numel() == 1 else s
    return float(s)


def _errors(C: Tensor, W: Tensor, W_t: Tensor, Z64: Tensor, T64: Tensor, gain: Any,
            pair: bool) -> Dict[str, Any]:
    """Matrix / activation errors of one complex effective matrix C (see ``evaluate``)."""
    Wo = C.real.to(torch.float64)
    Wt = W_t.to(torch.float64)
    Y = Z64 @ Wo.T                                                   # outputs on the evaluation inputs
    if isinstance(gain, str):
        pc = gain == "per_channel"
        if pc:                                                       # one gain per output row
            me, ms = rel_error(Wo.T, Wt.T, per_channel=True)
        else:
            me, ms = rel_error(Wo, Wt)
        ae, as_ = rel_error(Y, T64, per_channel=pc)
    else:                                                            # fixed (calibrated) gain
        g = torch.as_tensor(gain, dtype=torch.float64).to(Wo.device).reshape(-1)
        gr = g.reshape(-1, 1) if g.numel() > 1 else g.reshape(())
        gc = g.reshape(1, -1) if g.numel() > 1 else g.reshape(())
        me, _ = rel_error(Wo * gr, Wt, fit_scale=False)
        ae, _ = rel_error(Y * gc, T64, fit_scale=False)
        ms = as_ = g if g.numel() > 1 else float(g)
    out: Dict[str, Any] = {"matrix_err": float(me), "act_err": float(ae), "scale": _scale_out(ms),
                           "act_scale": _scale_out(as_)}
    cn = float(torch.linalg.vector_norm(C))
    out["imag_frac"] = float(torch.linalg.vector_norm(C.imag)) / cn if cn > 0.0 else float("nan")
    if pair:
        N = W.shape[1]
        A, B = Wo[:, :N], Wo[:, N:]
        W64 = W.to(torch.float64)
        ed, sd = rel_error((A - B) / 2.0, W64)
        wn = float(torch.linalg.vector_norm(W64))
        out["matrix_err_signed"] = float(ed)
        out["common_mode"] = float(torch.linalg.vector_norm(sd * (A + B) / 2.0)) / wn if wn > 0 else float("nan")
    return out


def eval_chunk(system: nn.Module, chunk: int) -> int:
    """``chunk`` capped so that one chunk of probes (~4 n x n fields each) stays within ``EVAL_MEM_BYTES``."""
    st = _stacks(system)
    n = int(getattr(st[0], "n", 0)) if st else int(getattr(getattr(system, "cfg", None), "n", 0) or 0)
    if n <= 0:
        return max(1, int(chunk))
    cd = getattr(st[0], "cdtype", torch.complex64) if st else torch.complex64
    item = 16 if cd == torch.complex128 else 8
    return max(1, min(int(chunk), int(EVAL_MEM_BYTES // (4 * n * n * item))))


def _effective(system: nn.Module, draw: Any, chunk: int) -> Tensor:
    fn = system.effective_matrix
    return fn(draw, complex=True, chunk=chunk) if _takes_kw(fn, "chunk") else fn(draw, complex=True)


def _efficiency(system: nn.Module, Z: Tensor, draw: Any, chunk: int) -> Dict[str, float]:
    fn = getattr(system, "efficiency", None)
    nan = float("nan")
    if fn is None or Z.shape[0] == 0:
        return {"eta": nan, "eta_signal": nan, "eta_plane": nan}
    r = fn(Z, draw, chunk=chunk) if _takes_kw(fn, "chunk") else fn(Z, draw)
    return {k: float(r.get(k, nan)) for k in ("eta", "eta_signal", "eta_plane")}


@torch.no_grad()
def eval_inputs(system: nn.Module, W: Tensor, X_eval: Optional[Tensor], n_probe: int = 2048,
                probe_seed: int = 0) -> Tuple[Tensor, Tensor, Tensor, Tensor, bool]:
    """Evaluation set of ``evaluate``: ``(W, W_target, Z, T64, gaussian)`` on the system's device.

    ``X = X_eval`` or ``n_probe`` standard Gaussian probes drawn in float64 on the CPU from ``probe_seed`` (so the
    probes are identical on every device); ``Z = lift(X)`` (system real dtype), ``T64 = X W^T`` (float64).
    """
    dev, rd = _device_dtype(system)
    W = W.detach().to(dev, rd)
    gaussian = X_eval is None
    if gaussian:
        g = torch.Generator().manual_seed(int(probe_seed))
        X = torch.randn(int(n_probe), int(W.shape[1]), generator=g, dtype=torch.float64).to(dev, rd)
    else:
        X = X_eval.detach().to(dev, rd)
    return W, system.target_lift(W), system.lift(X), X.to(torch.float64) @ W.to(torch.float64).T, gaussian


@torch.no_grad()
def _evaluate(system: nn.Module, W: Tensor, X_eval: Optional[Tensor], gain: Any = "global", draw: Any = None,
              *, n_probe: int = 2048, probe_seed: int = 0, eta_samples: int = 512, chunk: int = 64,
              cont: bool = True) -> Tuple[Dict[str, Any], Tensor]:
    """``evaluate`` plus the complex effective matrix at the evaluation state (beta = 1 if levels > 0)."""
    if isinstance(gain, str) and gain not in GAINS:
        raise ValueError(f"unknown gain {gain!r}; expected one of {GAINS} or a fixed float / (M,) tensor")
    W, W_t, Z, T64, gaussian = eval_inputs(system, W, X_eval, n_probe, probe_seed)
    N = int(W.shape[1])
    Z64 = Z.to(torch.float64)
    pair = _is_pair(system, N)
    L = _levels(system)
    beta0 = _beta(system)
    chunk = eval_chunk(system, chunk)
    try:
        if L > 0:
            system.set_quant_beta(1.0)
        C = _effective(system, draw, chunk)
        out = _errors(C, W, W_t, Z64, T64, gain, pair)
        out.update(_efficiency(system, Z[:max(0, int(eta_samples))], draw, chunk))
        if L > 0 and cont:
            system.set_quant_beta(0.0)
            Cc = _effective(system, draw, chunk)
            ec = _errors(Cc, W, W_t, Z64, T64, gain, pair)
            out["matrix_err_cont"], out["act_err_cont"] = ec["matrix_err"], ec["act_err"]
            del Cc
        else:
            out["matrix_err_cont"], out["act_err_cont"] = out["matrix_err"], out["act_err"]
    finally:
        if beta0 is not None:
            system.set_quant_beta(beta0)
    out["quant_penalty"] = out["matrix_err"] - out["matrix_err_cont"]
    out["quant_penalty_act"] = out["act_err"] - out["act_err_cont"]
    out["gaussian_eval"] = gaussian
    out["n_eval"] = int(Z.shape[0])
    out["levels"] = L
    out["beta_eval"] = 1.0 if L > 0 else 0.0
    out["gain"] = gain if isinstance(gain, str) else "fixed"
    return out, C


def evaluate(system: nn.Module, W: Tensor, X_eval: Optional[Tensor] = None, gain: Any = "global",
             draw: Any = None, *, n_probe: int = 2048, probe_seed: int = 0, eta_samples: int = 512,
             chunk: int = 64, cont: bool = True) -> dict:
    """Metrics of a compiled system against ``W`` (M, N), see the module docstring ("Evaluation").

    Errors are evaluated on the fabricated plates (``beta = 1`` when ``levels > 0``; the system's beta is
    restored afterwards) and, if ``cont``, also on the continuous phases (``*_cont``, ``quant_penalty*``).
    ``gain``: ``"global"`` / ``"per_channel"`` fit least-squares gains per metric (``scale``, ``act_scale``: float
    or (M,) CPU tensor); a float or (M,) tensor is used as a fixed gain instead. ``X_eval`` (B, N): activations;
    ``None`` -> ``n_probe`` Gaussian probes from ``probe_seed`` (``gaussian_eval = True``). ``draw``: optional
    ``DeviceDraw`` (static device errors) passed to the effective matrix and the efficiency. ``chunk``: probes
    per batch, capped by ``eval_chunk`` (memory budget ``OWC_EVAL_MEM_GB``, default 4 GiB).
    """
    out, _ = _evaluate(system, W, X_eval, gain, draw, n_probe=n_probe, probe_seed=probe_seed,
                       eta_samples=eta_samples, chunk=chunk, cont=cont)
    return out


# ------------------------------------------------------------------------------------------------
# wavefront matching
# ------------------------------------------------------------------------------------------------

def wfm_supported(system: nn.Module) -> bool:
    """True for single-stack encoder -> plates -> homodyne systems (``OpticalSystem`` with its own forward)."""
    if not isinstance(system, OpticalSystem):
        return False
    t = type(system)
    return (t.forward is OpticalSystem.forward and t._read is OpticalSystem._read
            and len(_stacks(system)) == 1 and _stacks(system)[0] is system.stack)


def _wfm_chunk(n: int, Ps: int, cdtype: torch.dtype, budget: float = 1.5e9, cap: int = 64) -> int:
    """Modes per WFM batch: about 2 full fields + 8 plate crops per mode within ``budget`` bytes."""
    item = 16 if cdtype == torch.complex128 else 8
    per = (2 * n * n + 8 * Ps * Ps) * item
    return int(max(1, min(cap, budget // per)))


@torch.no_grad()
def wavefront_matching(system: nn.Module, W_target: Tensor, sweeps: int = 20, *, Z: Optional[Tensor] = None,
                       max_modes: int = 256, generator: Optional[torch.Generator] = None,
                       chunk: Optional[int] = None, phase_mode: str = "common",
                       log: Optional[LogFn] = None) -> List[Dict[str, Any]]:
    """Wavefront-matching (WFM) warm start of the plates of an architecture-A system, in place.

    Modes: lifted input vectors ``z_j`` (rows of ``Z``; default the identity, i.e. the encoder basis functions
    ``b_j``). Input field ``E z_j``; desired output field ``o_j = sum_k (W_target z_j)_k r_k / s0`` with ``r_k`` the
    detector reference modes, so the homodyne readout of ``o_j`` is exactly ``W_target z_j / s0``. ``s0`` is the
    largest column norm of ``W_target`` (every ``||o_j|| <= 1 = ||b_j||``); the phase update below is invariant
    to it. For plate k let ``F_j`` be the field incident on the plate (after plates < k) and ``G_j`` the adjoint
    field just after it, ``G_j = P(d_k+1)^dag t_k+1^* ... P(d_K)^dag o_j`` (``PlateStack.backward_planes``), so
    that ``<o_j, u_j> = sum_x conj(G_j) t_k F_j`` for the output ``u_j``, with ``<a, b> = sum conj(a) b``.
    The overlap is linear in ``t_k = exp(i phi_k)``, and the update maximising ``Re sum_j conj(w_j) <o_j, u_j>``
    over phase-only plates, pixel by pixel (sum over the ``os x os`` samples of a plate pixel), is::

        phi_k(pixel) = arg sum_{x in pixel} sum_j w_j G_j(x) conj(F_j(x)).

    ``phase_mode="common"`` (default): ``w_j = 1``. Each plate update is exact coordinate ascent on
    ``Re sum_j <o_j, u_j> = <W_target Z^T, Re(C Z^T)>_F / s0``, the correlation of the optical outputs with the
    targets, all modes held to the reference phase that the homodyne detector reads. ``"per_mode"``:
    ``w_j = exp(i arg <o_j, u_j>)`` (the classic MPLC mode-sorter rule, ``arg sum_j conj(F_j) G_j e^{-i arg
    <o_j, u_j>}`` in the convention ``<a, b> = sum a conj(b)``), a minorise-maximise step on
    ``sum_j |<o_j, u_j>|``. It leaves each mode's output phase free, which an intensity-detected sorter
    tolerates but a homodyne matrix multiplier does not (a column phase ``theta_j`` scales column j of ``Re C``
    by ``cos theta_j``); it is kept for comparison. Both objectives are non-decreasing with every plate update
    when all modes are used.

    Sweeps alternate direction (plates 1..K, then K-1..1, ...; the turnaround plate is not repeated). When
    there are more than ``max_modes`` modes each sweep uses a random subset of that size (``generator``).
    Fields live on the plate-region crop (``propagate_segment``), and each plate visit recomputes the
    forward fields through the updated plates before it and the backward fields through the plates after it,
    for ``chunk`` modes at a time: K (K + 1) propagations per mode and sweep, memory independent of the number
    of modes. Quantisation is off (``beta = 0``) during WFM and restored afterwards. Measured (RX 7900 XTX,
    complex64, K = 4): 2.3 ms per mode and sweep at P = 192 (n = 768), 22 ms at P = 576 (n = 2304), so the
    default 20 sweeps x 256 modes take ~2 min at P = 576 (a 2000-step compile trains for ~9 min); peak 1.4 GB.

    Returns one record per sweep: ``objective`` (``sum_j Re <o_j, u_j>``, or ``sum_j |<o_j, u_j>|`` for
    per_mode, measured before the sweep's first update) and ``fidelity = objective / sum_j ||o_j||`` (1 when
    every output is the normalised target), plus a final record after the last sweep.
    """
    if phase_mode not in WFM_PHASE_MODES:
        raise ValueError(f"unknown phase_mode {phase_mode!r}; expected one of {WFM_PHASE_MODES}")
    if not wfm_supported(system):
        raise TypeError(f"wavefront_matching needs a single-stack OpticalSystem, got {type(system).__name__}")
    enc, st, det = system.encoder, system.stack, system.detector
    K = int(st.K)
    if K == 0 or sweeps <= 0:
        return []
    dev = st.phases.device
    cd, rd = st.cdtype, st.rdtype
    n, Ps, off, P, os_ = st.n, st.Ps, st.off, st.P, st.os
    box = (off, off + Ps, off, off + Ps)
    Wt = W_target.detach().to(dev, rd)
    M, NL = Wt.shape
    s0 = float(torch.linalg.vector_norm(Wt.to(torch.float64), dim=0).max())
    if s0 == 0.0:
        return []
    if Z is not None:
        Z = Z.detach().to(dev, rd)
        if Z.shape[-1] != NL:
            raise ValueError(f"Z must have N_lift={NL} columns, got {tuple(Z.shape)}")
    n_modes = NL if Z is None else int(Z.shape[0])
    use = n_modes if max_modes <= 0 else min(n_modes, int(max_modes))
    chunk = int(chunk) if chunk else _wfm_chunk(n, Ps, cd)
    per_mode = phase_mode == "per_mode"
    beta0 = st.beta
    st.beta = 0.0
    try:
        prep = st.prepare(None)
        for pl in prep.plates:
            if tuple(pl.box) != box:
                raise RuntimeError("WFM expects every plate on the plate region (no device draw)")
        probe = torch.zeros((), dtype=cd, device=dev)
        H = [None if float(d) == 0.0 else st.prop.H_like(probe, d, prep.wavelength) for d in prep.gaps]
        Ha = [None if h is None else h.conj().resolve_conj() for h in H]
        t = [pl.t for pl in prep.plates]

        def seg(u: Tensor, i: int, adjoint: bool = False) -> Tensor:
            h = Ha[i] if adjoint else H[i]
            return u if h is None else propagate_segment(u, h, n, box, box)

        def modes(sel: Tensor):
            for i0 in range(0, sel.numel(), chunk):
                idx = sel[i0:i0 + chunk]
                if Z is None:
                    zc = torch.zeros(idx.numel(), NL, dtype=rd, device=dev)
                    zc[torch.arange(idx.numel(), device=dev), idx.to(dev)] = 1.0
                else:
                    zc = Z[idx.to(dev)]
                yield zc

        def fields(zc: Tensor, k: int) -> Tuple[Tensor, Tensor]:
            u, _ = enc.forward_box(zc)                        # (b, Ps, Ps) on the plate box
            for i in range(k):
                u = seg(u, i) * t[i]
            F = seg(u, k)                                     # incident on plate k
            c = (zc @ Wt.T).to(cd) / s0                       # target detector amplitudes (b, M)
            g = det.adjoint(c)[..., off:off + Ps, off:off + Ps]
            g = seg(g, K, adjoint=True)                       # just after plate K-1
            for i in range(K - 1, k, -1):
                g = seg(g * t[i].conj(), i, adjoint=True)     # just after plate i-1
            return F, g

        def visit(k: int, sel: Tensor, update: bool) -> float:
            A = torch.zeros(Ps, Ps, dtype=cd, device=dev)
            obj = torch.zeros((), dtype=torch.float64, device=dev)
            for zc in modes(sel):
                F, G = fields(zc, k)
                ov = (G.conj() * t[k] * F).sum(dim=(-2, -1))  # <o_j, u_j> (b,)
                if per_mode:
                    mag = ov.abs()
                    w = torch.where(mag > 0, ov / torch.where(mag > 0, mag, torch.ones_like(mag)),
                                    torch.ones_like(ov))
                    A += torch.einsum("b,bxy->xy", w, G * F.conj())
                    obj += mag.sum().to(torch.float64)
                else:
                    A += (G * F.conj()).sum(0)
                    obj += ov.real.sum().to(torch.float64)
                del F, G
            if update:
                Ap = A.reshape(P, os_, P, os_).sum(dim=(1, 3))
                old = torch.remainder(st.phases.detach()[k], TWO_PI)
                phi = torch.where(Ap.abs() > 0, torch.angle(Ap).to(old.dtype), old)
                st.phases.data[k] = phi
                t[k] = st.prepare(None).plates[k].t
            return float(obj)

        def norm_of(sel: Tensor) -> float:
            if Z is None:
                cols = torch.linalg.vector_norm(Wt.to(torch.float64), dim=0)
                return float(cols[sel.to(dev)].sum()) / s0
            zz = Z[sel.to(dev)].to(torch.float64) @ Wt.to(torch.float64).T
            return float(torch.linalg.vector_norm(zz, dim=1).sum()) / s0

        records: List[Dict[str, Any]] = []
        last = None
        sel = torch.arange(n_modes)
        t0 = time.perf_counter()
        for s in range(int(sweeps)):
            if use < n_modes:
                sel = torch.randperm(n_modes, generator=generator)[:use].sort().values
            order = list(range(K)) if s % 2 == 0 else list(range(K - 1, -1, -1))
            if K > 1 and last is not None and order[0] == last and use == n_modes:
                order = order[1:]                            # identical update: skip the turnaround plate
            nrm = norm_of(sel)
            obj0 = None
            for j, k in enumerate(order):
                o = visit(k, sel, update=True)
                if j == 0:
                    obj0 = o
                last = k
            rec = {"sweep": s, "direction": "forward" if s % 2 == 0 else "backward", "objective": obj0,
                   "fidelity": (obj0 / nrm) if (obj0 is not None and nrm > 0) else None, "modes": int(sel.numel())}
            records.append(rec)
            if log is not None and (s == 0 or (s + 1) % max(1, int(sweeps) // 5) == 0 or s + 1 == sweeps):
                log(f"wfm: sweep {s + 1}/{sweeps} fidelity before {rec['fidelity']:.4f} "
                    f"({time.perf_counter() - t0:.1f} s)")
        k_last = last if last is not None else K - 1
        of = visit(k_last, sel, update=False)
        nrm = norm_of(sel)
        records.append({"sweep": int(sweeps), "direction": "final", "objective": of,
                        "fidelity": of / nrm if nrm > 0 else None, "modes": int(sel.numel())})
        return records
    finally:
        st.beta = beta0


# ------------------------------------------------------------------------------------------------
# compiler
# ------------------------------------------------------------------------------------------------

class _CompileRun:
    """State and steps of one ``compile_matrix`` call (see the module docstring)."""

    def __init__(self, W: Tensor, optics: OpticsConfig, ccfg: CompileConfig, X_train: Optional[Tensor],
                 X_eval: Optional[Tensor], arch: str, arch_params: Optional[dict], noise: Optional[NoiseConfig],
                 baseline_err: Optional[float], device: Any, run_dir: Optional[PathLike], log: LogFn,
                 wfm_modes: int, wfm_inputs: str, wfm_phase: str, eta_samples: int, gain_init: str,
                 gain_lr_mult: float, init_state: Optional[Dict[str, Tensor]] = None,
                 init_gain: Optional[Dict[str, Tensor]] = None):
        # refinement stage (see ``_refine``): start from these system tensors (and learned relative gains)
        # instead of a fresh initialisation; no prepare hook, no WFM
        self.init_state = init_state
        self.init_gain = init_gain
        # the refinement stage trains fully quantised plates: its evaluations skip the continuous-phase pass
        self.eval_cont = init_state is None
        if W.dim() != 2:
            raise ValueError(f"W must be (M, N), got {tuple(W.shape)}")
        if ccfg.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {ccfg.objective!r}; expected one of {OBJECTIVES}")
        if ccfg.gain not in GAINS:
            raise ValueError(f"unknown gain {ccfg.gain!r}; expected one of {GAINS}")
        if ccfg.init not in INITS:
            raise ValueError(f"unknown init {ccfg.init!r}; expected one of {INITS}")
        if wfm_inputs not in WFM_INPUTS:
            raise ValueError(f"unknown wfm_inputs {wfm_inputs!r}; expected one of {WFM_INPUTS}")
        if wfm_phase not in WFM_PHASE_MODES:
            raise ValueError(f"unknown wfm_phase {wfm_phase!r}; expected one of {WFM_PHASE_MODES}")
        if gain_init not in GAIN_INITS:
            raise ValueError(f"unknown gain_init {gain_init!r}; expected one of {GAIN_INITS}")
        if not (float(gain_lr_mult) >= 0.0):
            raise ValueError(f"gain_lr_mult must be >= 0, got {gain_lr_mult}")
        self.gain_init, self.gain_lr_mult = gain_init, float(gain_lr_mult)
        if int(ccfg.steps) < 0 or int(ccfg.batch) <= 0:
            raise ValueError("compile.steps must be >= 0 and compile.batch > 0")
        self.log = log
        self.optics, self.ccfg = optics, ccfg
        self.arch, self.arch_params = str(arch), (dict(arch_params) if arch_params else None)
        self.dev = torch.device(device) if device is not None else get_device()
        self.cd = complex_dtype(optics.dtype)
        self.rd = real_dtype(self.cd)
        self.W_in = W
        self.W = W.detach().to(self.dev, self.rd)
        self.M, self.N = int(W.shape[0]), int(W.shape[1])
        self.steps = int(ccfg.steps)
        self.objective = ccfg.objective
        self.gain_mode = ccfg.gain
        if X_train is not None and X_train.shape[-1] != self.N:
            raise ValueError(f"X_train must have N={self.N} columns, got {tuple(X_train.shape)}")
        if X_eval is not None and X_eval.shape[-1] != self.N:
            raise ValueError(f"X_eval must have N={self.N} columns, got {tuple(X_eval.shape)}")
        # X_all: every training input (for system.prepare and WFM); X_train: the activation objective's data
        self.X_all = None if (X_train is None or X_train.shape[0] == 0) else X_train.detach().to(self.dev, self.rd)
        self.X_train = None
        if self.objective == "activation":
            if self.X_all is None:
                msg = "activation objective without X_train: training on Gaussian inputs x ~ N(0, I) instead"
                warnings.warn(msg, stacklevel=3)
                log(f"compile: WARNING {msg}")
            else:
                self.X_train = self.X_all
        self.X_eval = None if X_eval is None else X_eval[:max(1, int(ccfg.eval_samples))].detach().to(self.dev, self.rd)
        self.metric_key = "act_err" if (self.objective == "activation" and self.X_eval is not None) else "matrix_err"
        self.noise = noise
        self.sample_draw: Optional[Callable] = None
        if ccfg.noise_train:
            if noise is None:
                log("compile: WARNING noise_train is set but no NoiseConfig was given; training noise-free")
            else:
                try:
                    from .noise import sample_draw
                except Exception as e:                    # noqa: BLE001 - any import failure is fatal here
                    raise RuntimeError("compile.noise_train needs owc.noise.sample_draw, which failed to "
                                       f"import ({type(e).__name__}: {e})") from e
                self.sample_draw = sample_draw
        self.baseline_err = None if baseline_err is None else float(baseline_err)
        self.prune_step = max(1, int(round(float(ccfg.prune_at) * self.steps)))
        self.prune_enabled = bool(ccfg.prune) and self.baseline_err is not None and self.baseline_err > 0 \
            and self.prune_step < self.steps
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.ckpt = self.run_dir / "ckpt.pt" if self.run_dir is not None else None
        self.wfm_modes, self.wfm_phase, self.eta_samples = int(wfm_modes), wfm_phase, int(eta_samples)
        if wfm_inputs == "auto":                          # match the warm start to the objective's input space
            wfm_inputs = "activations" if (self.objective == "activation" and self.X_all is not None) else "basis"
        self.wfm_inputs = wfm_inputs
        self.seed = int(ccfg.seed)
        self.g_data = _generator(self.seed, _S_DATA)
        self.g_noise = _generator(self.seed, _S_NOISE)
        self.eval_seed = stream_seed(self.seed, _S_EVAL)
        self.levels = 0
        # mutable training state
        self.step = 0
        self.history: List[dict] = []
        self.ema = torch.zeros((), dtype=torch.float64, device=self.dev)
        self.ema_n = 0
        self.pruned = False
        self.prune_info: Optional[dict] = None
        self.wfm_info: Optional[dict] = None
        self.elapsed_prev = 0.0
        self.train_prev = 0.0
        self.train_session = 0.0
        self.resumed = False
        self.last_eval: Optional[Tuple[int, dict, Tensor]] = None
        self.log_gain: Optional[nn.Parameter] = None
        self.gain_sign: Optional[Tensor] = None
        self.t_session = time.perf_counter()
        self._fingerprint = self._make_fingerprint()

    # ---- fingerprint / checkpoint -------------------------------------------------------------
    def _make_fingerprint(self) -> str:
        """Hash of everything that determines the training trajectory and the reported metrics."""
        c = {k: v for k, v in to_dict(self.ccfg).items() if k not in _NON_TRAJECTORY}
        d = {"W": _tensor_digest(self.W_in), "X_train": _tensor_digest(self.X_all),
             "X_eval": _tensor_digest(self.X_eval), "optics": to_dict(self.optics), "compile": c,
             "arch": self.arch, "arch_params": self.arch_params,
             "noise": to_dict(self.noise) if (self.sample_draw is not None and self.noise is not None) else None,
             "baseline_err": self.baseline_err if self.prune_enabled else None,
             "wfm": [self.wfm_modes, self.wfm_inputs, self.wfm_phase] if self.ccfg.init == "wfm" else None,
             "gain": [self.gain_init, self.gain_lr_mult] if self.gain_mode == "per_channel" else None,
             "eta_samples": self.eta_samples, "version": CKPT_VERSION}
        if self.init_state is not None:                   # refinement: the starting plates are part of the problem
            d["init_state"] = hashlib.sha1("".join(f"{k}:{_tensor_digest(v)};" for k, v in
                                                   sorted(self.init_state.items())).encode()).hexdigest()[:16]
            d["init_gain"] = None if self.init_gain is None else _tensor_digest(self.init_gain["log_gain"])
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()

    def fingerprint(self) -> str:
        return self._fingerprint

    def load_checkpoint(self) -> Optional[dict]:
        if self.ckpt is None or not self.ckpt.exists():
            return None
        try:
            state = torch.load(str(self.ckpt), map_location="cpu", weights_only=False)
        except Exception as e:                            # noqa: BLE001 - unreadable file: start fresh
            self.log(f"compile: unreadable checkpoint {self.ckpt} ({type(e).__name__}: {e}); starting fresh")
            os.replace(self.ckpt, self.ckpt.with_name("ckpt.pt.stale"))
            return None
        if not isinstance(state, dict) or state.get("fingerprint") != self.fingerprint():
            self.log(f"compile: checkpoint {self.ckpt} belongs to a different problem/config; moved to "
                     f"ckpt.pt.stale, starting fresh")
            os.replace(self.ckpt, self.ckpt.with_name("ckpt.pt.stale"))
            return None
        return state

    def rng_state(self) -> dict:
        cuda = None
        if torch.cuda.is_initialized():                    # never initialise HIP/CUDA just for a checkpoint
            cuda = torch.cuda.get_rng_state_all()
        return {"data": self.g_data.get_state(), "noise": self.g_noise.get_state(),
                "torch": torch.get_rng_state(), "cuda": cuda, "numpy": np.random.get_state(),
                "python": random.getstate()}

    def set_rng_state(self, r: dict) -> None:
        self.g_data.set_state(r["data"])
        self.g_noise.set_state(r["noise"])
        torch.set_rng_state(r["torch"])
        if r.get("cuda") is not None and torch.cuda.is_available() and \
                len(r["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(r["cuda"])
        np.random.set_state(r["numpy"])
        random.setstate(r["python"])

    def elapsed(self) -> float:
        return self.elapsed_prev + (time.perf_counter() - self.t_session)

    def save_checkpoint(self, final: Optional[dict] = None) -> None:
        if self.ckpt is None:
            return
        self.ckpt.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": CKPT_VERSION, "fingerprint": self.fingerprint(), "step": self.step,
            "system": {k: v.detach().cpu() for k, v in self.system.state_dict().items()},
            "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
            "gain": None if self.log_gain is None else {"log_gain": self.log_gain.detach().cpu(),
                                                        "sign": self.gain_sign.detach().cpu()},
            "ema": self.ema.detach().cpu(), "ema_n": self.ema_n, "history": self.history,
            "rng": self.rng_state(), "elapsed": self.elapsed(), "train_seconds": self.train_prev + self.train_session,
            "wfm": self.wfm_info, "pruned": self.pruned, "prune_info": self.prune_info, "final": final,
        }
        tmp = self.ckpt.with_name("ckpt.pt.tmp")
        torch.save(state, str(tmp))
        os.replace(tmp, self.ckpt)
        self.log(f"ckpt: saved step {self.step}{' (final)' if final is not None else ''}")

    # ---- set-up ---------------------------------------------------------------------------------
    def build(self, prepare: bool = True) -> None:
        """Build the system; ``prepare``: run its optional ``prepare`` hook (fresh starts only: when resuming,
        the checkpointed state dict restores what the hook computed, so systems must keep everything that
        affects their forward model in parameters or persistent buffers)."""
        init = self.ccfg.init
        sys_init = "wfm" if init == "wfm" else init
        self.system = build_system(self.arch, self.optics, self.M, self.N, W=self.W, arch_params=self.arch_params,
                                   device=self.dev, generator=_generator(self.seed, _S_INIT), init=sys_init,
                                   init_scale=self.ccfg.init_scale, log=self.log)
        self.use_wfm = init == "wfm"
        if self.use_wfm and not wfm_supported(self.system) and not hasattr(self.system, "wfm_init"):
            self.log(f"compile: WARNING init='wfm' is not available for {type(self.system).__name__}; "
                     f"using init='random'")
            self.system = build_system(self.arch, self.optics, self.M, self.N, W=self.W,
                                       arch_params=self.arch_params, device=self.dev,
                                       generator=_generator(self.seed, _S_INIT), init="random",
                                       init_scale=self.ccfg.init_scale, log=self.log)
            self.use_wfm = False
        self.levels = _levels(self.system)
        self.W_target = self.system.target_lift(self.W)
        if self.init_state is not None:                   # refinement stage: the plates come from stage 1
            self.system.load_state_dict(self.init_state)
            self.use_wfm = False
        elif prepare and hasattr(self.system, "prepare") and callable(self.system.prepare):
            self.system.prepare(self.W_target, self.X_all, self.ccfg, self.log)
        if hasattr(self.system, "set_grad_checkpoint"):
            self.system.set_grad_checkpoint(bool(self.ccfg.grad_checkpoint))

    def make_optimizer(self) -> None:
        groups = [{"params": _trainable(self.system)}]
        if self.log_gain is not None:
            groups.append({"params": [self.log_gain], "lr": float(self.ccfg.lr) * self.gain_lr_mult})
        self.opt = torch.optim.Adam(groups, lr=float(self.ccfg.lr))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, WarmupCosine(self.steps, self.ccfg.warmup_steps, self.ccfg.lr_final_frac))

    def beta(self, step: int) -> float:
        c = self.ccfg
        return quant_beta(step, self.steps, self.levels, c.anneal_start, c.anneal_end)

    @torch.no_grad()
    def init_gains(self) -> None:
        """Relative per-channel log-gains: zero (``gain_init="equal"``) or the logs of the closed-form
        least-squares gains of the initial plates (``"closed_form"``, signs fixed)."""
        if self.gain_init == "equal":
            self.gain_sign = torch.ones(self.M, dtype=self.rd, device=self.dev)
            self.log_gain = nn.Parameter(torch.zeros(self.M, dtype=self.rd, device=self.dev))
            return
        g = _generator(self.seed, _S_CAL)
        if self.X_train is not None:
            Xc = self.X_train[:_N_CAL].to(torch.float64)
        else:
            Xc = torch.randn(_N_CAL, self.N, generator=g, dtype=torch.float64).to(self.dev)
        Wo = _effective(self.system, None, eval_chunk(self.system, self.ccfg.probe_chunk)).real.to(torch.float64)
        Y = self.system.lift(Xc.to(self.rd)).to(torch.float64) @ Wo.T
        T = Xc @ self.W.to(torch.float64).T
        s = per_channel_scale(Y, T)
        mag = s.abs()
        pos = mag[mag > 0]
        floor = 1e-3 * float(pos.median()) if pos.numel() else 1.0
        sign = torch.where(s < 0, -torch.ones_like(s), torch.ones_like(s))
        self.gain_sign = sign.to(self.dev, self.rd)
        self.log_gain = nn.Parameter(torch.log(mag.clamp_min(floor)).to(self.dev, self.rd))

    def fresh(self) -> None:
        """Initialise plates (WFM), gains, optimizer; evaluate step 0; first checkpoint."""
        self.system.set_quant_beta(self.beta(0))
        if self.use_wfm:
            t0 = time.perf_counter()
            if hasattr(self.system, "wfm_init") and not wfm_supported(self.system):
                recs = self.system.wfm_init(self.W_target, self.ccfg, _generator(self.seed, _S_WFM), self.log)
            else:
                Zw = None
                if self.wfm_inputs == "activations":
                    if self.X_all is None:
                        self.log("compile: wfm_inputs='activations' without X_train; using the basis")
                    else:
                        Zw = self.system.lift(self.X_all)
                recs = wavefront_matching(self.system, self.W_target, int(self.ccfg.wfm_iters), Z=Zw,
                                          max_modes=self.wfm_modes, generator=_generator(self.seed, _S_WFM),
                                          chunk=None, phase_mode=self.wfm_phase, log=self.log)
            _sync(self.dev)
            recs = list(recs or [])
            self.wfm_info = {"sweeps": int(self.ccfg.wfm_iters), "inputs": self.wfm_inputs,
                             "phase_mode": self.wfm_phase, "seconds": time.perf_counter() - t0,
                             "fidelity": recs[-1].get("fidelity") if recs else None, "records": _plain(recs)}
            self.system.set_quant_beta(self.beta(0))
        if self.gain_mode == "per_channel":
            if self.init_gain is not None:                # refinement: keep stage 1's learned relative gains
                self.gain_sign = self.init_gain["sign"].to(self.dev, self.rd)
                self.log_gain = nn.Parameter(self.init_gain["log_gain"].to(self.dev, self.rd).clone())
            else:
                self.init_gains()
        self.make_optimizer()
        self.evaluate_at(0)
        self.save_checkpoint()

    def restore(self, state: dict) -> None:
        self.system.load_state_dict(state["system"])
        if state.get("gain") is not None:
            self.gain_sign = state["gain"]["sign"].to(self.dev, self.rd)
            self.log_gain = nn.Parameter(state["gain"]["log_gain"].to(self.dev, self.rd))
        self.make_optimizer()
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        self.step = int(state["step"])
        self.history = list(state["history"])
        self.ema = state["ema"].to(self.dev, torch.float64)
        self.ema_n = int(state["ema_n"])
        self.elapsed_prev = float(state["elapsed"])
        self.train_prev = float(state.get("train_seconds", 0.0))
        self.wfm_info = state.get("wfm")
        self.pruned = bool(state.get("pruned", False))
        self.prune_info = state.get("prune_info")
        self.set_rng_state(state["rng"])
        self.resumed = True
        self.system.set_quant_beta(self.beta(max(0, self.step - 1)) if self.step > 0 else self.beta(0))
        self.log(f"compile: resumed from {self.ckpt} at step {self.step}/{self.steps}")

    # ---- training -------------------------------------------------------------------------------
    def batch(self) -> Tensor:
        B = int(self.ccfg.batch)
        if self.X_train is not None:
            idx = torch.randint(self.X_train.shape[0], (B,), generator=self.g_data)
            return self.X_train[idx.to(self.X_train.device)]
        return torch.randn(B, self.N, generator=self.g_data, dtype=self.rd).to(self.dev)

    def train_step(self, t: int) -> None:
        sysm = self.system
        sysm.set_quant_beta(self.beta(t))
        x = self.batch()
        draw = None
        if self.sample_draw is not None:
            draw = self.sample_draw(self.noise, sysm, self.g_noise, scale=float(self.ccfg.noise_train_scale))
        self.opt.zero_grad(set_to_none=True)
        y = sysm(sysm.lift(x), draw)
        tgt = x @ self.W.T
        tiny = torch.finfo(y.dtype).tiny
        den = (tgt * tgt).sum().clamp_min(tiny)
        if self.log_gain is not None:                       # learned relative channel gains
            y = y * (self.gain_sign * torch.exp(self.log_gain - self.log_gain.mean()))
        with torch.no_grad():                               # closed-form overall scale, envelope theorem
            s = (y * tgt).sum() / (y * y).sum().clamp_min(tiny)
        r = s * y - tgt
        loss = (r * r).sum() / den
        loss.backward()
        self.opt.step()
        self.sched.step()
        with torch.no_grad():
            self.ema.mul_(_EMA).add_(loss.detach().to(torch.float64), alpha=1.0 - _EMA)
        self.ema_n += 1

    def ema_value(self) -> Optional[float]:
        if self.ema_n == 0:
            return None
        return float(self.ema) / (1.0 - _EMA ** self.ema_n)

    def evaluate_at(self, step: int) -> dict:
        _sync(self.dev)
        t0 = time.perf_counter()
        m, C = _evaluate(self.system, self.W, self.X_eval, self.gain_mode, None, n_probe=int(self.ccfg.eval_samples),
                         probe_seed=self.eval_seed, eta_samples=self.eta_samples, chunk=int(self.ccfg.probe_chunk),
                         cont=self.eval_cont)
        _sync(self.dev)
        dt = time.perf_counter() - t0
        loss = self.ema_value()
        if loss is not None and not math.isfinite(loss):
            raise FloatingPointError(f"training loss is {loss} at step {step}")
        row = {"step": int(step), "loss": loss, "lr": float(self.opt.param_groups[0]["lr"]),
               "beta": self.beta(step), **{k: v for k, v in _scalar_row(m).items() if k not in ("gain",)},
               "seconds": self.elapsed(), "eval_seconds": dt, "gpu_mem": _gpu_peak_gb(self.dev)}
        if self.log_gain is not None:                       # dynamic range of the learned relative gains
            a = self.log_gain.detach().to(torch.float64)
            row["gain_range"] = float(torch.exp(a.max() - a.min()))
        self.history.append(row)
        self.last_eval = (int(step), m, C)
        cont = f" (cont {m['matrix_err_cont']:.4g}/{m['act_err_cont']:.4g})" if self.levels > 0 else ""
        self.log(f"eval step {step}/{self.steps}: loss {('%.4g' % loss) if loss is not None else '-'} "
                 f"lr {row['lr']:.3g} beta {row['beta']:.2f} | matrix_err {m['matrix_err']:.4g} "
                 f"act_err {m['act_err']:.4g}{cont} eta {m['eta']:.3g} | {row['seconds']:.1f} s")
        return m

    def check_prune(self, m: dict) -> None:
        e_q = float(m[self.metric_key])
        e_c = float(m.get(self.metric_key + "_cont", e_q))
        e = min(e_q, e_c)
        limit = float(self.ccfg.prune_factor) * float(self.baseline_err)
        self.prune_info = {"step": self.step, "metric": self.metric_key, "err": e_q, "err_cont": e_c,
                           "baseline_err": self.baseline_err, "limit": limit, "pruned": e > limit}
        if e > limit:
            self.pruned = True
            self.log(f"compile: auto-prune at step {self.step}: {self.metric_key} {e:.4g} > "
                     f"{self.ccfg.prune_factor:g} x baseline {self.baseline_err:.4g}; stopping")

    def train(self) -> None:
        """Steps ``self.step .. steps-1``; evaluates at multiples of ``eval_every`` (<= 0: only at the end), at the
        prune step and at the last step, so the loop always ends right after an evaluation. Training time
        excludes evaluations and checkpoint writes."""
        c = self.ccfg
        eval_every = int(c.eval_every)
        ckpt_every = int(c.checkpoint_every)
        t_seg = time.perf_counter()
        while self.step < self.steps and not self.pruned:
            self.train_step(self.step)
            self.step += 1
            s = self.step
            at_prune = self.prune_enabled and s == self.prune_step
            if (eval_every > 0 and s % eval_every == 0) or s == self.steps or at_prune:
                _sync(self.dev)
                self.train_session += time.perf_counter() - t_seg
                m = self.evaluate_at(s)
                if at_prune:
                    self.check_prune(m)
                t_seg = time.perf_counter()
            if ckpt_every > 0 and s % ckpt_every == 0 and s < self.steps and not self.pruned:
                _sync(self.dev)
                self.train_session += time.perf_counter() - t_seg
                self.save_checkpoint()
                t_seg = time.perf_counter()

    # ---- result ---------------------------------------------------------------------------------
    def eval_scale(self, m: dict) -> Any:
        s = m["act_scale"] if self.objective == "activation" else m["scale"]
        if isinstance(s, Tensor):
            return s.to(self.dev, self.rd)
        return float(s)

    def finish(self) -> CompileResult:
        if self.last_eval is None or self.last_eval[0] != self.step:
            self.evaluate_at(self.step)
        _, m, C = self.last_eval
        self.system.set_quant_beta(1.0 if self.levels > 0 else 0.0)
        scale = self.eval_scale(m)
        train_s = self.train_prev + self.train_session
        n_phase = _phase_numel(self.system)
        metrics = dict(_plain(m))
        metrics.update({
            "steps": self.steps, "steps_done": self.step, "pruned": self.pruned, "prune": _plain(self.prune_info),
            "compile_seconds": self.elapsed(), "train_seconds": train_s,
            "seconds_per_step": (train_s / self.step) if self.step > 0 else None,
            "gpu_peak_gb": _gpu_peak_gb(self.dev), "free_phases_per_weight": n_phase / float(self.M * self.N),
            "n_params": int(sum(p.numel() for p in _trainable(self.system))), "n_phase_params": n_phase,
            "n_gain_params": 0 if self.log_gain is None else int(self.log_gain.numel()),
            "init": self.ccfg.init, "objective": self.objective, "objective_metric": self.metric_key,
            "gain_mode": self.gain_mode, "arch": self.arch, "noise_train": self.sample_draw is not None,
            "levels": self.levels, "wfm": _plain(self.wfm_info), "resumed": self.resumed,
            "M": self.M, "N": self.N, "N_lift": int(self.W_target.shape[1]),
        })
        if self.log_gain is not None:
            a = self.log_gain.detach()
            metrics["learned_rel_gain"] = _plain(self.gain_sign * torch.exp(a - a.mean()))
            metrics["gain_init"], metrics["gain_lr_mult"] = self.gain_init, self.gain_lr_mult
        C = C.detach()
        W_opt = C.real.contiguous()
        final = {"metrics": metrics, "history": self.history, "pruned": self.pruned,
                 "scale": scale.detach().cpu() if isinstance(scale, Tensor) else scale,
                 "W_opt": W_opt.cpu(), "C_opt": C.cpu()}
        self.save_checkpoint(final=final)
        self.log(f"compile: done, {self.step} steps, {self.metric_key} {m[self.metric_key]:.4g} "
                 f"(matrix_err {m['matrix_err']:.4g}, act_err {m['act_err']:.4g}), eta {m['eta']:.3g}, "
                 f"{metrics['compile_seconds']:.1f} s{' [PRUNED]' if self.pruned else ''}")
        return CompileResult(system=self.system, W=self.W_in, W_target=self.W_target, scale=scale, metrics=metrics,
                             history=self.history, pruned=self.pruned, W_opt=W_opt, C_opt=C)

    def from_final(self, state: dict) -> CompileResult:
        self.system.load_state_dict(state["system"])
        self.system.set_quant_beta(1.0 if self.levels > 0 else 0.0)
        if state.get("gain") is not None:                 # learned relative gains (a refinement stage starts there)
            self.gain_sign = state["gain"]["sign"].to(self.dev, self.rd)
            self.log_gain = nn.Parameter(state["gain"]["log_gain"].to(self.dev, self.rd))
        f = state["final"]
        scale = f["scale"]
        if isinstance(scale, Tensor):
            scale = scale.to(self.dev, self.rd)
        self.log(f"compile: {self.ckpt} holds the finished compile ({f['metrics'].get('steps_done')} steps); "
                 f"returning it")
        return CompileResult(system=self.system, W=self.W_in, W_target=self.W_target, scale=scale,
                             metrics=dict(f["metrics"]), history=list(f["history"]), pruned=bool(f["pruned"]),
                             W_opt=f["W_opt"].to(self.dev), C_opt=f["C_opt"].to(self.dev))

    def run(self) -> CompileResult:
        state = self.load_checkpoint()
        self.build(prepare=state is None)
        if state is not None and state.get("final") is not None:
            return self.from_final(state)
        if state is not None:
            self.restore(state)
        else:
            self.log(f"compile: arch {self.arch}, M x N = {self.M} x {self.N}, objective {self.objective}, "
                     f"gain {self.gain_mode}, init {self.ccfg.init}, {self.steps} steps x batch {self.ccfg.batch}, "
                     f"levels {self.levels}, device {self.dev}, fppw "
                     f"{_phase_numel(self.system) / float(self.M * self.N):.3g}")
            self.fresh()
        self.train()
        return self.finish()


def compile_matrix(W: Tensor, optics: OpticsConfig, ccfg: CompileConfig, X_train: Optional[Tensor] = None,
                   X_eval: Optional[Tensor] = None, arch: str = "A", arch_params: Optional[dict] = None,
                   noise: Optional[NoiseConfig] = None, baseline_err: Optional[float] = None, device: Any = None,
                   run_dir: Optional[PathLike] = None, log: Optional[LogFn] = print, *, wfm_modes: int = 256,
                   wfm_inputs: str = "auto", wfm_phase: str = "common", eta_samples: int = 512,
                   gain_init: str = "equal", gain_lr_mult: float = 0.3) -> CompileResult:
    """Compile ``W`` (M, N) into the phase plates of an optical system (module docstring for the method).

    Args:
        W: target matrix (out, in), any device / float dtype.
        optics, ccfg: optics and training configuration (``owc.config``).
        X_train: (n, N) inputs for the activation objective (and ``wfm_inputs="activations"``).
        X_eval: (n, N) held-out activations for ``act_err`` (first ``ccfg.eval_samples`` rows); ``None`` ->
            Gaussian probes.
        arch, arch_params: architecture (``owc.archs.build_system``; built-in fallback for "A").
        noise: static noise models injected during training when ``ccfg.noise_train``.
        baseline_err: INT4-RTN error in the objective's metric, for auto-pruning.
        device: torch device (default ``owc.utils.get_device()``).
        run_dir: directory for ``ckpt.pt`` (checkpoint / resume); ``None`` disables checkpoints.
        log: callable for progress lines (``None``: silent).
        wfm_modes: WFM modes per sweep (random subset when there are more). wfm_inputs: ``"basis"`` (encoder
            basis functions: the Frobenius fit), ``"activations"`` (lifted rows of ``X_train``: the activation-
            weighted fit) or ``"auto"`` (activations for the activation objective when ``X_train`` is given,
            else basis; measured: step-0 act_err 0.32-0.47 vs 0.67-0.84 with basis inputs on strongly
            anisotropic activations, equal on isotropic ones).
        wfm_phase: ``"common"`` (homodyne-consistent, default) or ``"per_mode"`` (classic MPLC), see
            ``wavefront_matching``.
        eta_samples: evaluation inputs used for the efficiencies.
        gain_init, gain_lr_mult: per-channel gains only: initial relative gains (``"equal"`` or
            ``"closed_form"``) and their learning rate relative to the phases (module docstring).
    """
    logger: LogFn = log if log is not None else (lambda *a, **k: None)
    run = _CompileRun(W, optics, ccfg, X_train, X_eval, arch, arch_params, noise, baseline_err, device, run_dir,
                      logger, wfm_modes, wfm_inputs, wfm_phase, eta_samples, gain_init, gain_lr_mult)
    res = run.run()
    k = int(getattr(ccfg, "refine_oversample", 0) or 0)
    n_ref = int(getattr(ccfg, "refine_steps", 0) or 0)
    if k <= 0 or n_ref <= 0:
        return res
    if k == int(optics.oversample):
        logger(f"compile: refine_oversample = optics.oversample = {k}; no refinement stage")
        return res
    if res.pruned:
        logger("compile: pruned; the grid refinement stage is skipped")
        return res
    if any(bool(getattr(m, "grid_dependent_optics", False)) for m in res.system.modules()):
        logger("compile: grid refinement skipped: this architecture's optics depend on the field grid (arch D: "
               "lens focal length n dx^2 / lambda), so another oversample would be another device")
        return res
    return _refine(run, res, W, optics, ccfg, X_train, X_eval, arch, arch_params, noise, device, run_dir, logger,
                   wfm_modes, wfm_inputs, wfm_phase, eta_samples, gain_init, gain_lr_mult)


class _Prefixed:
    """Log wrapper that prefixes every message."""

    def __init__(self, log: LogFn, prefix: str):
        self.log, self.prefix = log, prefix

    def __call__(self, *args: Any, **kw: Any) -> Any:
        return self.log(self.prefix + " ".join(str(a) for a in args), **kw)


_STAGE1_KEYS = ("matrix_err", "act_err", "matrix_err_cont", "act_err_cont", "eta", "eta_signal", "eta_plane",
                "imag_frac", "scale", "act_scale", "steps_done", "compile_seconds", "train_seconds",
                "seconds_per_step", "gpu_peak_gb", "quant_penalty", "quant_penalty_act")


def _refine(stage1: "_CompileRun", res1: CompileResult, W: Tensor, optics: OpticsConfig, ccfg: CompileConfig,
            X_train: Optional[Tensor], X_eval: Optional[Tensor], arch: str, arch_params: Optional[dict],
            noise: Optional[NoiseConfig], device: Any, run_dir: Optional[PathLike], log: LogFn, wfm_modes: int,
            wfm_inputs: str, wfm_phase: str, eta_samples: int, gain_init: str,
            gain_lr_mult: float) -> CompileResult:
    """Grid refinement stage (module docstring): fine-tune the stage-1 plates on the ``refine_oversample`` grid.

    The stage-2 problem is the same compile with ``optics.oversample = refine_oversample``, ``refine_steps`` steps
    of quantised training (``beta = 1`` throughout, straight-through gradients on the latent phases), learning
    rate ``lr * refine_lr_frac`` with a short warm-up (10 % of the stage) and the usual cosine decay, batch
    ``refine_batch`` (0: ``batch``), no pruning, no WFM, no ``prepare`` hook; it starts from stage 1's system state
    (phases and any other trainable tensors) and learned relative gains. Its checkpoint lives in
    ``run_dir/refine/ckpt.pt`` (stage 1 keeps ``run_dir/ckpt.pt``), so a resumed or repeated call recomputes
    nothing that is finished. The returned result is stage 2's (system on the fine grid, metrics and C_opt
    evaluated there) with stage 1's numbers in ``metrics["stage1"]`` and the transfer error of the unrefined
    plates on the fine grid in ``metrics["refine"]["transfer_*"]`` (stage 2's step-0 evaluation); the history
    concatenates both stages (``stage`` / ``oversample`` columns, stage-2 steps offset by stage 1's).
    """
    k = int(ccfg.refine_oversample)
    n = int(ccfg.refine_steps)
    optics2 = dataclasses.replace(optics, oversample=k)
    ccfg2 = dataclasses.replace(
        ccfg, steps=n, batch=int(ccfg.refine_batch) or int(ccfg.batch), lr=float(ccfg.lr) * float(ccfg.refine_lr_frac),
        warmup_steps=min(int(ccfg.warmup_steps), max(1, n // 10)), anneal_start=0.0, anneal_end=0.0, init="zeros",
        prune=False, eval_every=0, refine_oversample=0, refine_steps=0)
    state = {key: v.detach().to("cpu").clone() for key, v in res1.system.state_dict().items()}
    gain = None
    if stage1.log_gain is not None and stage1.gain_sign is not None:
        gain = {"log_gain": stage1.log_gain.detach().to("cpu").clone(),
                "sign": stage1.gain_sign.detach().to("cpu").clone()}
    rdir = Path(run_dir) / "refine" if run_dir is not None else None
    log(f"compile: grid refinement: {n} steps on the oversample-{k} grid (n = {optics2.n}, stage 1 had "
        f"{int(optics.oversample)}), lr {ccfg2.lr:.3g}, batch {ccfg2.batch}")
    # free stage 1's cached transfer functions before the larger grid allocates its own
    for st in _stacks(res1.system):
        prop = getattr(st, "prop", None)
        if prop is not None and hasattr(prop, "clear_cache"):
            prop.clear_cache()
    run2 = _CompileRun(W, optics2, ccfg2, X_train, X_eval, arch, arch_params, noise, None, device, rdir,
                       _Prefixed(log, f"[refine os={k}] "), wfm_modes, wfm_inputs, wfm_phase, eta_samples, gain_init,
                       gain_lr_mult, init_state=state, init_gain=gain)
    res2 = run2.run()

    m1, m2 = res1.metrics, res2.metrics
    steps1 = int(m1.get("steps_done") or ccfg.steps)
    hist = [dict(r, stage="main", oversample=int(optics.oversample)) for r in res1.history]
    hist += [dict(r, step=int(r["step"]) + steps1, stage="refine", oversample=k) for r in res2.history]
    first = res2.history[0] if res2.history else {}
    metrics = dict(m2)
    metrics["stage1"] = {key: m1.get(key) for key in _STAGE1_KEYS}
    metrics["stage1"]["oversample"] = int(optics.oversample)
    metrics["refine"] = {"oversample": k, "steps": n, "lr": ccfg2.lr, "batch": ccfg2.batch,
                         "transfer_matrix_err": first.get("matrix_err"), "transfer_act_err": first.get("act_err"),
                         "compile_seconds": m2.get("compile_seconds"), "train_seconds": m2.get("train_seconds"),
                         "seconds_per_step": m2.get("seconds_per_step"), "gpu_peak_gb": m2.get("gpu_peak_gb")}
    metrics["oversample_final"] = k
    metrics["steps"] = int(ccfg.steps) + n
    metrics["steps_done"] = steps1 + int(m2.get("steps_done") or 0)
    for key in ("compile_seconds", "train_seconds"):
        metrics[key] = float(m1.get(key) or 0.0) + float(m2.get(key) or 0.0)
    peaks = [v for v in (m1.get("gpu_peak_gb"), m2.get("gpu_peak_gb")) if v is not None]
    metrics["gpu_peak_gb"] = max(peaks) if peaks else None
    for key in ("init", "wfm", "prune", "objective", "objective_metric"):
        metrics[key] = m1.get(key)
    metrics["pruned"] = False
    def _f(v: Any) -> str:
        return "n/a" if v is None else f"{float(v):.4g}"

    log(f"compile: refinement done: {stage1.metric_key} {_f(m1.get(stage1.metric_key))} (oversample "
        f"{int(optics.oversample)}) -> {_f(first.get(stage1.metric_key))} (same plates, oversample {k}) -> "
        f"{_f(m2.get(stage1.metric_key))} after {n} refinement steps")
    return CompileResult(system=res2.system, W=W, W_target=res2.W_target, scale=res2.scale, metrics=metrics,
                         history=hist, pruned=False, W_opt=res2.W_opt, C_opt=res2.C_opt)
