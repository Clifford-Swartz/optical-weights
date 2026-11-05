"""Architecture registry (plan section 4): A multi-plate, B SVD split, C low-rank + residual, D Fourier.

``build_system(arch, optics, M, N, W=None, arch_params=None, device=None, generator=None, init="random",
init_scale=1.0)`` returns an ``nn.Module`` implementing the OpticalSystem protocol of DESIGN.md section 3
(``lift, target_lift, forward(z, draw, return_complex), field_out, effective_matrix, efficiency,
phase_parameters, set_quant_beta, set_grad_checkpoint, quantized_levels, describe, plate_stacks``), so the
compiler, the noise Monte Carlo and the runner treat every architecture alike:

* ``"A"`` -> ``owc.system.OpticalSystem`` (K free phase plates; ``arch_params``: none).
* ``"B"`` -> ``owc.archs.svd.SVDSystem`` (needs W: its SVD sets the Sigma mask; ``arch_params``: ``rank, K1, K2,
  gaps1_rel, gaps2_rel, prefit, prefit_steps, prefit_lr, prefit_batch, prefit_weighted, prefit_field,
  align_phase``). It has the optional hook ``system.prepare(W_target, X_train, ccfg, log)`` (block pre-fit),
  which the compiler calls before its end-to-end loop.
* ``"C"`` -> the inner optical system of architecture C, ``build_system(inner_arch, ...)`` for the rank-r part
  W_r of W (``arch_params``: ``rank, inner_arch, inner_arch_params`` plus flat inner keys; the residual keys
  ``residual_bits, residual_method, residual_mode, act_aware, group_size, gptq_damp`` are accepted and
  ignored here). The low-rank split, the digital residual and the hybrid metrics live in
  ``owc.archs.lowrank.compile_lowrank``, the entry point for architecture C (the runner calls it).
* ``"D"`` -> ``owc.archs.fourier.FourierSystem`` (lenses as centred unitary DFTs around K Fourier-plane
  masks; ``arch_params``: ``K``).

Architecture names are case-insensitive and accept aliases (``"svd"``, ``"lowrank"``, ``"fourier"``, ...).
Unknown ``arch_params`` keys raise ValueError (a typo must not silently fall back to a default).
``M`` is the number of outputs (rows of W) and ``N`` the number of inputs, as in W (M, N); note that
``OpticalSystem`` itself takes ``(cfg, N, M)``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from ..config import OpticsConfig
from . import fourier, lowrank, multiplate, svd
from .fourier import FourierSystem, centred_dft, dft_matrix, dft_segment
from .lowrank import LowRankResidualSystem, compile_lowrank, lowrank_split, quantize_residual
from .multiplate import (ARCH_ALIASES, ARCHS, PROTOCOL_ATTRS, PROTOCOL_METHODS, ArchBase, build_multiplate,
                         canonical_arch, missing_protocol)
from .svd import SVDSystem

__all__ = [
    "ARCHS",
    "ARCH_ALIASES",
    "ARCH_PARAM_KEYS",
    "PROTOCOL_METHODS",
    "PROTOCOL_ATTRS",
    "canonical_arch",
    "missing_protocol",
    "build_system",
    "ArchBase",
    "SVDSystem",
    "FourierSystem",
    "LowRankResidualSystem",
    "compile_lowrank",
    "lowrank_split",
    "quantize_residual",
    "centred_dft",
    "dft_segment",
    "dft_matrix",
]

#: ``arch_params`` keys accepted per architecture (C also accepts its inner architecture's keys).
ARCH_PARAM_KEYS: Dict[str, frozenset] = {
    "A": multiplate.PARAM_KEYS,
    "B": svd.PARAM_KEYS,
    "C": lowrank.PARAM_KEYS,
    "D": fourier.PARAM_KEYS,
}


def _check_keys(arch: str, params: Dict[str, Any], extra: frozenset = frozenset()) -> None:
    allowed = ARCH_PARAM_KEYS[arch] | extra
    bad = sorted(k for k in params if k not in allowed)
    if bad:
        raise ValueError(f"unknown arch_params {bad} for architecture {arch}; accepted: {sorted(allowed)}")


def build_system(arch: str, optics: OpticsConfig, M: int, N: int, W: Any = None,
                 arch_params: Optional[Dict[str, Any]] = None, device: Any = None,
                 generator: Optional[torch.Generator] = None, init: str = "random",
                 init_scale: float = 1.0) -> nn.Module:
    """Build the optical system of architecture ``arch`` for an (M x N) target (see module docstring).

    ``W`` (M, N), or already lifted (M, N_lift), is required for B (and for C with inner B); ``generator``
    seeds the random phase initialisation (stacks are initialised in order, so builds are deterministic).
    """
    a = canonical_arch(arch)
    params = dict(arch_params or {})
    M, N = int(M), int(N)
    if a == "A":
        _check_keys(a, params)
        return build_multiplate(optics, M, N, device=device, generator=generator, init=init,
                                init_scale=init_scale)
    if a == "B":
        _check_keys(a, params)
        du = float(optics.d_unit)
        g1 = params.get("gaps1_rel")
        g2 = params.get("gaps2_rel")
        return SVDSystem(
            optics, N, M, W, rank=params.get("rank"), K1=params.get("K1"), K2=params.get("K2"),
            gaps1=None if g1 is None else [float(v) * du for v in g1],
            gaps2=None if g2 is None else [float(v) * du for v in g2],
            device=device, generator=generator, init=init, init_scale=init_scale,
            prefit=params.get("prefit"), prefit_steps=params.get("prefit_steps"),
            prefit_lr=params.get("prefit_lr"), prefit_batch=params.get("prefit_batch"),
            prefit_weighted=bool(params.get("prefit_weighted", True)),
            prefit_field=bool(params.get("prefit_field", True)),
            align_phase=bool(params.get("align_phase", True)))
    if a == "D":
        _check_keys(a, params)
        return FourierSystem(optics, N, M, device=device, generator=generator, init=init, init_scale=init_scale,
                             K=params.get("K"))
    # a == "C": the inner optical system for W_r
    inner = canonical_arch(params.get("inner_arch", "A"))
    if inner == "C":
        raise ValueError("inner_arch of architecture C cannot be C")
    inner_keys = lowrank.inner_param_keys(inner)
    _check_keys(a, params, extra=inner_keys)
    inner_params = dict(params.get("inner_arch_params") or {})
    inner_params.update({k: v for k, v in params.items() if k in inner_keys and k not in lowrank.PARAM_KEYS})
    rank = params.get("rank")
    W_inner = W
    if W is not None and rank is not None:
        Wt = torch.as_tensor(W).detach()
        if Wt.dim() == 2 and Wt.shape[1] == N:            # logical W: plain SVD split (no activations here)
            W_inner = lowrank_split(Wt, int(rank)).W_r.to(Wt.dtype if Wt.is_floating_point() else torch.float64)
    if inner == "B" and rank is not None:
        inner_params.setdefault("rank", max(1, min(int(rank), min(M, N))))
    return build_system(inner, optics, M, N, W=W_inner, arch_params=inner_params, device=device,
                        generator=generator, init=init, init_scale=init_scale)
