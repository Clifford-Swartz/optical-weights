"""Architecture C: optical low-rank part + digital quantised residual (plan section 4, option C).

Split
-----
::

    W = W_r + R,        W_r: rank-r part (optical),        R = W - W_r (digital, quantised to R_q)
    y = s * Re(C_opt lift(x)) + R_q x                     (hybrid output)

* Plain split (default): ``W_r = U_r Sigma_r V_r^T``, the truncated SVD (Eckart-Young: the best rank-r
  approximation in the Frobenius norm, i.e. for the matrix objective).
* Activation-aware split (``act_aware=True``, uses X_train): minimises
  ``E_x ||(W - W_r) x||^2 = ||(W - W_r) Sigma_x^{1/2}||_F^2`` over rank-r W_r, with
  ``Sigma_x = X^T X / n`` (``owc.baselines.hessian``). Eckart-Young applied to ``A = W Sigma_x^{1/2}``
  gives ``W_r = U_r U_r^T W``, where ``U_r`` holds the top-r left singular vectors of A. That
  ``W_r Sigma_x^{1/2} = U_r U_r^T A = [A]_r``, the best rank-r approximation of A. When Sigma_x is
  singular, ``U_r U_r^T W`` still attains the minimum, because the component of W in ``null(Sigma_x)``
  does not enter the objective.

The optical part is compiled on W_r with ``owc.compile.compile_matrix(arch=inner_arch)``: architecture A
by default, or B / D. Inner architecture B gets ``rank = r`` (r Sigma spots). The residual is quantised
digitally to ``residual_bits`` with INT-b RTN g128 (``residual_method="rtn"``, ``owc.baselines.quantize_rtn``)
or GPTQ (``"gptq"``, Hessian ``X_train^T X_train / n``). GPTQ with an identity Hessian (no activations
available) equals RTN. ``residual_bits <= 0`` drops the residual. Quantisation runs in W's dtype on W's
device, like the baseline table, so rank 0 reproduces ``quantize_rtn(W)`` bit for bit.
``residual_mode="feedback"`` (extension) quantises ``R = W - s W_opt_signed`` instead, the residual of the
*compiled* optics, so the digital path also cancels the optical part's nominal error. For pair encoding
only the odd part ``W_opt_signed = (W_A - W_B) / 2`` acts linearly on x and can be corrected; the even part
``(W_A + W_B) / 2`` multiplies ``|x|`` and remains.

Gains
-----
The digital path has gain 1 (it is exact). The optical path's detector gain s (scalar, or per output for
``CompileConfig.gain == "per_channel"``) is the closed-form least-squares optimum of the *hybrid* error,
``s = <P, T - D> / <P, P>`` with ``P`` the optical output, ``D`` the digital output and ``T`` the target. The
deployed gain (``optical_scale``) is fitted on the training objective (X_train for the activation
objective, else the matrix). Each reported error refits s for its own metric, the convention of
``owc.metrics`` (``fit_scale=True``). With no optical part (rank 0) nothing is fitted, so the hybrid error is
exactly the INT-b error of W.

Metrics (relative, not squared, float64; matrix metrics on the lifted matrices, where every ratio equals
its unlifted value because ``||[A, -A]|| = sqrt(2) ||A||``)
---------------------------------------------------------------------------------------------------
* ``matrix_err = min_s ||s W_opt + lift(R_q) - lift(W)||_F / ||lift(W)||_F`` (the hybrid), and
  ``act_err = min_s ||s Z W_opt^T + X R_q^T - X W^T||_F / ||X W^T||_F`` on X_eval (``Z = lift(X_eval)``).
* Optical-only: ``optical_matrix_err`` / ``optical_act_err`` (the optical part alone vs W) and
  ``optical_fit_matrix_err`` / ``optical_fit_act_err`` (vs its own target W_r: the compile's quality).
* Residual-only: ``residual_matrix_err`` / ``residual_act_err`` (the digital part alone vs W, i.e. the
  INT-b error of W at rank 0).
* Contributions on a common scale: ``contrib_optical_matrix = ||s W_opt - lift(W_r)|| / ||lift(W)||`` and
  ``contrib_residual_matrix = ||R_q - R|| / ||W||``. In lowrank mode
  ``matrix_err^2 ~ contrib_optical^2 + contrib_residual^2`` when the two errors are uncorrelated. In
  feedback mode the optical contribution is what the residual cancels. ``*_act`` versions use X_eval.
* ``residual_quant_err = ||R_q - R|| / ||R||``, ``residual_rel_norm = ||R|| / ||W||``, ``lowrank_energy``
  (``||W_r||^2 / ||W||^2``, activation-weighted for the act-aware split).
* Pair encoding only (``owc.compile.evaluate``'s diagnostics, at the matrix gain s, with ``s W_opt = [A, B]``):
  ``matrix_err_signed = ||s (A - B)/2 + R_q - W|| / ||W||``, the error of the part that acts linearly on x
  (the "s W_opt_signed + R_q" of the hybrid), and ``common_mode = ||s (A + B)/2|| / ||W||`` (multiplies |x|).
* Digital cost:
  - ``digital_bits_per_weight``: storage including the g128 scale/zero metadata
    (``owc.baselines.storage_bits_per_weight``; 0 without a residual).
  - ``digital_cost_frac = digital_bits_per_weight / 16``: the share of an fp16 dense layer's weight bits
    that stays digital.
  - ``digital_cost_frac_int4``: the same relative to INT4 g128.
  - ``digital_macs_frac``: 1 when a residual is applied. The residual is dense, so every weight still costs
    one low-precision digital MAC; only its precision drops.
* ``rank``, ``rank_frac = r / min(M, N)``, ``residual_bits``, ``residual_method``, ``residual_mode``,
  ``inner_arch``, ``optical_gain`` (deployed g), ``scale`` (deployed output scale sigma, see below); ``eta``,
  ``eta_signal``, ``eta_plane``, ``imag_frac`` of the optical part (from the inner compile, else measured);
  ``optical``: the inner compile's own metrics.

Result
------
``compile_lowrank`` returns a ``CompileResult`` (``owc.compile``; a field-compatible local dataclass if that
module is unavailable) whose ``system`` is a ``LowRankResidualSystem``: the protocol of DESIGN.md section 3
around the inner optical system. Like every other architecture it returns outputs in optical units, with
the deployed scale ``sigma = g`` (1 for outputs whose optical gain is zero, e.g. rank 0):
``c = (g / sigma) C_inner z + lift(R_q) z / sigma`` and physical output ``y = sigma Re(c) = g Re(C_inner z) + R_q x``.
So ``C_opt`` / ``W_opt`` (``C_inner + lift(R_q) / g``) describe the whole hybrid and ``scale = sigma``
(``y = scale * W_opt z`` as for A, B, D), and a Monte Carlo that computes efficiencies from C stays in
optical units. Device draws reach the optical part only; the digital residual is exact. Downstream
calibration that refits one gain on the hybrid output (e.g. the Monte Carlo "scale" recalibration) also
rescales the digital part, which differs from refitting the optical gain alone at second order in the error.
Detector-noise models that treat the whole output as optical also put noise on the digital part.
``history`` holds the inner compile's rows with its error columns renamed ``optical_fit_*``, followed by one
``stage: "hybrid"`` row with the final hybrid errors.

``build_system("C", ...)`` (registry) returns only the inner optical system for W_r. The split and the
residual exist only in ``compile_lowrank``, so ``compile_matrix(arch="C")`` would fit the inner system to the
whole W.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from .. import metrics as _metrics
from ..baselines import hessian, quantize_gptq, quantize_rtn, storage_bits_per_weight
from ..config import CompileConfig, OpticsConfig
from ..system import DeviceDraw, PlateStack
from ..utils import complex_dtype, real_dtype
from . import fourier as _fourier
from . import multiplate as _multiplate
from . import svd as _svd
from .multiplate import canonical_arch

__all__ = [
    "PARAM_KEYS",
    "RESIDUAL_METHODS",
    "RESIDUAL_MODES",
    "inner_param_keys",
    "lift_fns",
    "LowRankSplit",
    "lowrank_split",
    "quantize_residual",
    "signed_part",
    "hybrid_metrics",
    "fit_optical_gain",
    "output_scale",
    "LowRankResidualSystem",
    "LowRankResult",
    "compile_lowrank",
]

#: ``arch_params`` keys of architecture C (flat inner-architecture keys such as K1/K2 are also accepted).
PARAM_KEYS = frozenset({"rank", "residual_bits", "inner_arch", "residual_method", "residual_mode", "act_aware",
                        "group_size", "gptq_damp", "inner_arch_params"})
RESIDUAL_METHODS = ("rtn", "gptq")
RESIDUAL_MODES = ("lowrank", "feedback")

Gain = Union[float, Tensor]


def inner_param_keys(inner_arch: str) -> frozenset:
    """``arch_params`` keys of an inner architecture (A, B or D)."""
    a = canonical_arch(inner_arch)
    keys = {"A": _multiplate.PARAM_KEYS, "B": _svd.PARAM_KEYS, "D": _fourier.PARAM_KEYS}
    if a not in keys:
        raise ValueError(f"inner_arch must be A, B or D, got {inner_arch!r}")
    return keys[a]


def _identity(t: Tensor) -> Tensor:
    return t


def _lift_pair(x: Tensor) -> Tensor:
    return torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)


def _target_lift_pair(W: Tensor) -> Tensor:
    return torch.cat([W, -W], dim=-1)


def lift_fns(encoding: str, N: int) -> Tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
    """``(lift, target_lift)`` of DESIGN.md section 1 without building an Encoder: identity for "signed";
    ``x -> [relu(x), relu(-x)]`` and ``W -> [W, -W]`` for "pair". Module-level functions (picklable, so
    systems holding them can be saved with ``torch.save``)."""
    if encoding == "signed":
        return _identity, _identity
    if encoding == "pair":
        return _lift_pair, _target_lift_pair
    raise ValueError(f"unknown encoding {encoding!r}")


def signed_part(W_lift: Tensor, N: int, encoding: str) -> Tensor:
    """The part of a lifted matrix that acts linearly on x: ``W_lift`` (signed) or ``(W_A - W_B) / 2`` (pair).

    For pair encoding ``W_A relu(x) + W_B relu(-x) = (W_A - W_B)/2 x + (W_A + W_B)/2 |x|``."""
    if encoding == "signed":
        return W_lift
    return 0.5 * (W_lift[..., :N] - W_lift[..., N:])


# ------------------------------------------------------------------------------------------------
# split and residual
# ------------------------------------------------------------------------------------------------

@dataclass
class LowRankSplit:
    """``W = W_r + R`` (float64, CPU). ``U_r`` (M, r): orthonormal basis of the optical output subspace."""

    W_r: Tensor
    R: Tensor
    U_r: Tensor
    rank: int
    act_aware: bool
    energy: float              # ||W_r||^2 / ||W||^2 (activation-weighted when act_aware)


def _sqrtm_psd(S: Tensor) -> Tensor:
    """Symmetric square root of a PSD matrix (eigendecomposition, negative eigenvalues clamped to 0)."""
    evals, Q = torch.linalg.eigh(0.5 * (S + S.T))
    return (Q * evals.clamp_min(0.0).sqrt()[None, :]) @ Q.T


def lowrank_split(W: Tensor, rank: int, X: Optional[Tensor] = None) -> LowRankSplit:
    """Rank-r split of W (M, N): truncated SVD, or the activation-aware optimum when ``X`` (n, N) is given
    (module docstring). ``rank`` is clamped to [0, min(M, N)]."""
    Wd = torch.as_tensor(W).detach().to("cpu", torch.float64)
    if Wd.dim() != 2:
        raise ValueError(f"W must be 2-D, got {tuple(Wd.shape)}")
    M, N = Wd.shape
    r = max(0, min(int(rank), min(M, N)))
    w2 = float((Wd * Wd).sum())
    if r == 0:
        Z = torch.zeros_like(Wd)
        return LowRankSplit(Z, Wd.clone(), Wd.new_zeros(M, 0), 0, X is not None, 0.0)
    if X is None:
        U, S, Vh = torch.linalg.svd(Wd, full_matrices=False)
        W_r = (U[:, :r] * S[:r][None, :]) @ Vh[:r]
        energy = float((S[:r] ** 2).sum()) / w2 if w2 > 0 else 0.0
        return LowRankSplit(W_r, Wd - W_r, U[:, :r].contiguous(), r, False, energy)
    Sx = hessian(torch.as_tensor(X)).to("cpu", torch.float64)
    if Sx.shape != (N, N):
        raise ValueError(f"X must have N={N} columns, got Hessian {tuple(Sx.shape)}")
    Sh = _sqrtm_psd(Sx)
    A = Wd @ Sh
    U, S, _ = torch.linalg.svd(A, full_matrices=False)
    U_r = U[:, :r].contiguous()
    W_r = U_r @ (U_r.T @ Wd)
    a2 = float((A * A).sum())
    energy = float(((W_r @ Sh) ** 2).sum()) / a2 if a2 > 0 else 0.0
    return LowRankSplit(W_r, Wd - W_r, U_r, r, True, energy)


def quantize_residual(R: Tensor, bits: Optional[int], method: str = "rtn", X: Optional[Tensor] = None,
                      group_size: int = 128, damp: float = 0.01) -> Tensor:
    """INT-``bits`` quantisation of the residual (R's dtype and device): RTN g128, or GPTQ with
    ``H = hessian(X)`` (identity without X, which equals RTN). ``bits`` None or <= 0 -> zeros (no residual)."""
    if method not in RESIDUAL_METHODS:
        raise ValueError(f"unknown residual_method {method!r}; expected one of {RESIDUAL_METHODS}")
    if bits is None or int(bits) <= 0:
        return torch.zeros_like(R)
    bits = int(bits)
    if method == "rtn":
        return quantize_rtn(R, bits, group_size=group_size)
    if X is not None:
        H = hessian(torch.as_tensor(X).to(R.device))
    else:
        H = torch.eye(R.shape[1], dtype=torch.float64, device=R.device)
    return quantize_gptq(R, H.to(R.device), bits, group_size=group_size, damp=damp)


# ------------------------------------------------------------------------------------------------
# hybrid error maths
# ------------------------------------------------------------------------------------------------

def _f64(t: Tensor) -> Tensor:
    t = torch.as_tensor(t).detach()
    if t.is_complex():
        t = t.real
    return t.to("cpu", torch.float64)


def _terms(W: Tensor, W_r: Tensor, R: Tensor, R_q: Tensor, W_opt: Optional[Tensor], encoding: str,
           X: Optional[Tensor]) -> Dict[str, Optional[Tensor]]:
    """Outputs as columns, (batch, M) float64: optical ``P``, digital ``D``, target ``T``, low-rank target
    ``Tr`` and exact-residual output ``Rt``. Matrix metric: rows of the lifted matrices (batch = N_lift);
    activation metric: ``Z W_opt^T``, ``X R_q^T`` etc. over the samples of X."""
    N = W.shape[1]
    lift, tlift = lift_fns(encoding, N)
    if X is None:
        P = None if W_opt is None else _f64(W_opt).T
        return {"P": P, "D": tlift(R_q).T, "T": tlift(W).T, "Tr": tlift(W_r).T, "Rt": tlift(R).T}
    Xd = _f64(X).reshape(-1, N)
    P = None if W_opt is None else lift(Xd) @ _f64(W_opt).T
    return {"P": P, "D": Xd @ R_q.T, "T": Xd @ W.T, "Tr": Xd @ W_r.T, "Rt": Xd @ R.T}


def _gain(P: Tensor, T: Tensor, per_channel: bool) -> Gain:
    """Least-squares gain argmin_s ||s P - T|| (global float, or per output column (M,) float64)."""
    if per_channel:
        return _metrics.per_channel_scale(P, T)
    return _metrics.optimal_scale(P, T)


def _norm(t: Tensor) -> float:
    return float(torch.linalg.norm(t))


def _ratio(num: float, den: float) -> Optional[float]:
    return num / den if den > 0 else None


def hybrid_errors(W: Tensor, W_r: Tensor, R: Tensor, R_q: Tensor, W_opt: Optional[Tensor], encoding: str,
                  X: Optional[Tensor] = None, per_channel: bool = False) -> Dict[str, Any]:
    """Hybrid, optical-only, residual-only errors and contributions for one metric (matrix if X is None)."""
    W, W_r, R, R_q = (_f64(t) for t in (W, W_r, R, R_q))
    t = _terms(W, W_r, R, R_q, W_opt, encoding, X)
    P, D, T, Tr, Rt = t["P"], t["D"], t["T"], t["Tr"], t["Rt"]
    nT = _norm(T)
    out: Dict[str, Any] = {}
    if P is None or _norm(P) == 0.0:
        s: Gain = 0.0
        hyb = D - T
        out.update(optical_err=None, optical_fit_err=None, contrib_optical=_ratio(_norm(Tr), nT))
    else:
        s = _gain(P, T - D, per_channel)
        hyb = P * s + D - T
        s_o = _gain(P, T, per_channel)
        s_f = _gain(P, Tr, per_channel)
        out.update(optical_err=_ratio(_norm(P * s_o - T), nT),
                   optical_fit_err=_ratio(_norm(P * s_f - Tr), _norm(Tr)),
                   contrib_optical=_ratio(_norm(P * s - Tr), nT))
    out.update(err=_ratio(_norm(hyb), nT), scale=s, residual_err=_ratio(_norm(D - T), nT),
               contrib_residual=_ratio(_norm(D - Rt), nT), residual_quant_err=_ratio(_norm(D - Rt), _norm(Rt)))
    return out


def hybrid_metrics(W: Tensor, W_r: Tensor, R: Tensor, R_q: Tensor, W_opt: Optional[Tensor], encoding: str,
                   X_eval: Optional[Tensor] = None, per_channel: bool = False) -> Dict[str, Any]:
    """The metric dict of the module docstring (matrix metric always, activation metric when X_eval)."""
    m = hybrid_errors(W, W_r, R, R_q, W_opt, encoding, None, per_channel)
    out: Dict[str, Any] = {
        "matrix_err": m["err"], "matrix_scale": m["scale"],
        "optical_matrix_err": m["optical_err"], "optical_fit_matrix_err": m["optical_fit_err"],
        "residual_matrix_err": m["residual_err"],
        "contrib_optical_matrix": m["contrib_optical"], "contrib_residual_matrix": m["contrib_residual"],
        "residual_quant_err": m["residual_quant_err"],
    }
    if X_eval is not None:
        a = hybrid_errors(W, W_r, R, R_q, W_opt, encoding, X_eval, per_channel)
        out.update({
            "act_err": a["err"], "act_scale": a["scale"],
            "optical_act_err": a["optical_err"], "optical_fit_act_err": a["optical_fit_err"],
            "residual_act_err": a["residual_err"],
            "contrib_optical_act": a["contrib_optical"], "contrib_residual_act": a["contrib_residual"],
            "residual_quant_act_err": a["residual_quant_err"],
        })
    else:
        out["act_err"] = None
    Wd, Rd = _f64(W), _f64(R)
    out["residual_rel_norm"] = _ratio(_norm(Rd), _norm(Wd))
    if encoding == "pair":
        # owc.compile.evaluate's pair diagnostics for the hybrid at the matrix gain s: the part that acts
        # linearly on x, s (A - B)/2 + R_q (the residual's lift [R_q, -R_q] is purely signed), and the
        # common mode s (A + B)/2, which multiplies |x|
        N = Wd.shape[1]
        s = m["scale"]
        if W_opt is None or (not isinstance(s, Tensor) and s == 0.0):
            A = B = torch.zeros_like(Wd)
        else:
            Wo = _f64(W_opt)
            g = s[:, None] if isinstance(s, Tensor) else s
            A, B = g * Wo[:, :N], g * Wo[:, N:]
        nW = _norm(Wd)
        out["matrix_err_signed"] = _ratio(_norm(0.5 * (A - B) + _f64(R_q) - Wd), nW)
        out["common_mode"] = _ratio(_norm(0.5 * (A + B)), nW)
    return out


def fit_optical_gain(W: Tensor, R_q: Tensor, W_opt: Optional[Tensor], encoding: str, X: Optional[Tensor] = None,
                     per_channel: bool = False) -> Gain:
    """Deployed optical detector gain: argmin_s of the hybrid error ``||s P + D - T||`` (matrix if X is None)."""
    if W_opt is None:
        return 0.0
    W, R_q = _f64(W), _f64(R_q)
    t = _terms(W, W, R_q, R_q, W_opt, encoding, X)
    return _gain(t["P"], t["T"] - t["D"], per_channel)


# ------------------------------------------------------------------------------------------------
# hybrid system (protocol wrapper)
# ------------------------------------------------------------------------------------------------

def output_scale(gain: Gain) -> Gain:
    """Output unit of the hybrid system: the optical gain itself, or 1 where it is zero (scalar or per output).

    With ``sigma = gain`` the system's outputs are in the optical units of the inner system (as for A, B, D);
    a zero gain (optics switched off for that output) keeps that output in weight units so that the digital
    part stays representable."""
    if isinstance(gain, Tensor) and gain.dim() == 1:
        g = gain.detach().to(torch.float64)
        return torch.where(g.abs() > 0, g, torch.ones_like(g))
    g = float(gain)
    return g if g != 0.0 else 1.0


class LowRankResidualSystem(nn.Module):
    """Hybrid device with the protocol of DESIGN.md section 3; physical output ``y = g Re(C_inner z) + R_q x``.

    ``optical`` is the compiled inner system (any architecture) or None (rank 0: digital only); ``optical_gain``
    g is the optical path's detector gain, ``out_scale`` sigma the output unit (``output_scale(g)``). Like
    every other architecture the system returns outputs in optical units,

        c = (g / sigma) C_inner z + lift(R_q) z / sigma,          y = sigma Re(c),

    so ``effective_matrix`` is ``(g / sigma) C_inner + lift(R_q) / sigma`` and the deployed scale is sigma (= g,
    i.e. ``C_inner + lift(R_q) / g``, except for outputs with zero optical gain). Draws, efficiency, phases,
    quantisation and plate stacks are those of the optical part; ``field_out`` is the optical part's
    detector-plane field.
    """

    arch = "C"

    def __init__(self, cfg: OpticsConfig, N: int, M: int, optical: Optional[nn.Module], residual: Tensor,
                 optical_gain: Gain, rank: int, residual_bits: int, residual_method: str = "rtn",
                 residual_mode: str = "lowrank", inner_arch: str = "A", device: Any = None,
                 meta: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.cfg = cfg
        self.N = int(N)
        self.M = int(M)
        self.optical = optical
        self._lift, self._tlift = lift_fns(cfg.encoding, self.N)
        self.N_lift = int(optical.N_lift) if optical is not None else (self.N if cfg.encoding == "signed"
                                                                      else 2 * self.N)
        if device is None:
            params = list(optical.parameters()) if optical is not None else []
            device = params[0].device if params else torch.as_tensor(residual).device
        rdt = real_dtype(complex_dtype(cfg.dtype))
        Rq = torch.as_tensor(residual).detach().to(device=device, dtype=rdt)
        if tuple(Rq.shape) != (self.M, self.N):
            raise ValueError(f"residual must be (M={self.M}, N={self.N}), got {tuple(Rq.shape)}")
        g = torch.as_tensor(0.0 if optical is None else optical_gain, dtype=torch.float64).detach()
        if g.dim() not in (0, 1) or (g.dim() == 1 and g.numel() != self.M):
            raise ValueError(f"optical_gain must be a scalar or (M,), got {tuple(g.shape)}")
        sig = torch.as_tensor(output_scale(g if g.dim() == 1 else float(g)), dtype=torch.float64)
        ratio = torch.where(sig == g, torch.ones_like(sig), g / sig)        # exactly 1 where sigma == g
        self.register_buffer("residual", Rq)
        self.register_buffer("residual_lift", self._tlift(Rq), persistent=False)
        self.register_buffer("optical_gain", g.to(device=device, dtype=rdt))
        self.register_buffer("out_scale", sig.to(device=device, dtype=rdt))
        self.register_buffer("_ratio", ratio.to(device=device, dtype=rdt), persistent=False)
        self.rank = int(rank)
        self.residual_bits = int(residual_bits) if residual_bits is not None else 0
        self.residual_method = residual_method
        self.residual_mode = residual_mode
        self.inner_arch = inner_arch
        self.meta: Dict[str, Any] = dict(meta or {})

    @property
    def _cdtype(self) -> torch.dtype:
        return complex_dtype(self.cfg.dtype)

    def scale(self) -> Gain:
        """Deployed output scale sigma (float, or (M,) float64 tensor): ``y = sigma * Re(system(z))``."""
        s = self.out_scale.detach().to("cpu", torch.float64)
        return float(s) if s.dim() == 0 else s

    # ---- protocol ------------------------------------------------------------------------------
    def plate_stacks(self) -> List[PlateStack]:
        return list(self.optical.plate_stacks()) if self.optical is not None else []

    def lift(self, x: Tensor) -> Tensor:
        return self.optical.lift(x) if self.optical is not None else self._lift(x)

    def target_lift(self, W: Tensor) -> Tensor:
        return self.optical.target_lift(W) if self.optical is not None else self._tlift(W)

    def _digital(self, z: Tensor) -> Tensor:
        """``lift(R_q) z / sigma`` (..., M), real."""
        R = self.residual_lift
        return (z.to(device=R.device, dtype=R.dtype) @ R.T) / self.out_scale

    def forward(self, z: Tensor, draw: Optional[DeviceDraw] = None, return_complex: bool = False) -> Tensor:
        """Lifted inputs z (..., N_lift) -> outputs (..., M) in optical units: ``Re(c)`` or ``c`` with
        ``c = (g / sigma) c_inner + lift(R_q) z / sigma`` (physical output ``sigma Re(c)``)."""
        y = self._digital(z)
        if self.optical is None:
            return y.to(self._cdtype) if return_complex else y
        c = self.optical(z, draw, return_complex=return_complex)
        return c * self._ratio + y

    def field_out(self, z: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Detector-plane field of the optical part (the digital residual has no field)."""
        if self.optical is None:
            raise RuntimeError("rank-0 hybrid: there is no optical part")
        return self.optical.field_out(z, draw)

    @torch.no_grad()
    def effective_matrix(self, draw: Optional[DeviceDraw] = None, complex: bool = False,
                         chunk: int = 64) -> Tensor:
        """``(g / sigma) C_inner(draw) + lift(R_q) / sigma`` (M, N_lift): complex, or its real part."""
        sig = self.out_scale
        R = self.residual_lift / (sig[:, None] if sig.dim() == 1 else sig)
        if self.optical is None:
            C = R.to(self._cdtype)
        else:
            Ci = self.optical.effective_matrix(draw, complex=True, chunk=chunk)
            q = self._ratio.to(Ci.device)
            C = (Ci * (q[:, None] if q.dim() == 1 else q)) + R.to(device=Ci.device, dtype=Ci.dtype)
        return C if complex else C.real.contiguous()

    @torch.no_grad()
    def efficiency(self, z: Tensor, draw: Optional[DeviceDraw] = None, chunk: int = 64) -> Dict[str, float]:
        """Efficiencies of the optical part (DESIGN.md section 1); NaN without an optical part."""
        if self.optical is None:
            nan = float("nan")
            return {"eta": nan, "eta_signal": nan, "eta_plane": nan}
        return self.optical.efficiency(z, draw, chunk=chunk)

    def phase_parameters(self) -> List[nn.Parameter]:
        return list(self.optical.phase_parameters()) if self.optical is not None else []

    def set_quant_beta(self, beta: float) -> None:
        if self.optical is not None:
            self.optical.set_quant_beta(beta)

    def set_grad_checkpoint(self, on: bool) -> None:
        if self.optical is not None:
            self.optical.set_grad_checkpoint(on)

    def quantized_levels(self) -> List[Tensor]:
        return list(self.optical.quantized_levels()) if self.optical is not None else []

    def describe(self) -> Dict[str, Any]:
        """The optical part's layout (its ``describe()``, with ``arch`` replaced by "C" and the inner letter in
        ``inner_arch``) plus the hybrid's split, gains and digital-cost summary."""
        d: Dict[str, Any] = dict(self.optical.describe()) if self.optical is not None else {
            "N": self.N, "M": self.M, "N_lift": self.N_lift, "encoding": self.cfg.encoding,
            "pitch": float(self.cfg.pitch), "K": 0, "free_phases_per_weight": 0.0}

        def _plain(t: Tensor) -> Any:
            t = t.detach().cpu()
            return float(t) if t.dim() == 0 else [float(v) for v in t.tolist()]

        d.update({
            "arch": "C",
            "inner_arch": self.inner_arch,
            "rank": self.rank,
            "residual_bits": self.residual_bits,
            "residual_method": self.residual_method,
            "residual_mode": self.residual_mode,
            "optical_gain": _plain(self.optical_gain),
            "out_scale": _plain(self.out_scale),
        })
        d.update(self.meta)
        return d

    def extra_repr(self) -> str:
        return (f"N={self.N}, M={self.M}, rank={self.rank}, residual_bits={self.residual_bits}, "
                f"method={self.residual_method}, mode={self.residual_mode}, inner={self.inner_arch}")


# ------------------------------------------------------------------------------------------------
# result type
# ------------------------------------------------------------------------------------------------

@dataclass
class LowRankResult:
    """Field-compatible stand-in for ``owc.compile.CompileResult`` (used only if that cannot be imported)."""

    system: Any
    W: Tensor
    W_target: Tensor
    scale: Any
    metrics: dict
    history: list
    pruned: bool
    W_opt: Tensor
    C_opt: Tensor


def _result_class() -> type:
    try:
        from ..compile import CompileResult  # noqa: WPS433 (lazy: owc.compile imports owc.archs)
        return CompileResult
    except Exception:                        # missing or broken module: keep the pipeline usable
        return LowRankResult


def _make_result(fields: Dict[str, Any], extras: Dict[str, Any]) -> Any:
    """Instantiate the CompileResult class with the DESIGN fields; unknown required fields get None."""
    cls = _result_class()
    obj = None
    if dataclasses.is_dataclass(cls):
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in fields.items() if k in names}
        for f in dataclasses.fields(cls):
            if f.init and f.name not in kw and f.default is dataclasses.MISSING \
                    and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
                kw[f.name] = None
        try:
            obj = cls(**kw)
        except TypeError:
            obj = None
    if obj is None:
        try:
            obj = cls(**fields)
        except TypeError:
            obj = LowRankResult(**fields)
    for k, v in {**{k: v for k, v in fields.items() if not hasattr(obj, k)}, **extras}.items():
        try:
            setattr(obj, k, v)
        except (AttributeError, TypeError):
            pass
    return obj


def _default_compile_fn() -> Callable[..., Any]:
    try:
        from ..compile import compile_matrix  # noqa: WPS433
    except ImportError as e:
        raise ImportError("compile_lowrank needs owc.compile.compile_matrix for the optical part "
                          "(or pass compile_fn=...)") from e
    return compile_matrix


def _history(inner_hist: Any, final: Dict[str, Any], steps: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if inner_hist is not None and hasattr(inner_hist, "to_dict") and not isinstance(inner_hist, dict):
        inner_hist = inner_hist.to_dict("records")
    for row in (inner_hist or []):
        if not isinstance(row, dict):
            continue
        rows.append({(f"optical_fit_{k}" if k in ("matrix_err", "act_err", "err", "eval_err") else k): v
                     for k, v in row.items()})
    last = max([int(r["step"]) for r in rows if isinstance(r.get("step"), (int, float))] or [int(steps)])
    rows.append({"step": last, "matrix_err": final.get("matrix_err"), "act_err": final.get("act_err"),
                 "stage": "hybrid"})
    return rows


def _as_gain_tensor(s: Gain) -> Tensor:
    return torch.as_tensor(s, dtype=torch.float64).detach().cpu()


# ------------------------------------------------------------------------------------------------
# compile_lowrank
# ------------------------------------------------------------------------------------------------

def compile_lowrank(W: Tensor, optics: OpticsConfig, ccfg: Optional[CompileConfig] = None,
                    X_train: Optional[Tensor] = None, X_eval: Optional[Tensor] = None, rank: int = 64,
                    residual_bits: int = 4, inner_arch: str = "A", residual_method: str = "rtn", *,
                    residual_mode: str = "lowrank", act_aware: bool = False, group_size: int = 128,
                    gptq_damp: float = 0.01, inner_arch_params: Optional[Dict[str, Any]] = None,
                    noise: Any = None, baseline_err: Optional[float] = None, device: Any = None,
                    run_dir: Any = None, log: Optional[Callable[..., Any]] = print,
                    compile_fn: Optional[Callable[..., Any]] = None, **kw: Any) -> Any:
    """Compile W as optics on its rank-r part plus a digital INT-``residual_bits`` residual (module docstring).

    Extra keyword arguments must be ``arch_params`` keys of ``inner_arch`` (e.g. ``K1``, ``K2`` for B) and are
    merged into ``inner_arch_params``. ``compile_fn`` (default ``owc.compile.compile_matrix``) compiles the
    optical part; it receives ``W_r`` and the usual compile arguments and must return an object with
    ``system``, ``W_opt``, ``C_opt``, ``scale``, ``metrics``, ``history``, ``pruned``. ``baseline_err`` (INT4-RTN
    error in the objective's metric) is rescaled for the inner compile's auto-pruning to
    ``baseline_err * ||W|| / ||W_r||`` (same metric): the optical part loses clearly when its absolute error
    exceeds the factor times INT4's absolute error on W. Pruning is off in feedback mode, where the
    residual absorbs the optical error.
    """
    ccfg = ccfg if ccfg is not None else CompileConfig()
    log = log if log is not None else (lambda *a, **k: None)
    if residual_mode not in RESIDUAL_MODES:
        raise ValueError(f"unknown residual_mode {residual_mode!r}; expected one of {RESIDUAL_MODES}")
    if residual_method not in RESIDUAL_METHODS:
        raise ValueError(f"unknown residual_method {residual_method!r}; expected one of {RESIDUAL_METHODS}")
    inner = canonical_arch(inner_arch)
    if inner == "C":
        raise ValueError("inner_arch cannot be C")
    allowed = inner_param_keys(inner)
    bad = sorted(k for k in kw if k not in allowed)
    if bad:
        raise ValueError(f"compile_lowrank: unknown keyword(s) {bad}; architecture C takes {sorted(PARAM_KEYS)} "
                         f"and inner arch {inner} takes {sorted(allowed)}")
    iparams = dict(inner_arch_params or {})
    iparams.update(kw)

    Wt = torch.as_tensor(W).detach()
    if Wt.dim() != 2:
        raise ValueError(f"W must be 2-D (M, N), got {tuple(Wt.shape)}")
    M, N = (int(v) for v in Wt.shape)
    r = max(0, min(int(rank), min(M, N)))
    enc = optics.encoding
    lift, tlift = lift_fns(enc, N)
    per_channel = ccfg.gain == "per_channel"
    act_obj = ccfg.objective == "activation"

    X_split = None
    if act_aware:
        if X_train is None:
            log("compile_lowrank: act_aware split requested without X_train; using the plain SVD split")
        else:
            X_split = X_train
    split = lowrank_split(Wt, r, X_split)
    log(f"compile_lowrank: rank {r}/{min(M, N)} ({'activation-aware' if split.act_aware else 'SVD'} split, "
        f"energy {split.energy:.4f}), residual {residual_bits}-bit {residual_method} ({residual_mode}), "
        f"inner arch {inner}")

    # ---- optical part ---------------------------------------------------------------------------
    res = None
    inner_sys = None
    W_opt: Optional[Tensor] = None
    C_in: Optional[Tensor] = None
    if r > 0:
        fn = compile_fn if compile_fn is not None else _default_compile_fn()
        if inner == "B":
            iparams.setdefault("rank", r)
        W_r_t = split.W_r.to(device=Wt.device, dtype=Wt.dtype if Wt.is_floating_point() else torch.float32)
        b_inner = None
        if baseline_err is not None and residual_mode == "lowrank":
            if act_obj and X_eval is not None:
                Xd = _f64(X_eval).reshape(-1, N)
                num, den = _norm(Xd @ _f64(Wt).T), _norm(Xd @ split.W_r.T)
            else:
                num, den = _norm(_f64(Wt)), _norm(split.W_r)
            b_inner = float(baseline_err) * num / den if den > 0 else None
        res = fn(W_r_t, optics, ccfg, X_train=X_train, X_eval=X_eval, arch=inner, arch_params=iparams or None,
                 noise=noise, baseline_err=b_inner, device=device, run_dir=run_dir, log=log)
        inner_sys = res.system
        W_opt_raw = getattr(res, "W_opt", None)
        C_in = getattr(res, "C_opt", None)
        if C_in is None:
            C_in = inner_sys.effective_matrix(complex=True, chunk=ccfg.probe_chunk)
        if W_opt_raw is None:
            W_opt_raw = torch.as_tensor(C_in).real
        W_opt = _f64(W_opt_raw)

    # ---- residual -------------------------------------------------------------------------------
    if residual_mode == "feedback" and W_opt is not None:
        s_in = _as_gain_tensor(getattr(res, "scale", 1.0))
        s_rows = s_in[:, None] if s_in.dim() == 1 else s_in
        R = _f64(Wt) - s_rows * signed_part(W_opt, N, enc)
    else:
        R = split.R
    work_dtype = Wt.dtype if Wt.is_floating_point() else torch.float32
    R_q_dev = quantize_residual(R.to(device=Wt.device, dtype=work_dtype), residual_bits, residual_method,
                                X_train, group_size, gptq_damp)
    R_q = _f64(R_q_dev)

    # ---- gains and metrics ----------------------------------------------------------------------
    X_fit = X_train if (act_obj and X_train is not None) else None
    s_dep = fit_optical_gain(Wt, R_q, W_opt, enc, X_fit, per_channel) if W_opt is not None else 0.0
    mets = hybrid_metrics(Wt, split.W_r, R, R_q, W_opt, enc, X_eval, per_channel)
    inner_metrics = dict(getattr(res, "metrics", None) or {}) if res is not None else {}
    dbpw = storage_bits_per_weight(int(residual_bits), group_size, N) if residual_bits and residual_bits > 0 else 0.0
    mets.update({
        "rank": r,
        "rank_frac": r / float(min(M, N)),
        "residual_bits": int(residual_bits) if residual_bits else 0,
        "residual_method": residual_method,
        "residual_mode": residual_mode,
        "inner_arch": inner,
        "act_aware": bool(split.act_aware),
        "lowrank_energy": split.energy,
        "digital_bits_per_weight": dbpw,
        "digital_cost_frac": dbpw / 16.0,
        "digital_cost_frac_int4": dbpw / storage_bits_per_weight(4, 128, N),
        "digital_macs_frac": 1.0 if dbpw > 0 else 0.0,
        "optical_gain": (float(s_dep) if not isinstance(s_dep, Tensor) else [float(v) for v in s_dep.tolist()]),
        "optical": inner_metrics,
        "pruned": bool(getattr(res, "pruned", False)) if res is not None else False,
    })
    for k in ("eta", "eta_signal", "eta_plane", "imag_frac"):
        mets[k] = inner_metrics.get(k)
    if inner_sys is not None and mets.get("eta") is None:
        try:
            z = lift(_f64(X_eval).reshape(-1, N)[:512]) if X_eval is not None else lift(
                torch.randn(512, N, generator=torch.Generator().manual_seed(int(ccfg.seed)), dtype=torch.float64))
            p0 = inner_sys.phase_parameters()
            dev0 = p0[0].device if p0 else torch.device("cpu")
            rdt = real_dtype(complex_dtype(optics.dtype))
            mets.update(inner_sys.efficiency(z.to(device=dev0, dtype=rdt)))
        except Exception as e:                       # diagnostics only
            log(f"compile_lowrank: efficiency of the optical part failed ({e!r})")
    if C_in is not None and mets.get("imag_frac") is None:
        Cc = torch.as_tensor(C_in).detach().to("cpu", torch.complex128)
        nC = float(torch.linalg.norm(Cc))
        mets["imag_frac"] = float(torch.linalg.norm(Cc.imag)) / nC if nC > 0 else None

    # ---- hybrid system and result ---------------------------------------------------------------
    meta = {k: mets[k] for k in ("lowrank_energy", "digital_bits_per_weight", "digital_cost_frac",
                                 "digital_cost_frac_int4", "digital_macs_frac", "rank_frac", "act_aware")}
    system = LowRankResidualSystem(optics, N, M, inner_sys, R_q, s_dep, r, residual_bits, residual_method,
                                   residual_mode, inner, device=None if inner_sys is not None else device,
                                   meta=meta)
    sigma = system.scale()
    mets["scale"] = sigma if not isinstance(sigma, Tensor) else [float(v) for v in sigma.tolist()]
    # C of the returned device, (g / sigma) C_inner + lift(R_q) / sigma, from the inner compile's C (no re-probing)
    ratio = system._ratio.detach().to("cpu", torch.float64)
    sig_t = _as_gain_tensor(sigma)
    rows = (lambda t: t[:, None]) if sig_t.dim() == 1 else (lambda t: t)
    R_lift = tlift(R_q) / rows(sig_t)
    if C_in is not None:
        Cc = torch.as_tensor(C_in).detach()
        C_comb = Cc.to("cpu", torch.complex128) * rows(ratio) + R_lift
        C_comb = C_comb.to(device=Cc.device, dtype=Cc.dtype)
    else:
        C_comb = R_lift.to(complex_dtype(optics.dtype))
        if device is not None:
            C_comb = C_comb.to(device)
    W_comb = C_comb.real.contiguous()
    W_target = tlift(Wt)
    hist = _history(getattr(res, "history", None) if res is not None else None, mets, ccfg.steps)

    def _fmt(v: Any) -> str:
        return "n/a" if v is None else f"{float(v):.4g}"

    log(f"compile_lowrank: hybrid matrix_err {_fmt(mets['matrix_err'])}, act_err {_fmt(mets.get('act_err'))} "
        f"(optical contrib {_fmt(mets['contrib_optical_matrix'])}, residual contrib "
        f"{_fmt(mets['contrib_residual_matrix'])}), digital {dbpw:.3f} bits/weight")
    return _make_result(
        {"system": system, "W": W, "W_target": W_target, "scale": sigma, "metrics": mets, "history": hist,
         "pruned": mets["pruned"], "W_opt": W_comb, "C_opt": C_comb},
        {"inner": res, "residual": R_q, "W_r": split.W_r, "lowrank": split},
    )
