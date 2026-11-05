"""Error metrics shared by the compiler, baselines, noise Monte Carlo and reports.

Conventions
-----------
* Matrices are (out, in) like nn.Linear.weight: y = W @ x, batched Y = X @ W.T with X (batch, in).
* "relative error" is NOT squared: ||s*A - B|| / ||B||.
* When scale fitting is on, s is the least-squares optimum argmin_s ||s*A - B||^2 = <A,B>/<A,A>.
  (The optical system is passive, so its effective matrix is in arbitrary "optical units"; the
  detector gain s maps it back. Baselines are evaluated with fit_scale=False.)
* Everything is accumulated in float64.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch


def _f64(t: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(t):
        t = t.real
    return t.detach().to(torch.float64)


def optimal_scale(pred: torch.Tensor, target: torch.Tensor) -> float:
    p, t = _f64(pred), _f64(target)
    den = (p * p).sum()
    if den.item() == 0.0:
        return 0.0
    return ((p * t).sum() / den).item()


def per_channel_scale(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Least-squares gain per output channel. pred/target: (batch, M) -> (M,) float64."""
    p, t = _f64(pred), _f64(target)
    den = (p * p).sum(0).clamp_min(1e-300)
    return (p * t).sum(0) / den


def rel_error(pred: torch.Tensor, target: torch.Tensor, fit_scale: bool = True,
              per_channel: bool = False) -> tuple:
    """||s*pred - target|| / ||target||  ->  (err, s). With per_channel, pred/target are (batch, M)
    and s is an (M,) tensor."""
    p, t = _f64(pred), _f64(target)
    if per_channel:
        s = per_channel_scale(p, t)
        num = torch.linalg.norm(p * s - t)
    else:
        s = optimal_scale(p, t) if fit_scale else 1.0
        num = torch.linalg.norm(s * p - t)
    den = torch.linalg.norm(t)
    err = (num / den).item() if den.item() > 0 else float("inf")
    return err, s


def matrix_rel_error(W_hat: torch.Tensor, W: torch.Tensor, fit_scale: bool = True) -> tuple:
    """Relative Frobenius error ||s*W_hat - W||_F / ||W||_F -> (err, s)."""
    return rel_error(W_hat, W, fit_scale=fit_scale)


def act_rel_error(W_hat: torch.Tensor, W: torch.Tensor, X: torch.Tensor, fit_scale: bool = True,
                  per_channel: bool = False) -> tuple:
    """Activation-weighted relative error ||X (s W_hat - W)^T||_F / ||X W^T||_F -> (err, s)."""
    Xd = _f64(X)
    pred = Xd @ _f64(W_hat).T
    target = Xd @ _f64(W).T
    return rel_error(pred, target, fit_scale=fit_scale, per_channel=per_channel)


def equivalent_bits(err: float, ref_bits: Sequence[float], ref_errs: Sequence[float]) -> float:
    """Bit-width of the reference quantiser (e.g. RTN g128 at bits 2..8) whose error equals `err`.

    Piecewise-linear interpolation of log2(err) vs bits; linear extrapolation from the two nearest
    points outside the range. Larger return value = better.
    """
    b = np.asarray(ref_bits, dtype=np.float64)
    e = np.log2(np.maximum(np.asarray(ref_errs, dtype=np.float64), 1e-300))
    order = np.argsort(b)
    b, e = b[order], e[order]
    x = math.log2(max(err, 1e-300))
    # e is decreasing in b. Interpolate b as a function of e.
    if x >= e[0]:
        i0, i1 = 0, 1
    elif x <= e[-1]:
        i0, i1 = len(b) - 2, len(b) - 1
    else:
        i1 = int(np.nonzero(e <= x)[0][0])
        i0 = i1 - 1
    if e[i1] == e[i0]:
        return float(b[i0])
    return float(b[i0] + (x - e[i0]) * (b[i1] - b[i0]) / (e[i1] - e[i0]))


def summarize_mc(errs: Sequence[float]) -> dict:
    a = np.asarray(list(errs), dtype=np.float64)
    if a.size == 0:
        return {"median": float("nan"), "p95": float("nan"), "mean": float("nan"), "n": 0}
    return {
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
        "n": int(a.size),
    }
