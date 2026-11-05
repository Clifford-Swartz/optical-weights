"""Homodyne detector regions (DESIGN.md section 1, "Detector"; plan section 3.1).

M outputs read M square regions of the detector plane, laid out with the same lattice rules as the
encoder (``lattice(M, P, cfg.out_fill, cfg.out_arrangement)``, centred in the P x P region of the n x n
grid). Region k defines the reference mode

    r_k[p] = exp(i ref_phase) / sqrt(n_k)   on the n_k samples of region k,   0 elsewhere,

so the modes are orthonormal (disjoint supports, unit norm). The homodyne detector returns the complex
mode amplitude and its in-phase quadrature

    c_k = sum_p u[p] conj(r_k[p]) * exp(-i ref_offset),      y_k = Re(c_k),

where ``ref_offset`` is a reference-phase error (static ``DeviceDraw.ref_offset`` or dynamic jitter).
``|c_k|^2`` is the optical power coupled into the detected mode; by Bessel's inequality
``sum_k |c_k|^2 <= ||u||^2``.

Implementation: a gather of the region samples (an (M, S) index table built once) followed by a weighted
segment sum; no dense (M, n, n) mode tensor at run time. ``modes()`` builds the dense modes for tests and
small grids, ``adjoint(c)`` synthesises ``sum_k c_k r_k`` (e.g. the target field for wavefront matching).
``read_propagated(u, box, H)`` fuses the last free-space gap with the readout (used by ``OpticalSystem``
to keep the training-step memory peak low); extension beyond DESIGN.md section 3, additive.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import OpticsConfig
from .encode import CellLattice, Rect, RegionIndex, lattice_with_cells
from .propagate import _norm_box, _spectral_chunks, propagate_segment
from .utils import complex_dtype, real_dtype

__all__ = ["Detector", "rotate_phase"]

DeviceLike = Union[str, torch.device, None]
PhaseLike = Union[float, Tensor]


def rotate_phase(c: Tensor, theta: PhaseLike) -> Tensor:
    """``c * exp(-i theta)``. ``theta`` is a float or a real tensor broadcastable to ``c``.

    A per-sample offset for a (B, M) output must be shaped (B, 1).
    """
    if isinstance(theta, Tensor):
        th = theta.to(device=c.device, dtype=real_dtype(c.dtype) if c.is_complex() else theta.dtype)
        return c * torch.complex(torch.cos(th), -torch.sin(th))
    th = float(theta)
    if th == 0.0:
        return c
    return c * complex(math.cos(th), -math.sin(th))


def _to(t: Tensor, device: DeviceLike) -> Tensor:
    return t if device is None else t.to(device)


Box = Tuple[int, int, int, int]


class _PropagateRead(torch.autograd.Function):
    """Fused final propagation + homodyne readout: ``c_k = sum_p w_k[p] (P_H pad(u))[p]``.

    ``u`` lives on ``in_box`` (``None``: full grid); ``H`` is the transfer function of the last gap, or
    ``None`` for a zero gap. The detector-plane field is built in an owned buffer and freed after the
    readout (nothing but H and the region tables is saved). Backward: ``D^H g`` is scattered into a fresh
    buffer, back-propagated in place with ``conj(H)``, and cropped to ``in_box``: one field instead of
    the three that ``Detector(propagate(pad(u)))`` would hold. Under ``create_graph`` the backward uses
    differentiable operations instead.
    """

    @staticmethod
    def forward(ctx, u: Tensor, H: Optional[Tensor], n: int, in_box: Optional[Box], index: Tensor,
                weight: Tensor) -> Tensor:
        ctx.save_for_backward(H, index, weight)
        ctx.n, ctx.in_box = n, in_box
        if in_box is None:
            full = _spectral_chunks(u, H) if H is not None else u
        else:
            r0, r1, c0, c1 = in_box
            full = F.pad(u, (c0, n - c1, r0, n - r1))
            if H is not None:
                _spectral_chunks(full, H, out=full)
        batch = full.shape[:-2]
        M, S = weight.shape
        g = torch.index_select(full.reshape(*batch, n * n), -1, index).view(*batch, M, S)
        return (g * weight).sum(-1)

    @staticmethod
    def backward(ctx, gc: Tensor):
        H, index, weight = ctx.saved_tensors
        none = (None,) * 5
        if not ctx.needs_input_grad[0]:
            return (None,) + none
        n, in_box = ctx.n, ctx.in_box
        batch = gc.shape[:-1]
        vals = (gc.to(weight.dtype)[..., :, None] * weight.conj()).reshape(*batch, -1)
        # index_add: padding entries of unequal regions carry zero weight, so duplicates add exact zeros
        full = torch.index_add(vals.new_zeros(*batch, n * n), -1, index, vals).view(*batch, n, n)
        if torch.is_grad_enabled():                                   # double backward: stay differentiable
            grad = propagate_segment(full, H.conj(), n, None, in_box) if H is not None else (
                full if in_box is None else full[..., in_box[0]:in_box[1], in_box[2]:in_box[3]])
            return (grad,) + none
        if H is not None:
            _spectral_chunks(full, H.conj(), out=full)                 # owned buffer: in place
        if in_box is not None:
            r0, r1, c0, c1 = in_box
            full = full[..., r0:r1, c0:c1].contiguous()
        return (full,) + none


class Detector(nn.Module):
    """Homodyne readout of M square detector regions. ``forward(u)`` (…, n, n) -> (…, M)."""

    def __init__(self, cfg: OpticsConfig, M: int, device: DeviceLike = None):
        super().__init__()
        M = int(M)
        if M < 1:
            raise ValueError(f"M must be >= 1, got {M}")
        self.cfg = cfg
        self.M = M
        self.n = int(cfg.n)
        rects, cells = lattice_with_cells(M, cfg.P, cfg.out_fill, cfg.out_arrangement)
        self.rects: List[Rect] = rects
        self.layout: CellLattice = cells
        self.cell: int = cells.cell
        self.side: int = rects[0].h          # detector region side in plate pixels

        reg = RegionIndex(rects, cfg)
        self.S = reg.S
        self._uniform = reg.uniform
        ref = float(cfg.ref_phase)
        # weight = conj(r_k[p]) = exp(-i ref_phase) / sqrt(n_k) on valid entries, 0 on padding
        w = (np.exp(-1j * ref) / np.sqrt(reg.counts.astype(np.float64)))[:, None] * reg.valid
        cd = complex_dtype(cfg.dtype)
        self.register_buffer("region_index", _to(torch.from_numpy(reg.index.reshape(-1)), device),
                             persistent=False)
        self.register_buffer("region_weight", _to(torch.from_numpy(w).to(cd), device), persistent=False)
        self.register_buffer("region_valid", _to(torch.from_numpy(reg.valid), device), persistent=False)
        self.register_buffer("sample_counts", _to(torch.from_numpy(reg.counts), device), persistent=False)
        if not reg.uniform:
            pos = np.flatnonzero(reg.valid.reshape(-1))
            self.register_buffer("_valid_pos", _to(torch.from_numpy(pos), device), persistent=False)
            self.register_buffer("_valid_index", _to(torch.from_numpy(reg.index.reshape(-1)[pos]), device),
                                 persistent=False)

    def forward(self, u: Tensor, ref_offset: PhaseLike = 0.0, return_complex: bool = False) -> Tensor:
        """Field (…, n, n) -> ``c`` (…, M) complex if ``return_complex`` else ``y = Re(c)`` (real)."""
        if u.shape[-2:] != (self.n, self.n):
            raise ValueError(f"field must end in ({self.n}, {self.n}), got {tuple(u.shape)}")
        batch = u.shape[:-2]
        flat = u.reshape(*batch, self.n * self.n)
        g = torch.index_select(flat, -1, self.region_index).view(*batch, self.M, self.S)
        c = (g * self.region_weight).sum(-1)
        c = rotate_phase(c, ref_offset)
        if return_complex:
            return c
        return torch.real(c).contiguous()

    def read_propagated(self, u: Tensor, box: Optional[Box], H: Optional[Tensor], ref_offset: PhaseLike = 0.0,
                        return_complex: bool = False) -> Tensor:
        """``forward(P_H(pad(u)))`` fused: ``u`` lives on ``box`` of the grid (``None``: full field), ``H`` is
        the last gap's transfer function (``None``: zero gap). Same values as the unfused composition,
        with a lower memory peak in training (see ``_PropagateRead``)."""
        cd = self.region_weight.dtype
        if u.dtype != cd:
            u = u.to(cd)
        if H is not None and H.dtype != cd:
            H = H.to(cd)
        c = _PropagateRead.apply(u, H, self.n, _norm_box(box, self.n), self.region_index, self.region_weight)
        c = rotate_phase(c, ref_offset)
        if return_complex:
            return c
        return torch.real(c).contiguous()

    def adjoint(self, c: Tensor, ref_offset: PhaseLike = 0.0) -> Tensor:
        """Adjoint of the complex readout: (…, M) -> field ``sum_k c_k exp(i ref_offset) r_k`` (…, n, n)."""
        if c.shape[-1] != self.M:
            raise ValueError(f"expected last dim M={self.M}, got {tuple(c.shape)}")
        batch = c.shape[:-1]
        cd = self.region_weight.dtype
        cc = rotate_phase(c.to(cd), -ref_offset)          # c_k exp(+i ref_offset)
        vals = (cc[..., :, None] * self.region_weight.conj()).reshape(*batch, self.M * self.S)
        out = vals.new_zeros(*batch, self.n * self.n)
        if self._uniform:
            out = out.index_copy(-1, self.region_index, vals)
        else:
            out = out.index_copy(-1, self._valid_index, torch.index_select(vals, -1, self._valid_pos))
        return out.view(*batch, self.n, self.n)

    def modes(self) -> Tensor:
        """Dense reference modes ``r_k`` (M, n, n) complex. Tests / small grids only."""
        eye = torch.eye(self.M, dtype=self.region_weight.dtype, device=self.region_weight.device)
        return self.adjoint(eye)

    def extra_repr(self) -> str:
        return (f"M={self.M}, arrangement={self.layout.arrangement!r}, cell={self.cell}px, "
                f"region={self.side}px, ref_phase={self.cfg.ref_phase}, n={self.n}")
