"""Architecture B: SVD split, ``W = U Sigma V^T`` with a passive Sigma amplitude mask between two plate stacks.

Plan section 4, option B ("unitaries match passive optics; Sigma is the only lossy part, so eta is
predictable") and section 5.3 (initialisation).

Model
-----
The lifted target (DESIGN.md section 1: ``W_lift = target_lift(W)``, M x N_lift) has the thin SVD
``W_lift = U Sigma V^T`` truncated to rank ``r`` (``arch_params["rank"]``, default ``min(M, N)``, the largest
possible rank of W_lift). The optics is::

    u0     = E_g z                              encoder (as in A)
    u_Sig  = T_1 u0                             block 1: K1 plates, K1 + 1 gaps, input plane -> Sigma plane
    u_Sig' = a * u_Sig                          Sigma mask: amplitude a_i = sigma_i / sigma_1 on spot i, 0 elsewhere
    u_out  = T_2 u_Sig'                         block 2: K2 plates, K2 + 1 gaps, Sigma plane -> detector plane
    c      = D u_out,   y = Re(c)               homodyne readout (as in A)

``T_b`` is the PlateStack operator ``P(d_K) prod_k diag(t_k) P(d_{k-1})`` (owc.system). The Sigma plane
carries r square spots laid out exactly like detector regions (``lattice(r, P, out_fill,
out_arrangement)``, centred in the plate region); spot i defines the flat, unit-energy mode
``s_i = 1/sqrt(n_i)`` on its n_i samples. The mask is real, ``0 <= a_i <= 1``: passive, and the only lossy
element besides the apertures. If block 1 realises ``S^H T_1 E = beta_1 V^T`` (S = [s_1 .. s_r]) with the
field inside every spot flat, and block 2 realises ``D T_2 S = beta_2 U``, then

    C = beta_1 beta_2 / sigma_1 * U Sigma V^T,

i.e. the optics computes W_lift up to the global complex scale beta_1 beta_2 / sigma_1 that the detector gain
absorbs. Gaps: block 1 ``[d0, d, ..., d]`` and block 2 ``[d, ..., d, dK]`` with ``d = d_rel * d_unit`` and the
``d0_rel`` / ``dK_rel`` overrides; a ``d_rel`` list must have ``K1 + K2 + 2`` entries (block 1's first,
then block 2's); ``arch_params`` ``gaps1_rel`` / ``gaps2_rel`` override per block. ``K1 = arch_params["K1"]``
(default ``K // 2``), ``K2 = arch_params["K2"]`` (default ``K - K1``).

Predicted efficiency (``describe()["eta_pred"]``): with lossless blocks (|beta_b| = 1) the mask transmits
``|a_i|^2`` of the power in mode i, so for inputs isotropic within the row space of W_lift

    eta_pred = mean_i a_i^2 = sum_i sigma_i^2 / (r sigma_1^2);

for inputs isotropic over all N_lift directions the components outside the row space never reach a spot,
giving ``eta_pred_isotropic = sum_i sigma_i^2 / (N_lift sigma_1^2)``. Real blocks are lossy (apertures, band
limit, light outside the spots): ``efficiency`` reports the measured ``eta`` plus ``eta_sigma_spots`` (input
power arriving inside the spots) and ``eta_sigma_mask`` (power transmitted by the mask), and
``block_errors`` reports each block's own transmission.

Why not Clements/Reck (plan section 5.3)
---------------------------------------
Reck et al. (PRL 73, 58, 1994) and Clements et al. (Optica 3, 1460, 2016) factor an N x N unitary into
N(N-1)/2 two-mode elements (a beam splitter plus phase shifters) arranged in a mesh of depth ~N. The
factorisation needs physical elements that couple exactly two chosen modes and leave every other mode
untouched, which is what a Mach-Zehnder interferometer between two waveguides provides. A free-space
plate stack has no such element. Every plate is diagonal in the pixel basis (it only applies phases and
couples nothing), and every gap is one fixed, dense, translation-invariant operator (diagonal in the
angular spectrum) that couples each macro-pixel to all its neighbours within the diffraction cone at once.
No plate can be assigned to an individual 2 x 2 element. Emulating one mesh layer would take at least a
plate plus a gap designed as a set of disjoint pairwise couplers (e.g. a lenslet or fractional-Talbot
pairing), so a full N-mode unitary would need O(N) plates: hundreds for N = 576, against K1, K2 = 1-4
here. Multi-plane light conversion has the same O(N) worst case in its constructive proofs (Morizur et al.,
JOSA A 27, 2524, 2010). So a mesh decomposition cannot initialise the plates. The substitute is a
**block pre-fit** (``prepare``). Each block is optimised on its own sub-problem, on inputs drawn like the
compile's (Gaussian, or captured activations for the activation objective), by Adam on a complex
least-squares objective with an optimal complex scale:

* block 1: the in-spot Sigma-plane field, weighted by the mask, ``a * (T_1 E z)`` vs
  ``beta_1 a * sum_i (V^T z)_i s_i``. Its modal part is the Detector-style projection ``S^H T_1 E`` (the
  r x N_lift modal matrix) fitted to ``beta_1 V^T``. The field-level form also penalises non-flat light
  inside the spots, which the mask would pass on to block 2 as crosstalk
  (``arch_params["prefit_field"]``, default True).
* block 2: spot modes ``s_i`` as inputs (amplitudes ``w = a * V^T z``) -> detector modes, ``D T_2 S`` fitted
  to ``beta_2 U``.

The mask weighting (``prefit_weighted``, default True) follows from the composed error.
``C - C_target = beta_2 U diag(a) E_1 + E_2 diag(a) beta_1 V^T``, so block 1's mode-i errors and block 2's
column-i errors both reach the output scaled by a_i. Optionally (``prefit="wfm"`` / ``"wfm+adam"``, the
default when ``CompileConfig.init == "wfm"``) each block is first warm-started by **wavefront matching**,
the standard multi-plane light conversion design method (Hashimoto et al., Opt. Express 13, 9909, 2005;
Labroille et al., Opt. Express 22, 15599, 2014; Fontaine et al., Nat. Commun. 10, 1865, 2019). WFM
sweeps the plates and sets each plate to the phase that maximises the coherent overlap
``Re sum_j <target_j, T input_j>`` given the others. Its update is
``phi_k = -arg sum_j conj(g_kj) v_kj`` summed over each plate pixel, with ``v_kj`` the forward field
incident on plate k and ``g_kj`` the back-propagated target just after it, using mask-weighted targets.
After the pre-fit, a constant phase is added to the last plate of the chain (exactly a global phase of
``C``) so that ``Re(C)``, the measured quadrature, is the best real-scaled fit of W_lift. The block
pre-fits fix each block's complex scale independently, and without this step their product could have
any phase, e.g. ``Re(C) ~ 0``. The end-to-end compile (owc.compile) then fine-tunes all plates on the
real-part objective.

Pre-fit settings (``arch_params``): ``prefit`` ("adam" | "wfm" | "wfm+adam" | "none"), ``prefit_steps``
(default ``CompileConfig.steps // 2``), ``prefit_lr`` (default ``CompileConfig.lr``, warm-up + cosine decay
like the compile), ``prefit_batch`` (default ``CompileConfig.batch``), ``prefit_weighted``, ``prefit_field``,
``align_phase``. The pre-fit runs with continuous phases (quantisation blend beta = 0) and restores the
stacks' beta afterwards. ``prepare`` overwrites the phases. WFM uses ``CompileConfig.wfm_iters`` sweeps of at
most ``WFM_MAX_MODES`` modes per block (random subsets when a block has more modes). ``owc.compile`` builds B
with ``init="wfm"`` (zero phases), calls ``prepare`` (which then runs "wfm+adam") and afterwards the
``wfm_init`` hook, which only returns the WFM records of ``prepare``.

Device draws: ``draw.for_stack(0)`` drives block 1 and ``draw.for_stack(1)`` block 2 (per-plate fields such
as ``phase_noise`` must then come per stack via ``stack_draws``). ``enc_gain`` and ``ref_offset`` act as in A.
The Sigma mask itself is ideal (no amplitude quantisation, misalignment or wavelength dependence).

Memory: the field lives on plate-sized crops between planes as in A. The Sigma-plane field is propagated
onto the plate box only (the spots lie inside it), multiplied by the mask crop and handed to block 2, and
the last gap is fused with the readout (``Detector.read_propagated``).

Extensions beyond DESIGN.md section 3 (additive): ``SpotTable``, ``block_gaps``, ``svd_target``,
``SVDSystem.prepare / wfm_init / block_errors / block_modal_matrices / sigma_field / sigma_mask_full /
prefit_info``; ``efficiency`` adds ``eta_sigma_spots`` and ``eta_sigma_mask``.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from ..config import CompileConfig, OpticsConfig
from ..detect import Detector
from ..encode import CellLattice, Encoder, Rect, lattice_with_cells
from ..system import DeviceDraw, PlateStack, PreparedStack
from .multiplate import ArchBase, Box, boxed_propagate, common_describe, embed_box, wfm_sweeps

__all__ = ["PARAM_KEYS", "PREFIT_METHODS", "SpotTable", "block_gaps", "svd_target", "SVDSystem"]

DeviceLike = Union[str, torch.device, None]

#: ``arch_params`` keys understood by architecture B (see module docstring).
PARAM_KEYS = frozenset({"rank", "K1", "K2", "gaps1_rel", "gaps2_rel", "prefit", "prefit_steps", "prefit_lr",
                        "prefit_batch", "prefit_weighted", "prefit_field", "align_phase"})
PREFIT_METHODS = ("adam", "wfm", "wfm+adam", "none")


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def svd_target(W_lift: Tensor, rank: int) -> Tuple[Tensor, Tensor, Tensor]:
    """Thin SVD of the lifted target truncated to ``rank``: ``(U (M, r), sigma (r,), Vt (r, N_lift))``.

    Computed on the CPU in float64 (LAPACK, deterministic); singular values in descending order.
    """
    Wd = W_lift.detach().to("cpu", torch.float64)
    U, S, Vh = torch.linalg.svd(Wd, full_matrices=False)
    r = int(rank)
    return U[:, :r].contiguous(), S[:r].contiguous(), Vh[:r].contiguous()


def block_gaps(cfg: OpticsConfig, K1: int, K2: int, gaps1: Optional[Sequence[float]] = None,
               gaps2: Optional[Sequence[float]] = None) -> Tuple[List[float], List[float]]:
    """Gaps (metres) of the two blocks: ``K1 + 1`` and ``K2 + 1`` entries (see module docstring)."""
    du = float(cfg.d_unit)
    if isinstance(cfg.d_rel, (list, tuple)):
        rel = [float(v) for v in cfg.d_rel]
        if len(rel) != K1 + K2 + 2 and (gaps1 is None or gaps2 is None):
            raise ValueError(f"architecture B has K1 + K2 + 2 = {K1 + K2 + 2} gaps (two per Sigma plane split); "
                             f"optics.d_rel has {len(rel)} entries. Give a scalar d_rel, a list of "
                             f"{K1 + K2 + 2}, or arch_params gaps1_rel / gaps2_rel")
        rel1, rel2 = (rel[:K1 + 1], rel[K1 + 1:]) if len(rel) == K1 + K2 + 2 else ([0.0] * (K1 + 1),
                                                                                 [0.0] * (K2 + 1))
    else:
        rel1 = [float(cfg.d_rel)] * (K1 + 1)
        rel2 = [float(cfg.d_rel)] * (K2 + 1)
    if cfg.d0_rel is not None:
        rel1[0] = float(cfg.d0_rel)
    if cfg.dK_rel is not None:
        rel2[-1] = float(cfg.dK_rel)
    g1 = [v * du for v in rel1] if gaps1 is None else [float(v) for v in gaps1]
    g2 = [v * du for v in rel2] if gaps2 is None else [float(v) for v in gaps2]
    if len(g1) != K1 + 1:
        raise ValueError(f"block 1 needs K1 + 1 = {K1 + 1} gaps, got {len(g1)}")
    if len(g2) != K2 + 1:
        raise ValueError(f"block 2 needs K2 + 1 = {K2 + 1} gaps, got {len(g2)}")
    return g1, g2


def _lr_factor(step: int, steps: int, warmup: int, final_frac: float) -> float:
    """Linear warm-up over ``warmup`` steps, then cosine decay from 1 to ``final_frac`` at ``steps``."""
    if warmup > 0 and step < warmup:
        return (step + 1) / float(warmup)
    t = (step - warmup) / float(max(1, steps - warmup))
    t = min(max(t, 0.0), 1.0)
    return final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * t))


def _corr_err(P: Tensor, T: Tensor) -> float:
    """Relative error of the complex least-squares fit with an optimal complex scale:
    ``min_beta ||beta P - T|| / ||T|| = sqrt(1 - |<P, T>|^2 / (||P||^2 ||T||^2))`` (float64)."""
    P = P.to(torch.complex128)
    T = T.to(torch.complex128)
    pp = float(P.abs().pow(2).sum())
    tt = float(T.abs().pow(2).sum())
    if pp <= 0.0 or tt <= 0.0:
        return 1.0
    cr = complex((P.conj() * T).sum())
    return math.sqrt(max(0.0, 1.0 - (abs(cr) ** 2) / (pp * tt)))


# ------------------------------------------------------------------------------------------------
# Sigma-plane spots
# ------------------------------------------------------------------------------------------------

class SpotTable(nn.Module):
    """r square spots on the Sigma plane, laid out like detector regions (``lattice_with_cells(r, P, out_fill,
    out_arrangement)``), with sample indices relative to the plate box (``Ps x Ps`` crop, ``Ps = P * os``).

    Spot i covers ``S = (side * os)^2`` samples (all spots have the same size); its flat mode is
    ``s_i = 1/sqrt(S)`` there. ``project(u) = S^H u`` (mode amplitudes), ``energy(u)`` (power inside each spot),
    ``synth(w) = S w`` (field) and ``map(v)`` (value v_i on spot i, 0 elsewhere) act on plate-box crops.
    The projection gathers unique sample indices, so its backward is deterministic on the GPU too.
    """

    def __init__(self, cfg: OpticsConfig, count: int, device: DeviceLike = None):
        super().__init__()
        rects, cells = lattice_with_cells(int(count), int(cfg.P), cfg.out_fill, cfg.out_arrangement)
        h, w = rects[0].h, rects[0].w
        if any(r.h != h or r.w != w for r in rects):
            raise ValueError("Sigma-plane spots must all have the same size")
        os_ = int(cfg.oversample)
        Ps = int(cfg.plate_samples)
        R = len(rects)
        S = h * w * os_ * os_
        r0 = os_ * np.array([r.r0 for r in rects], dtype=np.int64)
        c0 = os_ * np.array([r.c0 for r in rects], dtype=np.int64)
        rows = r0[:, None] + np.arange(h * os_)[None, :]
        cols = c0[:, None] + np.arange(w * os_)[None, :]
        index = (rows[:, :, None] * Ps + cols[:, None, :]).reshape(R, S)
        gather = np.zeros(Ps * Ps, dtype=np.int64)
        gather[index.reshape(-1)] = np.repeat(np.arange(1, R + 1, dtype=np.int64), S)
        self.rects: List[Rect] = rects
        self.layout: CellLattice = cells
        self.count = R
        self.S = S
        self.Ps = Ps
        self.side = int(h)
        self.cell = int(cells.cell)
        self.amp = 1.0 / math.sqrt(S)
        dev = torch.device(device) if device is not None else None
        idx = torch.from_numpy(index.reshape(-1))
        gat = torch.from_numpy(gather)
        self.register_buffer("index", idx if dev is None else idx.to(dev), persistent=False)
        self.register_buffer("gather", gat if dev is None else gat.to(dev), persistent=False)

    def _spots(self, u: Tensor) -> Tensor:
        lead = u.shape[:-2]
        g = torch.index_select(u.reshape(*lead, self.Ps * self.Ps), -1, self.index)
        return g.view(*lead, self.count, self.S)

    def project(self, u: Tensor) -> Tensor:
        """Flat-mode amplitudes ``p_i = <s_i, u>`` (..., r) of a plate-box crop (..., Ps, Ps)."""
        return self._spots(u).sum(-1) * self.amp

    def energy(self, u: Tensor) -> Tensor:
        """Power inside each spot ``sum_{p in spot i} |u_p|^2`` (..., r), real (smooth, no abs)."""
        g = self._spots(u)
        if g.is_complex():
            return (g.real.square() + g.imag.square()).sum(-1)
        return g.square().sum(-1)

    def synth(self, w: Tensor) -> Tensor:
        """Field ``sum_i w_i s_i`` on the plate box (..., Ps, Ps) from spot amplitudes w (..., r)."""
        wp = torch.cat([w.new_zeros(*w.shape[:-1], 1), w * self.amp], dim=-1)
        return torch.index_select(wp, -1, self.gather).view(*w.shape[:-1], self.Ps, self.Ps)

    def map(self, values: Tensor) -> Tensor:
        """(Ps, Ps) map with ``values[i]`` on spot i and 0 elsewhere."""
        v = torch.cat([values.new_zeros(1), values.reshape(-1)])
        return v[self.gather.to(v.device)].view(self.Ps, self.Ps)


#: Modes per WFM sweep and block (random subset per sweep when a block has more), as owc.compile's default.
WFM_MAX_MODES = 256


def _stack_wfm(stack: PlateStack, inputs: Callable, targets: Callable, n_modes: int, sweeps: int, chunk: int,
               generator: Optional[torch.Generator]) -> List[Dict[str, float]]:
    """``wfm_sweeps`` on one PlateStack (ideal device, angular-spectrum gaps)."""
    prep = stack.prepare(None)
    gaps, wl = prep.gaps, prep.wavelength

    def seg(u: Tensor, a: Optional[Box], b: Optional[Box], i: int, adjoint: bool) -> Tensor:
        return boxed_propagate(stack.prop, u, a, b, gaps[i], wl, adjoint=adjoint)

    return wfm_sweeps(stack.phases, stack.P, stack.os, lambda: stack.prepare(None).plates, seg, inputs, targets,
                      n_modes, sweeps, chunk, max_modes=WFM_MAX_MODES, generator=generator)


# ------------------------------------------------------------------------------------------------
# SVDSystem
# ------------------------------------------------------------------------------------------------

class SVDSystem(ArchBase):
    """Encoder -> block 1 -> Sigma mask -> block 2 -> homodyne detector (architecture B; module docstring)."""

    arch = "B"

    def __init__(self, cfg: OpticsConfig, N: int, M: int, W: Any, rank: Optional[int] = None,
                 K1: Optional[int] = None, K2: Optional[int] = None, gaps1: Optional[Sequence[float]] = None,
                 gaps2: Optional[Sequence[float]] = None, device: DeviceLike = None,
                 generator: Optional[torch.Generator] = None, init: str = "random", init_scale: float = 1.0,
                 prefit: Optional[str] = None, prefit_steps: Optional[int] = None,
                 prefit_lr: Optional[float] = None, prefit_batch: Optional[int] = None,
                 prefit_weighted: bool = True, prefit_field: bool = True, align_phase: bool = True):
        super().__init__()
        if W is None:
            raise ValueError("architecture B needs the target matrix W: its singular values set the Sigma mask")
        if prefit is not None and prefit not in PREFIT_METHODS:
            raise ValueError(f"unknown prefit {prefit!r}; expected one of {PREFIT_METHODS}")
        self.cfg = cfg
        self.N = int(N)
        self.M = int(M)
        self.encoder = Encoder(cfg, self.N, device)
        self.detector = Detector(cfg, self.M, device)
        self.N_lift = self.encoder.N_lift
        dev = torch.device(device) if device is not None else torch.device("cpu")

        W_lift = self._lift_target(W)
        r_max = min(self.M, self.N)
        r = r_max if rank is None else int(rank)
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {r}")
        r = min(r, r_max)
        U, S, Vt = svd_target(W_lift, r)
        if not float(S[0]) > 0.0:
            raise ValueError("W has no non-zero singular value; architecture B cannot build a Sigma mask")
        self.rank = r

        K = int(cfg.K)
        K1 = K // 2 if K1 is None else int(K1)
        K2 = (K - K1) if K2 is None else int(K2)
        if K1 < 0 or K2 < 0:
            raise ValueError(f"K1 and K2 must be >= 0, got K1={K1}, K2={K2} (K={K})")
        g1, g2 = block_gaps(cfg, K1, K2, gaps1, gaps2)
        self.stack1 = PlateStack(cfg, K1, g1, device=device, init=init, init_scale=init_scale,
                                 generator=generator)
        self.stack2 = PlateStack(cfg, K2, g2, device=device, init=init, init_scale=init_scale,
                                 generator=generator)
        self.spots = SpotTable(cfg, r, dev)
        rdt = self._rdtype
        a = S / S[0]
        self.register_buffer("sigma", S.to(dev), persistent=True)               # float64, lifted target
        self.register_buffer("mask_amp", a.to(dev), persistent=True)            # a_i = sigma_i / sigma_1
        self.register_buffer("mask_crop", self.spots.map(a.to(dev)).to(rdt), persistent=False)
        self.register_buffer("spot_indicator", self.spots.map(torch.ones(r, dtype=torch.float64, device=dev))
                             .to(rdt), persistent=False)
        self.register_buffer("U", U.to(dev), persistent=False)                  # (M, r) float64
        self.register_buffer("Vt", Vt.to(dev), persistent=False)                # (r, N_lift) float64
        off, Ps = int(cfg.plate_offset), int(cfg.plate_samples)
        self.plate_box: Box = (off, off + Ps, off, off + Ps)
        self.prefit_cfg: Dict[str, Any] = {
            "method": prefit, "steps": prefit_steps, "lr": prefit_lr, "batch": prefit_batch,
            "weighted": bool(prefit_weighted), "field": bool(prefit_field), "align_phase": bool(align_phase),
        }
        self.prefit_info: Optional[Dict[str, Any]] = None

    def refresh_derived(self) -> None:
        """Recompute the non-persistent Sigma-plane mask map from the persistent ``mask_amp`` (call after
        ``load_state_dict``: owc.transfer rebuilds devices from their state, which is then authoritative)."""
        a = self.mask_amp.detach().to(torch.float64)
        self.mask_crop = self.spots.map(a).to(self.mask_crop.dtype)

    # ---- target ------------------------------------------------------------------------------------
    def _lift_target(self, W: Any) -> Tensor:
        """W (M, N) logical or (M, N_lift) lifted -> lifted target, float64 on the CPU."""
        Wt = torch.as_tensor(W).detach()
        if Wt.is_complex():
            raise ValueError("architecture B expects a real target matrix")
        Wt = Wt.to("cpu", torch.float64)
        if Wt.dim() != 2 or Wt.shape[0] != self.M:
            raise ValueError(f"W must be (M={self.M}, N={self.N}) or (M, N_lift={self.N_lift}), got "
                             f"{tuple(Wt.shape)}")
        if Wt.shape[1] == self.N_lift:
            return Wt
        if Wt.shape[1] == self.N:
            return self.encoder.target_lift(Wt)
        raise ValueError(f"W must have N={self.N} or N_lift={self.N_lift} columns, got {Wt.shape[1]}")

    # ---- protocol hooks ----------------------------------------------------------------------------
    def plate_stacks(self) -> List[PlateStack]:
        return [self.stack1, self.stack2]

    def _prepared(self, draw: Optional[DeviceDraw]) -> Tuple[PreparedStack, PreparedStack]:
        return (self.stack1.prepare(self._stack_draw(draw, 0)), self.stack2.prepare(self._stack_draw(draw, 1)))

    def _to_sigma(self, z: Tensor, gain: Optional[Tensor], prep1: PreparedStack) -> Tensor:
        """Field at the Sigma plane before the mask, on the plate box (..., Ps, Ps)."""
        u, box = self.encoder.forward_box(z, gain)
        u, box = self.stack1.apply_plates(u, prep1, box)
        return boxed_propagate(self.stack1.prop, u, box, self.plate_box, prep1.gaps[-1], prep1.wavelength)

    def _block2_read(self, u_sig: Tensor, prep2: PreparedStack, ref: Any, return_complex: bool) -> Tensor:
        """Block 2 from a Sigma-plane field on the plate box to the readout (last gap fused)."""
        u, box = self.stack2.apply_plates(u_sig, prep2, self.plate_box)
        d = prep2.gaps[-1]
        H = None if float(d) == 0.0 else self.stack2.prop.H_like(u, d, prep2.wavelength)
        return self.detector.read_propagated(u, box, H, ref_offset=ref, return_complex=return_complex)

    def _read(self, z: Tensor, gain: Optional[Tensor], prep: Tuple[PreparedStack, PreparedStack], ref: Any,
              return_complex: bool) -> Tensor:
        p1, p2 = prep
        return self._block2_read(self._to_sigma(z, gain, p1) * self.mask_crop, p2, ref, return_complex)

    def _trace(self, z: Tensor, gain: Optional[Tensor], prep: Tuple[PreparedStack, PreparedStack],
               ref: Any) -> Dict[str, Tensor]:
        p1, p2 = prep
        u0, box = self.encoder.forward_box(z, gain)
        e_in = u0.abs().pow(2).sum()
        u, box = self.stack1.apply_plates(u0, p1, box)
        us = boxed_propagate(self.stack1.prop, u, box, self.plate_box, p1.gaps[-1], p1.wavelength)
        inten = us.abs().pow(2)
        e_spots = (inten * self.spot_indicator).sum()
        e_mask = (inten * self.mask_crop.square()).sum()
        u, box = self.stack2.apply_plates(us * self.mask_crop, p2, self.plate_box)
        u_out = boxed_propagate(self.stack2.prop, u, box, None, p2.gaps[-1], p2.wavelength)
        c = self.detector(u_out, ref_offset=ref, return_complex=True)
        return {"in": e_in, "plane": u_out.abs().pow(2).sum(), "c2": c.abs().pow(2).sum(),
                "y2": c.real.pow(2).sum(), "sigma_spots": e_spots, "sigma_mask": e_mask}

    # ---- protocol ----------------------------------------------------------------------------------
    def field_out(self, z: Tensor, draw: Optional[DeviceDraw] = None) -> Tensor:
        """Field at the detector plane (..., n, n)."""
        gain, _ = self._enc_ref(draw)
        p1, p2 = self._prepared(draw)
        u = self._to_sigma(z, gain, p1) * self.mask_crop
        u, box = self.stack2.apply_plates(u, p2, self.plate_box)
        return boxed_propagate(self.stack2.prop, u, box, None, p2.gaps[-1], p2.wavelength)

    def sigma_field(self, z: Tensor, draw: Optional[DeviceDraw] = None, masked: bool = False) -> Tensor:
        """Field at the Sigma plane on the full (..., n, n) grid, before the mask (or after it if ``masked``;
        the mask is zero outside its spots, so the masked field vanishes outside the plate region)."""
        gain, _ = self._enc_ref(draw)
        p1, _ = self._prepared(draw)
        if masked:
            return embed_box(self._to_sigma(z, gain, p1) * self.mask_crop, self.plate_box, int(self.cfg.n))
        u, box = self.encoder.forward_box(z, gain)
        u, box = self.stack1.apply_plates(u, p1, box)
        return boxed_propagate(self.stack1.prop, u, box, None, p1.gaps[-1], p1.wavelength)

    def sigma_mask_full(self) -> Tensor:
        """Sigma-plane amplitude mask on the full (n, n) grid (a_i on spot i, 0 elsewhere)."""
        return embed_box(self.mask_crop, self.plate_box, int(self.cfg.n))

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable layout: common keys, both blocks' gaps, the Sigma plane and the pre-fit report."""
        cfg = self.cfg
        d = common_describe(self)
        s1, s2 = self.stack1.describe(), self.stack2.describe()
        a = self.mask_amp.detach().cpu().to(torch.float64)
        K1, K2 = self.stack1.K, self.stack2.K
        d.update({
            "K": int(K1 + K2),
            "K1": int(K1),
            "K2": int(K2),
            "gaps1": s1["gaps"],
            "gaps1_rel": s1["gaps_rel"],
            "gaps2": s2["gaps"],
            "gaps2_rel": s2["gaps_rel"],
            "gaps": s1["gaps"] + s2["gaps"],
            "gaps_rel": s1["gaps_rel"] + s2["gaps_rel"],
            "u_lim_over_nyquist": s1["u_lim_over_nyquist"] + s2["u_lim_over_nyquist"],
            "system_length": float(sum(s1["gaps"]) + sum(s2["gaps"])),
            "rank": int(self.rank),
            "sigma": [float(v) for v in self.sigma.detach().cpu().tolist()],
            "mask_amplitudes": [float(v) for v in a.tolist()],
            "sigma_spot_px": int(self.spots.side),
            "sigma_cell_px": int(self.spots.cell),
            "sigma_rects": [r.as_list() for r in self.spots.rects],
            "eta_pred": float((a ** 2).mean()),
            "eta_pred_isotropic": float((a ** 2).sum() / self.N_lift),
            "free_phases_per_weight": float((K1 + K2) * cfg.P ** 2) / float(self.M * self.N),
            "prefit": self.prefit_info,
        })
        return d

    def extra_repr(self) -> str:
        return (f"N={self.N}, M={self.M}, rank={self.rank}, K1={self.stack1.K}, K2={self.stack2.K}, "
                f"P={self.cfg.P}, n={self.cfg.n}")

    # ---- diagnostics -------------------------------------------------------------------------------
    @torch.no_grad()
    def block_modal_matrices(self, chunk: int = 64) -> Dict[str, Tensor]:
        """Ideal-device modal matrices with the current phases and quantisation blend (float64 / complex128, CPU):

        ``B1`` (r, N_lift) = ``S^H T_1 E`` (Sigma-spot mode amplitudes per input basis vector), ``E1`` (r, N_lift)
        power inside each spot per input, ``B2`` (M, r) = ``D T_2 S`` (detector amplitudes per spot mode).
        """
        dev, rdt, cdt = self._device, self._rdtype, self._cdtype
        r, NL, M = self.rank, self.N_lift, self.M
        chunk = max(1, int(chunk))
        p1, p2 = self._prepared(None)
        B1 = torch.empty(r, NL, dtype=cdt, device=dev)
        E1 = torch.empty(r, NL, dtype=rdt, device=dev)
        for j0 in range(0, NL, chunk):
            j1 = min(NL, j0 + chunk)
            z = torch.zeros(j1 - j0, NL, dtype=rdt, device=dev)
            z[torch.arange(j1 - j0, device=dev), torch.arange(j0, j1, device=dev)] = 1.0
            u = self._to_sigma(z, None, p1)
            B1[:, j0:j1] = self.spots.project(u).transpose(0, 1)
            E1[:, j0:j1] = self.spots.energy(u).transpose(0, 1)
        B2 = torch.empty(M, r, dtype=cdt, device=dev)
        for i0 in range(0, r, chunk):
            i1 = min(r, i0 + chunk)
            w = torch.zeros(i1 - i0, r, dtype=cdt, device=dev)
            w[torch.arange(i1 - i0, device=dev), torch.arange(i0, i1, device=dev)] = 1.0
            B2[:, i0:i1] = self._block2_read(self.spots.synth(w), p2, 0.0, True).transpose(0, 1)
        return {"B1": B1.to("cpu", torch.complex128), "E1": E1.to("cpu", torch.float64),
                "B2": B2.to("cpu", torch.complex128)}

    @torch.no_grad()
    def block_errors(self, chunk: int = 64) -> Dict[str, float]:
        """Fit quality of each block on its own sub-problem (ideal device; complex least squares, optimal
        complex scale, ``err = sqrt(1 - |<P, T>|^2 / (||P||^2 ||T||^2))``):

        * ``block1_err``: modal matrix ``B1 = S^H T_1 E`` vs ``V^T``; ``block1_err_w``: the mask-weighted,
          field-level objective of the pre-fit (``a * in-spot field`` vs ``a * sum_i (V^T z)_i s_i``, i.e. the
          modal error plus non-flat in-spot light, rows weighted by ``a_i``);
        * ``block2_err``: ``B2 = D T_2 S`` vs ``U``; ``block2_err_w``: columns weighted by ``a_i``;
        * ``block1_eta = ||B1||^2 / N_lift`` and ``block2_eta = ||B2||^2 / r``: power coupled into the target
          modes for isotropic inputs; ``block1_nonflat``: fraction of in-spot power in non-flat modes;
        * ``block1_scale`` / ``block2_scale``: the optimal complex scales ``beta_b`` (as ``|beta|`` and phase).
        """
        mm = self.block_modal_matrices(chunk)
        B1, E1, B2 = mm["B1"], mm["E1"], mm["B2"]
        Vt = self.Vt.detach().to("cpu", torch.float64)
        U = self.U.detach().to("cpu", torch.float64)
        a = self.mask_amp.detach().to("cpu", torch.float64)
        w2 = (a * a)[:, None]
        cross = complex((w2 * Vt * B1).sum())
        gg = float((w2 * Vt * Vt).sum())
        ff = float((w2 * E1).sum())
        e1w = math.sqrt(max(0.0, 1.0 - abs(cross) ** 2 / (gg * ff))) if gg > 0 and ff > 0 else 1.0
        b1 = complex((Vt * B1).sum()) / max(float((Vt * Vt).sum()), 1e-300)
        b2 = complex((U * B2).sum()) / max(float((U * U).sum()), 1e-300)
        e_spot = float(E1.sum())
        return {
            "block1_err": _corr_err(B1, Vt),
            "block1_err_w": e1w,
            "block2_err": _corr_err(B2, U),
            "block2_err_w": _corr_err(B2 * a[None, :], U * a[None, :]),
            "block1_eta": float(B1.abs().pow(2).sum()) / self.N_lift,
            "block2_eta": float(B2.abs().pow(2).sum()) / self.rank,
            "block1_nonflat": (1.0 - float(B1.abs().pow(2).sum()) / e_spot) if e_spot > 0 else float("nan"),
            "block1_scale_abs": abs(b1),
            "block1_scale_phase": math.atan2(b1.imag, b1.real),
            "block2_scale_abs": abs(b2),
            "block2_scale_phase": math.atan2(b2.imag, b2.real),
        }

    # ---- pre-fit -----------------------------------------------------------------------------------
    def _sampler(self, X_train: Optional[Tensor], ccfg: CompileConfig,
                 gen: torch.Generator) -> Tuple[Callable[[int], Tensor], bool]:
        """Input batches like the compile's: lifted activations (activation objective) or lifted N(0, I)."""
        dev, rdt = self._device, self._rdtype
        use_act = X_train is not None and ccfg.objective == "activation"
        if use_act:
            X = torch.as_tensor(X_train).detach()
            if X.shape[-1] != self.N:
                raise ValueError(f"X_train must have N={self.N} columns, got {tuple(X.shape)}")
            X = X.reshape(-1, self.N)

            def sample(B: int) -> Tensor:
                idx = torch.randint(X.shape[0], (B,), generator=gen)
                return self.lift(X[idx.to(X.device)].to(device=dev, dtype=rdt))
        else:
            def sample(B: int) -> Tensor:
                x = torch.randn(B, self.N, generator=gen, dtype=torch.float64)
                return self.lift(x.to(device=dev, dtype=rdt))
        return sample, use_act

    def _block1_loss(self, z: Tensor, t: Tensor, w2: Tensor, field: bool) -> Tensor:
        """``1 - |<G, F>|^2 / (||G||^2 ||F||^2)``: masked in-spot field F vs the ideal ``G = a sum_i t_i s_i``."""
        u = self._to_sigma(z, None, self.stack1.prepare(None))
        p = self.spots.project(u)
        cross = (w2 * t * p).sum()
        gg = (w2 * t * t).sum()
        ff = (w2 * self.spots.energy(u)).sum() if field else (w2 * (p.real.square() + p.imag.square())).sum()
        num = cross.real.square() + cross.imag.square()
        return 1.0 - num / (gg * ff + torch.finfo(gg.dtype).tiny)

    def _block2_loss(self, w: Tensor, U: Tensor) -> Tensor:
        """``1 - |<T, c>|^2 / (||T||^2 ||c||^2)`` for spot inputs ``w`` -> detector amplitudes c, ``T = w U^T``."""
        c = self._block2_read(self.spots.synth(w.to(self._cdtype)), self.stack2.prepare(None), 0.0, True)
        tt = w @ U.T
        cross = (tt * c).sum()
        num = cross.real.square() + cross.imag.square()
        den = tt.square().sum() * (c.real.square() + c.imag.square()).sum()
        return 1.0 - num / (den + torch.finfo(den.dtype).tiny)

    def _adam_prefit(self, sample: Callable[[int], Tensor], steps: int, lr: float, batch: int,
                     ccfg: CompileConfig, weighted: bool, field: bool) -> List[Dict[str, float]]:
        params = [s.phases for s in (self.stack1, self.stack2) if s.K > 0]
        if not params or steps <= 0:
            return []
        rdt = self._rdtype
        opt = torch.optim.Adam(params, lr=lr)
        a = self.mask_amp.to(rdt)
        w2 = a * a if weighted else torch.ones_like(a)
        V = self.Vt.to(rdt).T                                   # (N_lift, r)
        U = self.U.to(rdt)                                      # (M, r)
        hist: List[Dict[str, float]] = []
        every = max(1, steps // 10)
        for step in range(int(steps)):
            f = _lr_factor(step, steps, int(ccfg.warmup_steps), float(ccfg.lr_final_frac))
            for grp in opt.param_groups:
                grp["lr"] = lr * f
            z = sample(batch)
            with torch.no_grad():
                t = z @ V
                w = t * a if weighted else t
            losses: Dict[str, Tensor] = {}
            if self.stack1.K > 0:
                losses["block1_loss"] = self._block1_loss(z, t, w2, field)
            if self.stack2.K > 0:
                losses["block2_loss"] = self._block2_loss(w, U)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % every == 0 or step == steps - 1:
                hist.append({"step": step, **{k: float(v.detach()) for k, v in losses.items()}})
        return hist

    @torch.no_grad()
    def _wfm_prefit(self, sweeps: int, chunk: int, weighted: bool,
                    generator: Optional[torch.Generator]) -> Dict[str, List[Dict[str, float]]]:
        """Wavefront matching of both blocks (module docstring): block 1 maps the input basis b_j to the
        Sigma-plane fields ``sum_i a_i^2 V^T_ij s_i``, block 2 maps the spot modes s_i to the detector fields
        ``a_i^2 sum_m U_mi r_m`` (``a_i^2 -> 1`` if not ``weighted``). The ``a_i^2`` weights make the summed
        overlaps the trace fidelity ``Re tr(C_target^H C)`` of the composed system for ideal partner blocks."""
        dev, rdt, cdt = self._device, self._rdtype, self._cdtype
        a = self.mask_amp.to(dev, torch.float64)
        w2 = (a * a) if weighted else torch.ones_like(a)
        Vt = self.Vt.to(dev, torch.float64)
        U = self.U.to(dev, torch.float64)
        NL, r = self.N_lift, self.rank
        b0, b1, c0, c1 = self.plate_box

        def unit(idx: Tensor, size: int, dtype: torch.dtype) -> Tensor:
            e = torch.zeros(idx.numel(), size, dtype=dtype, device=dev)
            e[torch.arange(idx.numel(), device=dev), idx.to(dev)] = 1.0
            return e

        def in1(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            return self.encoder.forward_box(unit(idx, NL, rdt))

        def tg1(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            coef = (Vt[:, idx.to(dev)] * w2[:, None]).T.to(cdt)       # (modes, r): target spot amplitudes
            return self.spots.synth(coef), self.plate_box

        def in2(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            return self.spots.synth(unit(idx, r, cdt)), self.plate_box

        def tg2(idx: Tensor) -> Tuple[Tensor, Optional[Box]]:
            i = idx.to(dev)
            coef = (U[:, i] * w2[i][None, :]).T.to(cdt)               # (modes, M): target detector amplitudes
            full = self.detector.adjoint(coef)                        # sum_m coef_m r_m (inside the plate box)
            return full[..., b0:b1, c0:c1].contiguous(), self.plate_box

        return {"block1": _stack_wfm(self.stack1, in1, tg1, NL, sweeps, chunk, generator),
                "block2": _stack_wfm(self.stack2, in2, tg2, r, sweeps, chunk, generator)}

    @staticmethod
    def _wfm_records(wfm: Dict[str, List[Dict[str, float]]]) -> List[Dict[str, Any]]:
        """Per-sweep records for ``owc.compile`` (``fidelity`` = product of the two blocks' fidelities)."""
        b1, b2 = wfm.get("block1") or [], wfm.get("block2") or []
        out: List[Dict[str, Any]] = []
        for s in range(max(len(b1), len(b2))):
            f1 = b1[s]["fidelity"] if s < len(b1) else 1.0
            f2 = b2[s]["fidelity"] if s < len(b2) else 1.0
            out.append({"sweep": s + 1, "fidelity_block1": f1, "fidelity_block2": f2, "fidelity": f1 * f2})
        return out

    def _set_target(self, W_target: Any, log: Callable[..., Any]) -> Tensor:
        """Take U, V^T from the SVD of ``W_target`` (lifted or logical); returns the lifted target (CPU f64)."""
        dev = self._device
        if W_target is None:
            U = self.U.detach().cpu()
            Vt = self.Vt.detach().cpu()
            S = self.sigma.detach().cpu()
            return (U * S[None, :]) @ Vt
        W_lift = self._lift_target(W_target)
        U, S, Vt = svd_target(W_lift, self.rank)
        a_new = S / S[0] if float(S[0]) > 0 else torch.zeros_like(S)
        dev_max = float((a_new - self.mask_amp.detach().cpu()).abs().max())
        if dev_max > 1e-6:
            log(f"arch B prepare: target spectrum differs from the Sigma mask (max |delta a| = {dev_max:.3g}); "
                f"keeping the mask built at construction")
        self.U = U.to(dev)
        self.Vt = Vt.to(dev)
        return W_lift

    def wfm_init(self, W_target: Any = None, ccfg: Optional[CompileConfig] = None,
                 generator: Optional[torch.Generator] = None,
                 log: Optional[Callable[..., Any]] = print) -> List[Dict[str, Any]]:
        """``owc.compile`` hook for ``init="wfm"`` (called after ``prepare``).

        ``prepare`` already runs the block wavefront matching before its Adam stage when ``ccfg.init == "wfm"``,
        so this returns those records and leaves the plates alone. If ``prepare`` ran with an explicit method
        without WFM, nothing is done. Otherwise (``prepare`` not run) it runs the block WFM now (continuous
        phases, beta restored) followed by the global-phase alignment.
        """
        log = log if log is not None else (lambda *a, **k: None)
        info = self.prefit_info
        if info is not None:
            if info.get("wfm") is not None:
                return self._wfm_records(info["wfm"])
            log(f"arch B wfm_init: prepare() used prefit {info.get('method')!r}; WFM skipped")
            return []
        ccfg = ccfg if ccfg is not None else CompileConfig()
        W_lift = self._set_target(W_target, log)
        betas = [s.beta for s in self.plate_stacks()]
        self.set_quant_beta(0.0)
        try:
            wfm = self._wfm_prefit(int(ccfg.wfm_iters), int(ccfg.probe_chunk), self.prefit_cfg["weighted"],
                                   generator)
            if self.prefit_cfg["align_phase"]:
                gen = torch.Generator().manual_seed(int(ccfg.seed) * 7919 + 17)
                sample, _ = self._sampler(None, ccfg, gen)
                self._align_phase(sample, W_lift, max(4 * int(ccfg.batch), 128), int(ccfg.batch))
        finally:
            for s, b in zip(self.plate_stacks(), betas):
                s.beta = b
        return self._wfm_records(wfm)

    @torch.no_grad()
    def _align_phase(self, sample: Callable[[int], Tensor], W_lift: Tensor, n_samples: int,
                     batch: int) -> Optional[Dict[str, float]]:
        """Add the constant phase phi0 to the last plate so that ``Re(e^{i phi0} c)`` is the best positively
        scaled real fit of ``t = W_lift z``: least squares ``t ~ alpha Re(c) + gamma Im(c)`` gives
        ``phi0 = atan2(-gamma, alpha)``. A constant on a plate's phases multiplies the whole output by
        ``e^{i phi0}`` (the aperture blocks every other path), so this is exactly a global phase of C."""
        target = None
        for st in (self.stack2, self.stack1):
            if st.K > 0:
                target = st
                break
        if target is None:
            return None
        dev, rdt = self._device, self._rdtype
        Wl = W_lift.to(dev, rdt)
        acc = torch.zeros(6, dtype=torch.float64)
        done = 0
        while done < n_samples:
            b = min(batch, n_samples - done)
            z = sample(b)
            c = self.forward(z, return_complex=True)
            t = (z @ Wl.T).to(torch.float64)
            cr, ci = c.real.to(torch.float64), c.imag.to(torch.float64)
            acc += torch.stack([(cr * cr).sum(), (cr * ci).sum(), (ci * ci).sum(), (cr * t).sum(),
                                (ci * t).sum(), (t * t).sum()]).cpu()
            done += b
        a11, a12, a22, b1, b2, tt = acc.tolist()
        det = a11 * a22 - a12 * a12
        if not (det > 1e-12 * max(a11 * a22, 1e-300)) or tt <= 0.0:
            return None
        alpha = (a22 * b1 - a12 * b2) / det
        gamma = (a11 * b2 - a12 * b1) / det
        phi0 = math.atan2(-gamma, alpha)
        err_before = math.sqrt(max(0.0, 1.0 - (b1 * b1 / a11) / tt)) if a11 > 0 else 1.0
        err_after = math.sqrt(max(0.0, 1.0 - (alpha * b1 + gamma * b2) / tt))
        target.phases.data[target.K - 1] += phi0
        return {"phi0": phi0, "real_fit_err_before": err_before, "real_fit_err_after": err_after}

    def prepare(self, W_target: Any = None, X_train: Optional[Tensor] = None,
                ccfg: Optional[CompileConfig] = None, log: Optional[Callable[..., Any]] = print) -> None:
        """Block pre-fit (module docstring): optional WFM, Adam on each block, global-phase alignment.

        ``W_target``: the lifted target (M, N_lift) or the logical W (M, N); its SVD supplies U and V^T. The
        Sigma mask (built from W at construction, the physical device) is kept; a different spectrum is
        reported in the log. ``X_train`` (n, N) is used for the activation objective. Overwrites the phases;
        records ``prefit_info`` (also in ``describe()``).
        """
        ccfg = ccfg if ccfg is not None else CompileConfig()
        log = log if log is not None else (lambda *a, **k: None)
        t0 = time.perf_counter()
        W_lift = self._set_target(W_target, log)

        pc = self.prefit_cfg
        method = pc["method"] or ("wfm+adam" if ccfg.init == "wfm" else "adam")
        steps = int(pc["steps"]) if pc["steps"] is not None else int(ccfg.steps) // 2
        lr = float(pc["lr"]) if pc["lr"] is not None else float(ccfg.lr)
        batch = int(pc["batch"]) if pc["batch"] is not None else int(ccfg.batch)
        gen = torch.Generator().manual_seed(int(ccfg.seed) * 7919 + 17)
        sample, use_act = self._sampler(X_train, ccfg, gen)

        betas = [s.beta for s in self.plate_stacks()]
        self.set_quant_beta(0.0)
        info: Dict[str, Any] = {"method": method, "steps": steps if "adam" in method else 0, "lr": lr,
                                "batch": batch, "weighted": pc["weighted"], "field": pc["field"],
                                "inputs": "activations" if use_act else "gaussian"}
        try:
            info["before"] = self.block_errors(ccfg.probe_chunk)
            if "wfm" in method:
                info["wfm"] = self._wfm_prefit(int(ccfg.wfm_iters), int(ccfg.probe_chunk), pc["weighted"],
                                               torch.Generator().manual_seed(int(ccfg.seed) * 7919 + 29))
                info["after_wfm"] = self.block_errors(ccfg.probe_chunk)
            if "adam" in method:
                info["history"] = self._adam_prefit(sample, steps, lr, batch, ccfg, pc["weighted"], pc["field"])
            if pc["align_phase"]:
                info["align"] = self._align_phase(sample, W_lift, max(4 * batch, 128), batch)
            info["after"] = self.block_errors(ccfg.probe_chunk)
        finally:
            for s, b in zip(self.plate_stacks(), betas):
                s.beta = b
        info["time_s"] = time.perf_counter() - t0
        self.prefit_info = info
        bf, af = info["before"], info["after"]
        al = info.get("align") or {}
        log(f"arch B prefit ({method}, {info['steps']} steps, {info['inputs']}): "
            f"block1 err {bf['block1_err']:.4f} -> {af['block1_err']:.4f} (weighted {bf['block1_err_w']:.4f} -> "
            f"{af['block1_err_w']:.4f}), block2 err {bf['block2_err']:.4f} -> {af['block2_err']:.4f} "
            f"(weighted {bf['block2_err_w']:.4f} -> {af['block2_err_w']:.4f}); real-part fit "
            f"{al.get('real_fit_err_before', float('nan')):.4f} -> {al.get('real_fit_err_after', float('nan')):.4f}; "
            f"{info['time_s']:.1f} s")
