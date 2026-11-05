"""Architecture A (multi-plate diffractive) and the system protocol shared by every architecture.

Architecture A is ``owc.system.OpticalSystem`` (encoder -> K free phase plates -> homodyne detector, plan
section 4). This module registers it and holds what architectures B and D share with it:

* ``build_multiplate``: constructor used by the registry (``owc.archs.build_system("A", ...)``).
* ``PROTOCOL_METHODS`` / ``PROTOCOL_ATTRS`` / ``missing_protocol``: the OpticalSystem protocol of DESIGN.md
  section 3 (``lift, target_lift, forward(z, draw, return_complex), field_out, effective_matrix,
  efficiency, phase_parameters, set_quant_beta, set_grad_checkpoint, quantized_levels, describe`` plus
  ``plate_stacks``), so the compiler, noise and runner code can treat every architecture alike.
* ``ArchBase``: an ``nn.Module`` base class that implements the protocol methods that depend only on
  ``plate_stacks()`` and on two architecture hooks:

  - ``_prepared(draw)``: everything a forward pass needs for one device draw (plate transmissions, gaps),
    computed once per call so that a probe loop builds the plates once;
  - ``_read(z, gain, prepared, ref, return_complex)``: lifted inputs (..., N_lift) -> readout (..., M);
  - ``_trace(z, gain, prepared, ref)``: per-chunk power budget for ``efficiency`` (no grad).

  With them ``forward``, ``effective_matrix`` (batched unit-vector probes ``z = e_j``, DESIGN.md section 1)
  and ``efficiency`` have one implementation for B and D, identical in semantics to ``OpticalSystem``.
* ``boxed_propagate``: angular-spectrum propagation of a field that lives on a box of the n x n grid
  (``owc.propagate.propagate_segment``), with the zero-gap identity and the adjoint direction.
* ``common_describe``: the layout keys every architecture reports (same names as ``OpticalSystem.describe``).
* ``wfm_sweeps``: wavefront matching (multi-plane light conversion design) of one chain of phase plates with
  an arbitrary linear propagation between them (angular spectrum for B's blocks, lenses for D).

Conventions are those of DESIGN.md section 1: lifted inputs z, complex mode amplitudes ``c = C z``,
outputs ``y = Re(c)``, ``W_opt = Re(C)`` (M x N_lift), efficiency ``eta = E||c||^2 / E||u0||^2`` etc.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import OpticsConfig
from ..propagate import Propagator, propagate_segment
from ..system import DeviceDraw, OpticalSystem, PlateStack

__all__ = [
    "ARCHS",
    "ARCH_ALIASES",
    "PARAM_KEYS",
    "canonical_arch",
    "MultiPlateSystem",
    "build_multiplate",
    "PROTOCOL_METHODS",
    "PROTOCOL_ATTRS",
    "missing_protocol",
    "ArchBase",
    "Box",
    "boxed_propagate",
    "embed_box",
    "common_describe",
    "wfm_sweeps",
]

Box = Tuple[int, int, int, int]          # (r0, r1, c0, c1) on the n x n grid
DeviceLike = Union[str, torch.device, None]

#: Architecture A is the core OpticalSystem itself (no subclass, so ``type(system) is OpticalSystem``).
MultiPlateSystem = OpticalSystem

#: Registered architecture letters (plan section 4).
ARCHS: Tuple[str, ...] = ("A", "B", "C", "D")
#: Accepted spellings (case-insensitive) -> letter.
ARCH_ALIASES: Dict[str, str] = {
    "a": "A", "multiplate": "A", "multi-plate": "A", "diffractive": "A",
    "b": "B", "svd": "B", "svd-split": "B",
    "c": "C", "lowrank": "C", "low-rank": "C", "lowrank+residual": "C",
    "d": "D", "fourier": "D", "4f": "D",
}
#: ``arch_params`` keys understood by architecture A (none).
PARAM_KEYS: frozenset = frozenset()


def canonical_arch(arch: str) -> str:
    """Architecture letter for ``arch`` ("A".."D" or an alias such as "svd", "fourier"); ValueError if unknown."""
    key = str(arch).strip().lower()
    if key not in ARCH_ALIASES:
        raise ValueError(f"unknown architecture {arch!r}; expected one of {list(ARCHS)} or "
                         f"{sorted(k for k in ARCH_ALIASES if len(k) > 1)}")
    return ARCH_ALIASES[key]


#: Methods every architecture's system implements (DESIGN.md section 3 "the protocol every arch implements").
PROTOCOL_METHODS: Tuple[str, ...] = (
    "lift", "target_lift", "forward", "field_out", "effective_matrix", "efficiency", "phase_parameters",
    "set_quant_beta", "set_grad_checkpoint", "quantized_levels", "describe", "plate_stacks",
)
#: Attributes every architecture's system exposes.
PROTOCOL_ATTRS: Tuple[str, ...] = ("cfg", "N", "M", "N_lift", "arch")


def missing_protocol(system: Any) -> List[str]:
    """Names of protocol methods/attributes that ``system`` lacks (empty list = conforming)."""
    out = [m for m in PROTOCOL_METHODS if not callable(getattr(system, m, None))]
    out += [a for a in PROTOCOL_ATTRS if not hasattr(system, a)]
    return out


def build_multiplate(cfg: OpticsConfig, M: int, N: int, device: DeviceLike = None,
                     generator: Optional[torch.Generator] = None, init: str = "random",
                     init_scale: float = 1.0) -> OpticalSystem:
    """Architecture A: ``OpticalSystem(cfg, N, M, ...)`` (note the (M, N) order of the registry)."""
    return OpticalSystem(cfg, int(N), int(M), device=device, generator=generator, init=init,
                         init_scale=init_scale)


# ------------------------------------------------------------------------------------------------
# boxed propagation helpers
# ------------------------------------------------------------------------------------------------

def embed_box(u: Tensor, box: Optional[Box], n: int) -> Tensor:
    """Zero-pad a crop living on ``box`` to the full (..., n, n) grid (``None`` = already full)."""
    if box is None:
        return u
    r0, r1, c0, c1 = (int(v) for v in box)
    if (r0, r1, c0, c1) == (0, n, 0, n):
        return u
    return F.pad(u, (c0, n - c1, r0, n - r1))


def _same_box(a: Optional[Box], b: Optional[Box], n: int) -> bool:
    full = (0, n, 0, n)
    a = full if a is None else tuple(int(v) for v in a)
    b = full if b is None else tuple(int(v) for v in b)
    return a == b


def boxed_propagate(prop: Propagator, u: Tensor, in_box: Optional[Box], out_box: Optional[Box], d: float,
                    wavelength: Optional[float] = None, adjoint: bool = False) -> Tensor:
    """Propagate a field living on ``in_box`` by ``d`` metres and return it on ``out_box`` (``None`` = full grid).

    ``crop_out( P(d) pad_in(u) )`` with the band-limited angular spectrum ``P(d)`` of ``prop`` (DESIGN.md
    section 1); ``adjoint=True`` applies ``crop_out( P(d)^dagger pad_in(u) )`` (``conj(H)``), the adjoint of the
    forward map with the boxes swapped. ``d == 0`` is the exact identity (no band projection, only re-boxing),
    as in ``owc.system.PlateStack``. Differentiable (memory-lean ``propagate_segment``).
    """
    n = prop.n
    if float(d) == 0.0:
        if _same_box(in_box, out_box, n):
            return u
        full = embed_box(u, in_box, n)
        if out_box is None:
            return full
        r0, r1, c0, c1 = (int(v) for v in out_box)
        return full[..., r0:r1, c0:c1].contiguous()
    H = prop.H_like(u, d, wavelength)
    if adjoint:
        H = H.conj()
    return propagate_segment(u, H, n, in_box, out_box)


# ------------------------------------------------------------------------------------------------
# wavefront matching
# ------------------------------------------------------------------------------------------------

#: mode indices (1-D long tensor) -> (field crop, box) at the chain's input or output plane
FieldFn = Callable[[Tensor], Tuple[Tensor, Optional[Box]]]
#: (field, from_box, to_box, gap index i, adjoint) -> field: propagation through gap/lens i (i = 0..K), or the
#: adjoint of that map (field given on the output side, returned on the input side) when ``adjoint``
SegFn = Callable[[Tensor, Optional[Box], Optional[Box], int, bool], Tensor]


@torch.no_grad()
def wfm_sweeps(phases: Tensor, P: int, oversample: int, plates_fn: Callable[[], Sequence[Any]], seg: SegFn,
               inputs: FieldFn, targets: FieldFn, n_modes: int, sweeps: int, chunk: int,
               max_modes: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> List[Dict[str, float]]:
    """Wavefront matching of a chain ``gap_0, plate_0, gap_1, ..., plate_{K-1}, gap_K``, in place on ``phases``.

    Mode j has input field ``b_j = inputs([j])`` and target output field ``o_j = targets([j])``. For plate k let
    ``v_j`` be the field incident on it (through plates < k) and ``g_j`` the target propagated backwards to
    just after it (adjoint gaps and ``conj(t)`` of plates > k). Then ``<o_j, u_j> = sum_x conj(g_j) t_k v_j``
    for the output ``u_j``, which is linear in ``t_k = exp(i phi_k)``. The update

        phi_k(pixel) = -arg sum_{x in pixel} sum_j conj(g_j(x)) v_j(x)

    (sum over the ``os x os`` samples of each plate pixel) maximises ``Re sum_j <o_j, u_j>`` over that plate:
    exact coordinate ascent with one common output phase for all modes, the "common" rule of
    ``owc.compile.wavefront_matching`` (Hashimoto et al. 2005; Fontaine et al. 2019). Sweeps alternate
    direction without repeating the turnaround plate. With ``max_modes < n_modes`` each sweep uses a random
    subset of that size (``generator``). ``plates_fn()`` returns the current plates (``.t``, ``.box``) and
    must reflect ``phases`` (it is called after every update). Pixels that receive no light keep their phase.
    Returns one record per sweep: ``objective = sum_j Re <o_j, u_j>`` after the sweep and
    ``fidelity = objective / sum_j ||o_j||`` (1 when every output equals its normalised target).
    """
    K = int(phases.shape[0])
    if K == 0 or n_modes <= 0 or sweeps <= 0:
        return []
    chunk = max(1, int(chunk))
    recs: List[Dict[str, float]] = []
    last_k: Optional[int] = None
    for it in range(int(sweeps)):
        if max_modes is not None and n_modes > int(max_modes):
            sel = torch.randperm(n_modes, generator=generator)[:int(max_modes)].sort().values
        else:
            sel = torch.arange(n_modes)
        order = list(range(K)) if it % 2 == 0 else list(range(K - 1, -1, -1))
        if order and order[0] == last_k and K > 1:
            order = order[1:]
        tnorm = 0.0
        objective = 0.0
        for pos, k in enumerate(order):
            plates = list(plates_fn())
            S: Optional[Tensor] = None
            for c0 in range(0, int(sel.numel()), chunk):
                idx = sel[c0:c0 + chunk]
                u, box = inputs(idx)
                for i in range(k):
                    u = seg(u, box, plates[i].box, i, False) * plates[i].t
                    box = plates[i].box
                v = seg(u, box, plates[k].box, k, False)
                g, gbox = targets(idx)
                if pos == 0:
                    tnorm += float(g.reshape(g.shape[0], -1).abs().pow(2).sum(-1).sqrt().sum())
                g = seg(g, gbox, plates[K - 1].box, K, True)
                for i in range(K - 1, k, -1):
                    g = seg(g * plates[i].t.conj(), plates[i].box, plates[i - 1].box, i, True)
                s = (g.conj() * v).reshape(-1, *v.shape[-2:]).sum(0)
                S = s if S is None else S + s
            assert S is not None
            r0, r1, c0_, c1 = plates[k].box
            if (r1 - r0, c1 - c0_) != (P * oversample, P * oversample):
                raise ValueError("wavefront matching needs nominal (unmoved) plates")
            Spix = S.reshape(P, oversample, P, oversample).sum(dim=(1, 3))
            old = phases.data[k]
            new = torch.where(Spix.abs() > 0, -torch.angle(Spix), old.to(Spix.real.dtype))
            phases.data[k] = new.to(old.dtype)
            objective = float(Spix.abs().sum())
            last_k = k
        recs.append({"objective": objective, "norm": tnorm,
                     "fidelity": objective / tnorm if tnorm > 0 else float("nan")})
    return recs


# ------------------------------------------------------------------------------------------------
# describe
# ------------------------------------------------------------------------------------------------

def common_describe(system: Any) -> Dict[str, Any]:
    """Layout keys shared by all architectures (same names and meaning as ``OpticalSystem.describe``)."""
    cfg = system.cfg
    enc, det = system.encoder, system.detector
    return {
        "arch": system.arch,
        "n": int(cfg.n),
        "dx": float(cfg.dx),
        "pitch": float(cfg.pitch),
        "pitch_wl": float(cfg.pitch_wl),
        "wavelength": float(cfg.wavelength),
        "P": int(cfg.P),
        "oversample": int(cfg.oversample),
        "pad_factor": int(cfg.pad_factor),
        "plate_offset": int(cfg.plate_offset),
        "plate_samples": int(cfg.plate_samples),
        "d_unit": float(cfg.d_unit),
        "band_limit": bool(cfg.band_limit),
        "aperture": cfg.aperture,
        "dtype": cfg.dtype,
        "N": int(system.N),
        "M": int(system.M),
        "N_lift": int(system.N_lift),
        "levels": int(cfg.levels),
        "encoding": cfg.encoding,
        "pair_layout": cfg.pair_layout if cfg.encoding == "pair" else None,
        "in_arrangement": cfg.in_arrangement,
        "out_arrangement": cfg.out_arrangement,
        "in_fill": float(cfg.in_fill),
        "out_fill": float(cfg.out_fill),
        "ref_phase": float(cfg.ref_phase),
        "macro_px": int(enc.macro_hw[0]),
        "macro_px_w": int(enc.macro_hw[1]),
        "cell_px": int(enc.cell),
        "det_px": int(det.side),
        "det_cell_px": int(det.cell),
        "enc_rects": [r.as_list() for r in enc.rects],
        "det_rects": [r.as_list() for r in det.rects],
    }


# ------------------------------------------------------------------------------------------------
# protocol base class
# ------------------------------------------------------------------------------------------------

class ArchBase(nn.Module):
    """Protocol implementation shared by the multi-stack architectures (B, D).

    Subclasses set ``cfg, N, M, N_lift, encoder, detector`` and implement ``plate_stacks``, ``_prepared``,
    ``_read``, ``_trace`` and ``field_out``. Everything else follows DESIGN.md section 3 exactly as
    ``OpticalSystem`` does: ``enc_gain`` multiplies the z columns, ``ref_offset`` goes to the detector, and
    ``effective_matrix`` is built from batched unit-vector probes with the plates computed once per call.
    """

    arch: str = "?"

    # ---- hooks ----------------------------------------------------------------------------------
    def plate_stacks(self) -> List[PlateStack]:
        raise NotImplementedError

    def _prepared(self, draw: Optional[DeviceDraw]) -> Any:
        raise NotImplementedError

    def _read(self, z: Tensor, gain: Optional[Tensor], prepared: Any, ref: Any,
              return_complex: bool) -> Tensor:
        raise NotImplementedError

    def _trace(self, z: Tensor, gain: Optional[Tensor], prepared: Any, ref: Any) -> Dict[str, Tensor]:
        """Power budget of one chunk: dict of scalar tensors ``in`` (||u0||^2), ``plane`` (||u_out||^2),
        ``c2`` (||c||^2), ``y2`` (||Re c||^2) and optional extra powers (reported as ``eta_<key>``)."""
        raise NotImplementedError

    # ---- dtype / device ---------------------------------------------------------------------------
    @property
    def _cdtype(self) -> torch.dtype:
        return self.encoder.amp.dtype

    @property
    def _rdtype(self) -> torch.dtype:
        return torch.float64 if self._cdtype == torch.complex128 else torch.float32

    @property
    def _device(self) -> torch.device:
        return self.encoder.amp.device

    @staticmethod
    def _enc_ref(draw: Optional[DeviceDraw]) -> Tuple[Optional[Tensor], Any]:
        if draw is None:
            return None, 0.0
        return draw.enc_gain, draw.ref_offset

    @staticmethod
    def _stack_draw(draw: Optional[DeviceDraw], i: int) -> Optional[DeviceDraw]:
        return None if draw is None else draw.for_stack(i)

    # ---- protocol ---------------------------------------------------------------------------------
    def lift(self, x: Tensor) -> Tensor:
        return self.encoder.lift(x)

    def target_lift(self, W: Tensor) -> Tensor:
        return self.encoder.target_lift(W)

    def forward(self, z: Tensor, draw: Optional[DeviceDraw] = None, return_complex: bool = False) -> Tensor:
        """Lifted inputs z (..., N_lift) -> outputs (..., M): ``Re(c)``, or ``c`` if ``return_complex``."""
        gain, ref = self._enc_ref(draw)
        return self._read(z, gain, self._prepared(draw), ref, return_complex)

    @torch.no_grad()
    def effective_matrix(self, draw: Optional[DeviceDraw] = None, complex: bool = False,
                         chunk: int = 64) -> Tensor:
        """``W_opt`` (M, N_lift) real, or ``C`` complex: column j is the readout for ``z = e_j`` (scaled by
        ``draw.enc_gain[j]`` if given). Plates are computed once per call, ``chunk`` probes per batch."""
        gain, ref = self._enc_ref(draw)
        prep = self._prepared(draw)
        dev = self._device
        C = torch.empty(self.M, self.N_lift, dtype=self._cdtype, device=dev)
        chunk = max(1, int(chunk))
        for j0 in range(0, self.N_lift, chunk):
            j1 = min(self.N_lift, j0 + chunk)
            z = torch.zeros(j1 - j0, self.N_lift, dtype=self._rdtype, device=dev)
            z[torch.arange(j1 - j0, device=dev), torch.arange(j0, j1, device=dev)] = 1.0
            C[:, j0:j1] = self._read(z, gain, prep, ref, True).transpose(0, 1)
        return C if complex else C.real.contiguous()

    @torch.no_grad()
    def efficiency(self, z: Tensor, draw: Optional[DeviceDraw] = None, chunk: int = 64) -> Dict[str, float]:
        """Optical efficiencies over the input batch z (B, N_lift) (DESIGN.md section 1):
        ``eta = E||c||^2 / E||u0||^2``, ``eta_signal = E||y||^2 / E||u0||^2``,
        ``eta_plane = E||u_out||^2 / E||u0||^2`` (``0 <= eta_signal <= eta <= eta_plane <= 1``), plus the
        architecture's extra intermediate powers as ``eta_<name>``."""
        if z.dim() == 1:
            z = z[None]
        gain, ref = self._enc_ref(draw)
        prep = self._prepared(draw)
        acc: Dict[str, float] = {}
        chunk = max(1, int(chunk))
        for i in range(0, z.shape[0], chunk):
            parts = self._trace(z[i:i + chunk], gain, prep, ref)
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach().to(torch.float64).item())
        e_in = acc.pop("in", 0.0)
        main = {"eta": acc.pop("c2", 0.0), "eta_signal": acc.pop("y2", 0.0), "eta_plane": acc.pop("plane", 0.0)}
        main.update({f"eta_{k}": v for k, v in acc.items()})
        if e_in <= 0.0:
            return {k: float("nan") for k in main}
        return {k: v / e_in for k, v in main.items()}

    def phase_parameters(self) -> List[nn.Parameter]:
        return [s.phases for s in self.plate_stacks()]

    def set_quant_beta(self, beta: float) -> None:
        for s in self.plate_stacks():
            s.beta = float(beta)

    def set_grad_checkpoint(self, on: bool) -> None:
        for s in self.plate_stacks():
            s.grad_checkpoint = bool(on)

    def quantized_levels(self) -> List[Tensor]:
        return [s.quantized_levels() for s in self.plate_stacks()]

    def n_plates(self) -> int:
        """Total number of phase plates (masks) over all stacks."""
        return int(sum(s.K for s in self.plate_stacks()))
