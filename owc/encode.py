"""Input encoder: macro-pixel layouts and the linear map z -> u0 (DESIGN.md section 1; plan section 3.1).

Layouts (plate-pixel coordinates, relative to the top-left of the P x P plate region)
------------------------------------------------------------------------------------
``cell_lattice(count, H, W, arrangement)`` places ``count`` square cells in an H x W region:

* ``"square"``: the largest cell side for which ``count`` cells fit, then the (rows, cols) that fill
  the region most evenly (minimise ``max(rows*cell/H, cols*cell/W)``, ties -> more columns). For a
  square P x P region this is exactly DESIGN.md's rule ``g = ceil(sqrt(count))`` columns,
  ``ceil(count/g)`` rows, ``cell = P // g``.
* ``"hex"``: triangular lattice. Odd rows are shifted right by ``cell // 2``; the row pitch is
  ``round(cell * sqrt(3) / 2)`` so all six neighbours sit ~one cell away. Largest cell that fits, rows
  and cols chosen as for square. (DESIGN.md's ``cell = P // g`` cannot hold here: an offset row of
  ``g`` cells needs ``(g + 1/2) cell`` of width.)

The occupied block of cells is centred in the region; ordering is row-major ``j = row * cols + col``.
``lattice(count, P, fill, arrangement)`` returns one macro-pixel per cell: a square of side
``max(1, round_half_up(cell * fill))`` centred in its cell.

Encoder (DESIGN.md section 1, "Input encoder")
----------------------------------------------
``lift(x)`` maps logical inputs x (B, N) to lifted inputs z (B, N_lift):

* ``encoding="signed"``: ``N_lift = N``, ``z = x``; basis function ``b_j`` = top-hat on macro-pixel j.
* ``encoding="pair"`` (glass mode, "signed via a fixed pi-step pixel pair"): ``N_lift = 2N``,
  ``z = [relu(x), relu(-x)]``; ``b_j`` (A rail) has phase 0 and ``b_{N+j}`` (B rail) carries the fixed
  pi step (amplitude -1); ``target_lift(W) = [W, -W]`` so that ``W_lift z = W x`` exactly.
  ``pair_layout="interleaved"``: the N cells are split into a left half-cell (A) and right half-cell (B)
  of width ``cell // 2`` (needs ``cell >= 2``); each rail's macro-pixel is
  ``round(cell*fill) x round((cell//2)*fill)`` centred in its half-cell, so B is A translated by
  ``cell // 2`` pixels. ``"split"``: an N-cell lattice on the left half-plane (A rails) and the same
  lattice translated onto the right half-plane (B rails).

Every basis function has unit energy on the field grid (``sum_p |b_j[p]|^2 = 1``: amplitude
``+-1/sqrt(n_j)`` on its ``n_j = h w os^2`` samples) and supports are disjoint, so the encoder is an
isometry for real z: ``||u0||^2 = ||z||^2``.

Implementation: built once, an index map (n x n, -1 = none) and a per-input complex amplitude. Because a
top-hat's weight is constant over its macro-pixel, ``forward`` is a single gather of ``z * amp`` (padded
with a zero for unlit samples): one (B, n, n) write, no dense basis at run time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from .config import OpticsConfig
from .utils import complex_dtype, real_dtype

__all__ = [
    "Rect",
    "CellLattice",
    "round_half_up",
    "cell_lattice",
    "lattice",
    "lattice_with_cells",
    "encoder_layout",
    "validate_rects",
    "RegionIndex",
    "Encoder",
]

ARRANGEMENTS = ("square", "hex")
ENCODINGS = ("signed", "pair")
PAIR_LAYOUTS = ("interleaved", "split")
DeviceLike = Union[str, torch.device, None]


@dataclass
class Rect:
    """Axis-aligned rectangle in plate pixels, relative to the plate region's top-left corner."""

    r0: int
    c0: int
    h: int
    w: int

    @property
    def r1(self) -> int:
        return self.r0 + self.h

    @property
    def c1(self) -> int:
        return self.c0 + self.w

    def as_list(self) -> List[int]:
        return [int(self.r0), int(self.c0), int(self.h), int(self.w)]


def round_half_up(x: float) -> int:
    """Conventional rounding (2.5 -> 3), unlike Python's banker's ``round``."""
    return int(math.floor(x + 0.5))


@dataclass(frozen=True)
class CellLattice:
    """Cells of a layout: top-left ``origins`` (row, col) in pixels of the region, square ``cell`` side."""

    origins: Tuple[Tuple[int, int], ...]
    cell: int
    rows: int
    cols: int
    row_pitch: int        # vertical distance between rows (= cell for square)
    row_shift: int        # horizontal shift of odd rows (0 for square, cell // 2 for hex)
    arrangement: str
    region: Tuple[int, int]


def _fit_error(count: int, H: int, W: int, arrangement: str) -> ValueError:
    return ValueError(
        f"cannot place {count} cells of >= 1 plate pixel in a {H} x {W} region "
        f"(arrangement={arrangement!r}); increase P or reduce the number of inputs/outputs")


def _square_cells(count: int, H: int, W: int) -> CellLattice:
    for cell in range(min(H, W), 0, -1):
        rmax, cmax = H // cell, W // cell
        if rmax * cmax >= count:
            break
    else:
        raise _fit_error(count, H, W, "square")
    best = None
    for cols in range(1, cmax + 1):
        rows = -(-count // cols)
        if rows > rmax:
            continue
        score = (max(Fraction(rows * cell, H), Fraction(cols * cell, W)), -cols)
        if best is None or score < best[0]:
            best = (score, rows, cols)
    assert best is not None
    _, rows, cols = best
    r_off = (H - rows * cell) // 2
    c_off = (W - cols * cell) // 2
    origins = tuple((r_off + (j // cols) * cell, c_off + (j % cols) * cell) for j in range(count))
    return CellLattice(origins, cell, rows, cols, cell, 0, "square", (H, W))


def _hex_cells(count: int, H: int, W: int) -> CellLattice:
    for cell in range(min(H, W), 0, -1):
        py = max(1, round_half_up(cell * math.sqrt(3.0) / 2.0))
        half = cell // 2
        rmax = (H - cell) // py + 1
        best = None
        for rows in range(1, min(rmax, count) + 1):
            cap = W // cell if rows == 1 else (W - half) // cell
            cols = -(-count // rows)
            if cols < 1 or cols > cap or -(-count // cols) != rows:
                continue
            height = (rows - 1) * py + cell
            width = cols * cell + (half if rows > 1 else 0)
            score = (max(Fraction(height, H), Fraction(width, W)), -cols)
            if best is None or score < best[0]:
                best = (score, rows, cols, height, width)
        if best is None:
            continue
        _, rows, cols, height, width = best
        r_off = (H - height) // 2
        c_off = (W - width) // 2
        origins = tuple(
            (r_off + (j // cols) * py, c_off + (j % cols) * cell + (half if (j // cols) % 2 else 0))
            for j in range(count))
        return CellLattice(origins, cell, rows, cols, py, half if rows > 1 else 0, "hex", (H, W))
    raise _fit_error(count, H, W, "hex")


def cell_lattice(count: int, H: int, W: Optional[int] = None, arrangement: str = "square") -> CellLattice:
    """Lattice of ``count`` square cells in an H x W region (W defaults to H). See module docstring."""
    W = H if W is None else W
    count, H, W = int(count), int(H), int(W)
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if arrangement == "square":
        return _square_cells(count, H, W)
    if arrangement == "hex":
        return _hex_cells(count, H, W)
    raise ValueError(f"unknown arrangement {arrangement!r}; expected one of {ARRANGEMENTS}")


def _check_fill(fill: float, name: str = "fill") -> float:
    fill = float(fill)
    if not (0.0 < fill <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {fill}")
    return fill


def _centred_squares(cl: CellLattice, fill: float) -> List[Rect]:
    s = max(1, round_half_up(cl.cell * fill))
    o = (cl.cell - s) // 2
    return [Rect(r + o, c + o, s, s) for r, c in cl.origins]


def validate_rects(rects: Sequence[Rect], H: int, W: Optional[int] = None, what: str = "layout") -> None:
    """Raise ValueError unless every rect has >= 1 pixel, lies inside H x W and no two overlap."""
    W = H if W is None else W
    occ = np.zeros((H, W), dtype=np.int32)
    for i, r in enumerate(rects):
        if r.h < 1 or r.w < 1:
            raise ValueError(f"{what}: region {i} {r} has no pixels")
        if r.r0 < 0 or r.c0 < 0 or r.r1 > H or r.c1 > W:
            raise ValueError(f"{what}: region {i} {r} lies outside the {H} x {W} plate region")
        occ[r.r0:r.r1, r.c0:r.c1] += 1
    if occ.max(initial=0) > 1:
        rr, cc = np.argwhere(occ > 1)[0]
        hits = [i for i, r in enumerate(rects) if r.r0 <= rr < r.r1 and r.c0 <= cc < r.c1]
        raise ValueError(f"{what}: regions {hits[:2]} overlap at plate pixel ({rr}, {cc}); "
                         f"reduce the fill factor")


def lattice_with_cells(count: int, P: int, fill: float,
                       arrangement: str = "square") -> Tuple[List[Rect], CellLattice]:
    """``lattice`` plus the underlying ``CellLattice`` (cell size, rows, cols)."""
    fill = _check_fill(fill)
    cl = cell_lattice(count, P, P, arrangement)
    rects = _centred_squares(cl, fill)
    validate_rects(rects, P, P, what=f"{arrangement} lattice of {count} regions on P={P}")
    return rects, cl


def lattice(count: int, P: int, fill: float, arrangement: str = "square") -> List[Rect]:
    """``count`` square macro-pixels (side ``max(1, round(cell*fill))``) centred in a centred lattice."""
    return lattice_with_cells(count, P, fill, arrangement)[0]


def encoder_layout(cfg: OpticsConfig, N: int) -> Tuple[List[Rect], CellLattice, Tuple[int, int]]:
    """Macro-pixel rects per lifted input (A rails then B rails in pair mode), cell lattice, (h, w)."""
    P = int(cfg.P)
    N = int(N)
    fill = _check_fill(cfg.in_fill, "in_fill")
    arr = cfg.in_arrangement
    if cfg.encoding == "signed":
        cl = cell_lattice(N, P, P, arr)
        rects = _centred_squares(cl, fill)
    elif cfg.encoding == "pair":
        if cfg.pair_layout == "interleaved":
            cl = cell_lattice(N, P, P, arr)
            hw = cl.cell // 2
            if hw < 1:
                raise ValueError(
                    f"pair_layout='interleaved' splits each cell into A|B halves and needs cell >= 2 "
                    f"plate pixels, but N={N} inputs on P={P} ({arr}) give cell={cl.cell}; increase P, "
                    f"use pair_layout='split', or reduce N")
            h = max(1, round_half_up(cl.cell * fill))
            w = max(1, round_half_up(hw * fill))
            dr, dc = (cl.cell - h) // 2, (hw - w) // 2
            rails_a = [Rect(r + dr, c + dc, h, w) for r, c in cl.origins]
            rails_b = [Rect(r + dr, c + hw + dc, h, w) for r, c in cl.origins]
            rects = rails_a + rails_b
        elif cfg.pair_layout == "split":
            half_w = P // 2
            if half_w < 1:
                raise ValueError(f"pair_layout='split' needs P >= 2, got P={P}")
            cl = cell_lattice(N, P, half_w, arr)
            rails_a = _centred_squares(cl, fill)
            rails_b = [Rect(r.r0, r.c0 + (P - half_w), r.h, r.w) for r in rails_a]
            rects = rails_a + rails_b
        else:
            raise ValueError(f"unknown pair_layout {cfg.pair_layout!r}; expected one of {PAIR_LAYOUTS}")
    else:
        raise ValueError(f"unknown encoding {cfg.encoding!r}; expected one of {ENCODINGS}")
    validate_rects(rects, P, P, what=f"encoder ({cfg.encoding}, {arr}, N={N}, P={P})")
    return rects, cl, (rects[0].h, rects[0].w)


class RegionIndex:
    """Field-grid sample indices of non-overlapping plate-pixel rectangles (numpy, built once).

    ``index`` (R, S) int64: flat sample index ``row * n + col`` of every sample of region k (plate pixel
    ``(i, j)`` covers samples ``off + i*os ... off + (i+1)*os - 1``), padded with the region's first sample
    when regions differ in size; ``valid`` (R, S) marks real entries; ``counts`` (R,) samples per region.
    """

    def __init__(self, rects: Sequence[Rect], cfg: OpticsConfig):
        n, os_, off = int(cfg.n), int(cfg.oversample), int(cfg.plate_offset)
        R = len(rects)
        hs = np.array([r.h for r in rects], dtype=np.int64)
        ws = np.array([r.w for r in rects], dtype=np.int64)
        counts = hs * ws * os_ * os_
        S = int(counts.max())
        r0 = off + os_ * np.array([r.r0 for r in rects], dtype=np.int64)
        c0 = off + os_ * np.array([r.c0 for r in rects], dtype=np.int64)
        if np.all(hs == hs[0]) and np.all(ws == ws[0]):
            rows = r0[:, None] + np.arange(hs[0] * os_)[None, :]             # (R, h*os)
            cols = c0[:, None] + np.arange(ws[0] * os_)[None, :]             # (R, w*os)
            index = (rows[:, :, None] * n + cols[:, None, :]).reshape(R, S)
            valid = np.ones((R, S), dtype=bool)
        else:
            index = np.empty((R, S), dtype=np.int64)
            valid = np.zeros((R, S), dtype=bool)
            for k in range(R):
                rr = r0[k] + np.arange(hs[k] * os_)
                cc = c0[k] + np.arange(ws[k] * os_)
                flat = (rr[:, None] * n + cc[None, :]).ravel()
                index[k, :flat.size] = flat
                index[k, flat.size:] = flat[0]
                valid[k, :flat.size] = True
        self.n = n
        self.index = index
        self.valid = valid
        self.counts = counts
        self.S = S
        self.uniform = bool(valid.all())


def _to(t: Tensor, device: DeviceLike) -> Tensor:
    return t if device is None else t.to(device)


class Encoder(nn.Module):
    """Linear map from lifted inputs z (..., N_lift) to the input-plane field u0 (..., n, n).

    ``u0 = sum_j z_j g_j b_j`` with unit-energy, disjoint top-hat basis functions ``b_j`` (pi step on B
    rails in pair mode) and optional per-input complex gains ``g`` (``DeviceDraw.enc_gain``). See the
    module docstring for layouts. Index buffers are non-persistent (rebuilt from the config).
    """

    def __init__(self, cfg: OpticsConfig, N: int, device: DeviceLike = None):
        super().__init__()
        N = int(N)
        if N < 1:
            raise ValueError(f"N must be >= 1, got {N}")
        if cfg.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {cfg.encoding!r}; expected one of {ENCODINGS}")
        self.cfg = cfg
        self.N = N
        self.encoding = cfg.encoding
        self.N_lift = N if cfg.encoding == "signed" else 2 * N
        self.n = int(cfg.n)
        rects, cells, macro_hw = encoder_layout(cfg, N)
        self.rects: List[Rect] = rects
        self.layout: CellLattice = cells
        self.cell: int = cells.cell
        self.macro_hw: Tuple[int, int] = macro_hw

        reg = RegionIndex(rects, cfg)
        self.S = reg.S
        self._uniform = reg.uniform
        sign = np.ones(self.N_lift)
        if self.encoding == "pair":
            sign[N:] = -1.0                                    # fixed pi step on the B rails
        amp = sign / np.sqrt(reg.counts.astype(np.float64))   # unit energy per basis function
        gather = np.zeros(self.n * self.n, dtype=np.int32)    # 0 = unlit, j + 1 = lifted input j
        ids = np.broadcast_to(np.arange(1, self.N_lift + 1, dtype=np.int32)[:, None], reg.index.shape)
        gather[reg.index[reg.valid]] = ids[reg.valid]
        cd = complex_dtype(cfg.dtype)
        off, Ps = int(cfg.plate_offset), int(cfg.plate_samples)
        self.plate_box: Tuple[int, int, int, int] = (off, off + Ps, off, off + Ps)
        gather_plate = np.ascontiguousarray(gather.reshape(self.n, self.n)[off:off + Ps, off:off + Ps]).reshape(-1)
        self.register_buffer("gather_index", _to(torch.from_numpy(gather), device), persistent=False)
        self.register_buffer("gather_index_plate", _to(torch.from_numpy(gather_plate), device), persistent=False)
        self.register_buffer("amp", _to(torch.from_numpy(amp).to(cd), device), persistent=False)
        self.register_buffer("region_index", _to(torch.from_numpy(reg.index.reshape(-1)), device),
                             persistent=False)
        self.register_buffer("region_valid", _to(torch.from_numpy(reg.valid), device), persistent=False)
        self.register_buffer("sample_counts", _to(torch.from_numpy(reg.counts), device), persistent=False)

    # ---- lifting ---------------------------------------------------------------------------
    def lift(self, x: Tensor) -> Tensor:
        """(…, N) real -> (…, N_lift): identity (signed) or ``[relu(x), relu(-x)]`` (pair)."""
        if x.shape[-1] != self.N:
            raise ValueError(f"expected last dim N={self.N}, got {tuple(x.shape)}")
        if self.encoding == "signed":
            return x
        return torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)

    def target_lift(self, W: Tensor) -> Tensor:
        """(M, N) -> (M, N_lift): ``W`` (signed) or ``[W, -W]`` (pair), so ``target_lift(W) lift(x) = W x``."""
        if W.shape[-1] != self.N:
            raise ValueError(f"expected W with N={self.N} columns, got {tuple(W.shape)}")
        if self.encoding == "signed":
            return W
        return torch.cat([W, -W], dim=-1)

    # ---- maps ------------------------------------------------------------------------------
    def _gain(self, gain: Optional[Tensor], like: Tensor) -> Optional[Tensor]:
        if gain is None:
            return None
        g = torch.as_tensor(gain, device=like.device).to(like.dtype)
        if g.shape[-1] != self.N_lift:
            raise ValueError(f"gain must have N_lift={self.N_lift} entries, got {tuple(g.shape)}")
        return g

    def _scaled(self, z: Tensor, gain: Optional[Tensor]) -> Tensor:
        if z.shape[-1] != self.N_lift:
            raise ValueError(f"expected last dim N_lift={self.N_lift}, got {tuple(z.shape)}")
        zz = z.to(device=self.amp.device, dtype=self.amp.dtype)
        g = self._gain(gain, zz)
        if g is not None:
            zz = zz * g
        zz = zz * self.amp
        return torch.cat([zz.new_zeros(*zz.shape[:-1], 1), zz], dim=-1)   # index 0 = unlit sample

    def forward(self, z: Tensor, gain: Optional[Tensor] = None) -> Tensor:
        """(…, N_lift) real or complex -> input-plane field (…, n, n) in ``cfg.dtype``."""
        z_pad = self._scaled(z, gain)
        u = torch.index_select(z_pad, -1, self.gather_index)
        return u.view(*z_pad.shape[:-1], self.n, self.n)

    def forward_box(self, z: Tensor, gain: Optional[Tensor] = None) -> Tuple[Tensor, Tuple[int, int, int, int]]:
        """The same field restricted to the plate region, where it is supported: ((…, Ps, Ps), box).

        ``box = (off, off + Ps, off, off + Ps)`` on the n x n grid; zero-padding the crop by ``box`` gives
        exactly ``forward(z, gain)``. Lets ``PlateStack`` start from a plate-sized buffer (memory).
        """
        z_pad = self._scaled(z, gain)
        Ps = self.plate_box[1] - self.plate_box[0]
        u = torch.index_select(z_pad, -1, self.gather_index_plate)
        return u.view(*z_pad.shape[:-1], Ps, Ps), self.plate_box

    def adjoint(self, u: Tensor, gain: Optional[Tensor] = None) -> Tensor:
        """Adjoint map (…, n, n) -> (…, N_lift): ``conj(g_j) <b_j, u>`` (projection onto the basis)."""
        batch = u.shape[:-2]
        flat = u.reshape(*batch, self.n * self.n)
        g = torch.index_select(flat, -1, self.region_index).view(*batch, self.N_lift, self.S)
        if not self._uniform:
            g = g * self.region_valid
        out = g.sum(-1) * self.amp.conj()
        gg = self._gain(gain, out)
        return out if gg is None else out * gg.conj()

    def basis(self) -> Tensor:
        """Dense basis (N_lift, n, n) complex: ``b_j`` = ``forward(e_j)``. Tests / small grids only."""
        eye = torch.eye(self.N_lift, dtype=real_dtype(self.amp.dtype), device=self.amp.device)
        return self.forward(eye)

    # ---- inspection ------------------------------------------------------------------------
    @property
    def index_map(self) -> Tensor:
        """(n, n) int64: lifted-input index lighting each field sample, -1 where unlit."""
        return (self.gather_index.long() - 1).view(self.n, self.n)

    @property
    def weight_map(self) -> Tensor:
        """(n, n) complex: basis amplitude at each sample (+-1/sqrt(n_j) on macro-pixel j, 0 elsewhere)."""
        a = torch.cat([self.amp.new_zeros(1), self.amp])
        return a[self.gather_index.long()].view(self.n, self.n)

    def extra_repr(self) -> str:
        return (f"N={self.N}, N_lift={self.N_lift}, encoding={self.encoding!r}, "
                f"arrangement={self.layout.arrangement!r}, cell={self.cell}px, macro={self.macro_hw}px, n={self.n}")
