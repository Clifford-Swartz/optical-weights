"""Phase-plate mask export: quantised level maps -> binary-weighted multi-level GDSII masks + 16-bit PNGs.

Physics and conventions
-----------------------
* A plate pixel with level index ``l`` in ``[0, L)`` carries the design phase ``phi_l = 2 pi l / L`` (DESIGN §1).
* Under the time convention ``exp(-i w t)`` (DESIGN §1) a glass relief of height ``h`` (index ``n``, in air)
  transmits ``t = exp(+i 2 pi (n - 1) h / lambda)``: *more glass = more phase*.
* Unit step (one phase level) ``u = lambda / ((n - 1) L)``. The plate realises ``phi_l`` with a relief of
  height ``h_l = l * u`` above the deepest level.
* Binary-weighted multi-level fabrication with ``B = log2 L`` masks: lithography/etch step ``j`` removes
  ``d_j = 2**j * u`` of glass inside the polygons of GDS layer ``j + 1``. A pixel etched in the steps of the set
  ``S`` loses ``sum_{j in S} d_j``.
* **Etch index** ``e = (L - 1) - l`` (the bitwise complement of ``l`` on ``B`` bits). GDS layer ``j + 1`` holds the
  pixels whose etch index has bit ``j`` set (equivalently: whose level index has bit ``j`` *clear*). Total etch
  ``e * u``, remaining relief ``(L - 1 - e) u = l u``, transmitted phase
  ``phi = 2 pi l / L + phi_0`` with the global constant ``phi_0 = -2 pi (n - 1)(L - 1) u / lambda``; a global
  phase is absorbed by the homodyne reference-phase calibration exactly like the propagation carrier dropped
  in ``owc.propagate`` (DESIGN §1). Because the relief height is proportional to ``l``, a wavelength change
  scales every level's phase by ``lambda_design / lambda`` exactly as ``DeviceDraw.wavelength`` models it.

  Deviation from the literal task text ("layer j+1 = pixels whose level index has bit j set, etched by
  2^j u"): etching depth proportional to ``l`` gives ``phi = -2 pi l / L``, the complex *conjugate* of the
  compiled plate, which is a different optical transform (``T(-phi) != conj(T(phi))`` because free-space
  propagation is not conjugated). The literal layer ``j + 1`` is the tone-inverse of the layer written here.

* Geometry: GDS ``x = col * pitch``, GDS ``y = row * pitch`` (simulation arrays are ``[row(y), col(x)]``,
  DESIGN §1), plate pixel ``(0, 0)`` at the plate cell origin. The layout as drawn (x right, y up) is the plate
  seen from the downstream (detector) side looking back toward the source, i.e. with the simulation frame
  (x, y, z = propagation) right-handed. Mounting the plate flipped mirrors it (a different plate).
* Units: 1 um user unit, 1 nm database precision. One cell per plate (pixel polygons on layers ``1..B`` and the
  plate outline on ``OUTLINE_LAYER``, documentation only) plus a top cell ``<cell>_TOP`` that places the plate
  centred on the origin, with alignment crosses at the four corners (on every etch layer, so each mask
  carries its marks) and a polygon text label (layer 1).
* Polygon merging: per layer, row run-length encoding of the pixel mask, then identical runs on consecutive
  rows are merged into one rectangle. Fully vectorised (numpy); only the final gdstk object creation iterates
  over rectangles.
* A JSON sidecar (same stem, ``.json``) records depths, material, wavelength, pitch, L, polarity and polygon
  counts. ``read_plate_gds`` reads a file back and rasterises it to the level map (used by the tests).

PNG export: 16-bit grayscale (Pillow), ``value = level * 65535 // (L - 1)``; PNG row 0 = plate row 0 (``y = 0``),
so the PNG shows the plate y-flipped relative to the GDS view.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

OUTLINE_LAYER = 100                  # plate outline (documentation, not fabricated)
_FIXED_TIMESTAMP = _dt.datetime(2000, 1, 1)   # byte-reproducible GDS files (creation time is in the sidecar)
_UNIT = 1e-6                         # GDS user unit: 1 um
_PRECISION = 1e-9                    # GDS database unit: 1 nm

PathLike = Union[str, Path]


# ------------------------------------------------------------------------------------------------
# level maps -> bit planes -> rectangles
# ------------------------------------------------------------------------------------------------

def _check_L(L: int) -> int:
    """Number of binary masks B = log2 L; L must be a power of two >= 2."""
    L = int(L)
    if L < 2 or (L & (L - 1)) != 0:
        raise ValueError(f"L must be a power of two >= 2 for binary-weighted masks, got {L}")
    return L.bit_length() - 1


def _check_levels(levels: np.ndarray, L: int) -> np.ndarray:
    lv = np.asarray(levels)
    if lv.ndim != 2:
        raise ValueError(f"levels must be a 2-D (rows, cols) array, got shape {lv.shape}")
    if not np.issubdtype(lv.dtype, np.integer):
        if not np.all(np.isfinite(lv)) or not np.array_equal(lv, np.round(lv)):
            raise ValueError("levels must be integer level indices")
    lv = lv.astype(np.int64)
    if lv.size and (lv.min() < 0 or lv.max() >= L):
        raise ValueError(f"level indices must lie in [0, {L}), got [{lv.min()}, {lv.max()}]")
    return lv


def etch_index(levels: np.ndarray, L: int) -> np.ndarray:
    """Etch index ``e = (L - 1) - l``: number of unit steps u etched into each pixel (see module docstring)."""
    return (L - 1) - _check_levels(levels, L)


def bit_planes(levels: np.ndarray, L: int) -> np.ndarray:
    """(B, rows, cols) bool: plane j = pixels etched in step j = bit j of the etch index set."""
    B = _check_L(L)
    e = etch_index(levels, L)
    return np.stack([((e >> j) & 1).astype(bool) for j in range(B)], axis=0)


def row_runs(mask: np.ndarray) -> tuple:
    """Run-length encode each row of a bool mask -> (row, c0, c1) int arrays, c1 exclusive, row-major order.

    Transitions of the zero-padded rows: ``diff = +1`` opens a run at that column, ``-1`` closes it. ``np.nonzero``
    returns transitions sorted by (row, col), and every row has as many openings as closings, so the k-th
    opening and the k-th closing belong to the same run.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("mask must be 2-D")
    padded = np.zeros((m.shape[0], m.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = m
    d = np.diff(padded, axis=1)
    rs, c0 = np.nonzero(d == 1)
    re_, c1 = np.nonzero(d == -1)
    assert np.array_equal(rs, re_), "row run bookkeeping failed"
    return rs.astype(np.int64), c0.astype(np.int64), c1.astype(np.int64)


def merge_rectangles(mask: np.ndarray) -> np.ndarray:
    """Cover a bool mask with disjoint axis-aligned rectangles -> (R, 4) int64 rows ``[r0, r1, c0, c1)``.

    Step 1: row run-length encoding. Step 2: runs with identical column extent ``[c0, c1)`` on consecutive rows
    are merged into one rectangle (lexicographic sort by (c0, c1, row); a rectangle breaks where the extent
    changes or the row is not the previous row + 1). Output sorted by (r0, c0).
    """
    rs, c0, c1 = row_runs(mask)
    if rs.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    order = np.lexsort((rs, c1, c0))            # primary c0, then c1, then row
    rs, c0, c1 = rs[order], c0[order], c1[order]
    new = np.ones(rs.size, dtype=bool)
    new[1:] = (c0[1:] != c0[:-1]) | (c1[1:] != c1[:-1]) | (rs[1:] != rs[:-1] + 1)
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], rs.size] - 1
    rects = np.stack([rs[starts], rs[ends] + 1, c0[starts], c1[starts]], axis=1)
    return rects[np.lexsort((rects[:, 2], rects[:, 0]))]


# ------------------------------------------------------------------------------------------------
# GDS export / import
# ------------------------------------------------------------------------------------------------

def _alignment_geometry(width_um: float, height_um: float) -> dict:
    """Cross size/width/positions (um, top-cell frame with the plate centred on the origin)."""
    size = float(np.clip(0.05 * max(width_um, height_um), 20.0, 200.0))
    arm = size / 10.0
    off_x = width_um / 2 + size
    off_y = height_um / 2 + size
    pos = [[-off_x, -off_y], [off_x, -off_y], [-off_x, off_y], [off_x, off_y]]
    return {"size_um": size, "arm_width_um": arm, "positions_um": pos}


def export_plate_gds(levels: np.ndarray, L: int, pitch: float, path: PathLike, wavelength: float,
                     n_material: float = 1.4507, cell_name: str = "PLATE", *,
                     material: str = "fused silica", label: Optional[str] = None,
                     timestamp: Optional[_dt.datetime] = None) -> dict:
    """Write one plate as a binary-weighted multi-level GDSII mask set (+ JSON sidecar); return the sidecar.

    Args:
        levels: (rows, cols) integer level indices in [0, L) (``PlateStack.quantized_levels()[k]``).
        L: number of phase levels, a power of two (B = log2 L masks).
        pitch: plate pixel pitch (m).
        path: output ``.gds`` path; the sidecar is written to ``path.with_suffix(".json")``.
        wavelength: design wavelength (m); depths ``d_j = 2**j * wavelength / ((n_material - 1) L)``.
        n_material: refractive index of the plate material at ``wavelength``.
        cell_name: plate cell name; the top cell is ``f"{cell_name}_TOP"``.
        material: material name recorded in the sidecar (label only).
        label: text etched next to the plate (default: cell name, L, pitch, wavelength).
        timestamp: GDS header time (default: a fixed date for byte-reproducible files).
    """
    import gdstk

    B = _check_L(L)
    lv = _check_levels(levels, L)
    if not (pitch > 0 and wavelength > 0 and n_material > 1):
        raise ValueError("pitch, wavelength must be > 0 and n_material > 1")
    rows, cols = lv.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    p_um = pitch / _UNIT
    unit_step = wavelength / ((n_material - 1.0) * L)          # one phase level of relief (m)
    planes = bit_planes(lv, L)

    lib = gdstk.Library(name=cell_name, unit=_UNIT, precision=_PRECISION)
    plate = gdstk.Cell(cell_name)
    layers = []
    for j in range(B):
        rects = merge_rectangles(planes[j])
        n_runs = int(row_runs(planes[j])[0].size)
        xy = rects[:, [2, 0, 3, 1]].astype(np.float64) * p_um     # x0, y0, x1, y1 (um)
        plate.add(*[gdstk.rectangle((x0, y0), (x1, y1), layer=j + 1, datatype=0) for x0, y0, x1, y1 in xy])
        depth = (2 ** j) * unit_step
        layers.append({
            "layer": j + 1, "datatype": 0, "bit": j,
            "etch_depth_m": depth, "etch_depth_nm": round(depth * 1e9, 4),
            "polygons": int(rects.shape[0]), "row_runs": n_runs, "pixels": int(planes[j].sum()),
        })
    width_um, height_um = cols * p_um, rows * p_um
    plate.add(gdstk.rectangle((0.0, 0.0), (width_um, height_um), layer=OUTLINE_LAYER, datatype=0))

    top = gdstk.Cell(f"{cell_name}_TOP")
    top.add(gdstk.Reference(plate, origin=(-width_um / 2, -height_um / 2)))
    align = _alignment_geometry(width_um, height_um)
    for (cx, cy) in align["positions_um"]:
        for j in range(B):
            top.add(gdstk.cross((cx, cy), align["size_um"], align["arm_width_um"], layer=j + 1, datatype=0))
    if label is None:
        label = f"{cell_name} L{L} p{p_um:.3f}um {wavelength * 1e9:.1f}nm"
    text_size = align["size_um"] / 2
    text_pos = (-width_um / 2, -height_um / 2 - 2 * align["size_um"] - text_size)
    top.add(*gdstk.text(label, text_size, text_pos, layer=1, datatype=0))
    lib.add(plate, top)
    lib.write_gds(str(path), timestamp=timestamp or _FIXED_TIMESTAMP)

    counts = np.bincount(lv.ravel(), minlength=L)
    sidecar = {
        "format": "owc-plate-gds/1",
        "gds": path.name,
        "cell": cell_name,
        "top_cell": f"{cell_name}_TOP",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "L": int(L),
        "bits": B,
        "shape": [int(rows), int(cols)],
        "pitch_m": float(pitch),
        "pitch_um": p_um,
        "plate_size_um": [height_um, width_um],
        "wavelength_m": float(wavelength),
        "material": material,
        "n_material": float(n_material),
        "unit_m": _UNIT,
        "precision_m": _PRECISION,
        "unit_step_m": unit_step,
        "max_etch_depth_m": (L - 1) * unit_step,
        "polarity": "etch",
        "level_to_etch_index": "e = (L - 1) - l; layer j+1 = pixels with bit j of e set (bit j of l clear)",
        "phase_convention": ("relief height l*u above the deepest level -> phase 2*pi*l/L + const "
                             "(exp(-i w t) convention, DESIGN 1); const absorbed by the reference phase"),
        "orientation": ("GDS x = column * pitch, y = row * pitch; layout as drawn = plate seen from the "
                        "detector side (simulation frame x, y, z=propagation right-handed)"),
        "layers": layers,
        "polygons_total": int(sum(l_["polygons"] for l_ in layers)),
        "row_runs_total": int(sum(l_["row_runs"] for l_ in layers)),
        "outline_layer": OUTLINE_LAYER,
        "alignment": {"layers": list(range(1, B + 1)), **align},
        "label": label,
        "level_histogram": [int(c) for c in counts],
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
    return sidecar


def read_plate_gds(path: PathLike, L: Optional[int] = None, pitch: Optional[float] = None,
                   cell_name: Optional[str] = None, shape: Optional[tuple] = None) -> np.ndarray:
    """Read a plate written by :func:`export_plate_gds` back to its (rows, cols) uint8/uint16 level map.

    Missing arguments are taken from the JSON sidecar. Every polygon on an etch layer must be an axis-aligned
    rectangle on the pixel grid; rectangles are rasterised with a 2-D difference array (vectorised), and
    overlapping rectangles on one layer raise ``ValueError`` (the exporter emits a disjoint cover).
    """
    import gdstk

    path = Path(path)
    side = {}
    sp = path.with_suffix(".json")
    if sp.exists():
        side = json.loads(sp.read_text())
    L = int(L if L is not None else side["L"])
    B = _check_L(L)
    pitch = float(pitch if pitch is not None else side["pitch_m"])
    cell_name = cell_name or side.get("cell")
    shape = tuple(shape or side["shape"])
    rows, cols = int(shape[0]), int(shape[1])

    lib = gdstk.read_gds(str(path))
    if abs(lib.unit - _UNIT) > 1e-15:
        raise ValueError(f"unexpected GDS user unit {lib.unit}")
    cells = {c.name: c for c in lib.cells}
    if cell_name is None:
        cand = [c for c in lib.cells if any(1 <= p.layer <= B for p in c.polygons) and not c.references]
        if len(cand) != 1:
            raise ValueError("cannot identify the plate cell; pass cell_name")
        cell = cand[0]
    else:
        cell = cells[cell_name]

    polys = [p for p in cell.polygons if 1 <= p.layer <= B]
    planes = np.zeros((B, rows, cols), dtype=bool)
    if polys:
        npts = np.array([len(p.points) for p in polys])
        if np.any(npts != 4):
            raise ValueError("non-rectangular polygon on an etch layer")
        pts = np.stack([p.points for p in polys])                      # (R, 4, 2) um
        lo, hi = pts.min(axis=1), pts.max(axis=1)
        area = np.array([p.area() for p in polys])
        if not np.allclose(area, np.prod(hi - lo, axis=1), rtol=1e-9, atol=1e-6):
            raise ValueError("polygon on an etch layer is not an axis-aligned rectangle")
        p_um = pitch / _UNIT
        idx_lo, idx_hi = np.rint(lo / p_um).astype(np.int64), np.rint(hi / p_um).astype(np.int64)
        # coordinates are stored on a 1 nm grid: off-grid by more than ~1 nm means a foreign polygon
        tol_um = 1.5 * _PRECISION / _UNIT
        if (np.abs(lo - idx_lo * p_um).max() > tol_um) or (np.abs(hi - idx_hi * p_um).max() > tol_um):
            raise ValueError("polygon corners are not on the pixel grid")
        c0, r0 = idx_lo[:, 0], idx_lo[:, 1]
        c1, r1 = idx_hi[:, 0], idx_hi[:, 1]
        if (r0.min() < 0 or c0.min() < 0 or r1.max() > rows or c1.max() > cols):
            raise ValueError("polygon outside the plate")
        b = np.array([p.layer - 1 for p in polys], dtype=np.int64)
        D = np.zeros((B, rows + 1, cols + 1), dtype=np.int32)
        np.add.at(D, (b, r0, c0), 1)
        np.add.at(D, (b, r0, c1), -1)
        np.add.at(D, (b, r1, c0), -1)
        np.add.at(D, (b, r1, c1), 1)
        cover = D.cumsum(axis=1).cumsum(axis=2)[:, :rows, :cols]
        if cover.max() > 1:
            raise ValueError("overlapping rectangles on one etch layer")
        planes = cover > 0
    e = np.zeros((rows, cols), dtype=np.int64)
    for j in range(B):
        e |= planes[j].astype(np.int64) << j
    lv = (L - 1) - e
    return lv.astype(np.uint8 if L <= 256 else np.uint16)


# ------------------------------------------------------------------------------------------------
# PNG
# ------------------------------------------------------------------------------------------------

def export_phase_png(levels: np.ndarray, L: int, path: PathLike) -> None:
    """16-bit grayscale PNG of a level map: ``value = level * 65535 // (L - 1)`` (0 -> black, L-1 -> white).

    Any ``L >= 2`` is accepted (a continuous phase map can be stored with ``L = 65536``, ``level = round(phi /
    2 pi * 65536) mod 65536``). Row 0 of the PNG is plate row 0.
    """
    from PIL import Image

    L = int(L)
    if L < 2:
        raise ValueError("L must be >= 2")
    lv = _check_levels(levels, L)
    vals = (lv * 65535) // (L - 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vals.astype(np.uint16)).save(str(path), format="PNG")
