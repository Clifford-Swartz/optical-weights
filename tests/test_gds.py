"""Tests for owc.export_gds: GDS round trip, rectangle merging, sidecar depths, phase sign, PNG export."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

gdstk = pytest.importorskip("gdstk")

from owc.export_gds import (OUTLINE_LAYER, bit_planes, export_phase_png, export_plate_gds, merge_rectangles,
                            read_plate_gds, row_runs)

WL = 940e-9
PITCH = 4 * WL
N_SIO2 = 1.4507


def _raster(rects: np.ndarray, shape: tuple) -> np.ndarray:
    """Coverage count of [r0, r1) x [c0, c1) rectangles (difference array; independent of the exporter)."""
    D = np.zeros((shape[0] + 1, shape[1] + 1), dtype=np.int64)
    for r0, r1, c0, c1 in rects:
        D[r0, c0] += 1
        D[r0, c1] -= 1
        D[r1, c0] -= 1
        D[r1, c1] += 1
    return D.cumsum(0).cumsum(1)[: shape[0], : shape[1]]


def test_roundtrip_random_P64_L16(tmp_path):
    rng = np.random.default_rng(1234)
    levels = rng.integers(0, 16, size=(64, 64), dtype=np.int64).astype(np.uint8)
    path = tmp_path / "plate.gds"
    side = export_plate_gds(levels, 16, PITCH, path, WL, cell_name="P0")
    assert path.exists() and path.with_suffix(".json").exists()
    back = read_plate_gds(path)
    assert back.shape == levels.shape
    np.testing.assert_array_equal(back, levels)
    # Independent check with raw gdstk: library units and every etch-layer polygon a 4-vertex rectangle.
    lib = gdstk.read_gds(str(path))
    assert lib.unit == pytest.approx(1e-6) and lib.precision == pytest.approx(1e-9)
    plate = {c.name: c for c in lib.cells}["P0"]
    etch = [p for p in plate.polygons if 1 <= p.layer <= 4]
    assert len(etch) == side["polygons_total"]
    assert all(len(p.points) == 4 for p in etch)


def test_roundtrip_non_square_and_extreme_levels(tmp_path):
    levels = np.zeros((48, 64), dtype=np.uint8)
    levels[:, 32:] = 7                       # all-zero etch index on the right, all bits set on the left
    levels[10:20, 5:9] = 3
    path = tmp_path / "rect.gds"
    export_plate_gds(levels, 8, PITCH, path, WL)
    np.testing.assert_array_equal(read_plate_gds(path), levels)


def test_merge_rectangles_exact_disjoint_cover():
    rng = np.random.default_rng(7)
    for density in (0.1, 0.5, 0.9):
        mask = rng.random((37, 53)) < density
        rects = merge_rectangles(mask)
        cover = _raster(rects, mask.shape)
        assert cover.max() <= 1, "rectangles overlap"
        np.testing.assert_array_equal(cover.astype(bool), mask)
    assert merge_rectangles(np.zeros((5, 5), bool)).shape == (0, 4)
    full = merge_rectangles(np.ones((6, 9), bool))
    np.testing.assert_array_equal(full, [[0, 6, 0, 9]])


def test_merging_reduces_polygon_count_on_structured_input(tmp_path):
    # 4 x 4 blocks of constant level (16 px each): every bit plane is a union of large rectangles.
    i, j = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    levels = ((i // 16) * 4 + (j // 16)).astype(np.uint8)
    planes = bit_planes(levels, 16)
    for b in range(4):
        n_runs = row_runs(planes[b])[0].size
        n_rects = merge_rectangles(planes[b]).shape[0]
        assert n_rects < n_runs < planes[b].sum()
        # Each plane: 8 set blocks of 16x16; run merging collapses 16 rows into one rectangle.
        assert n_rects <= n_runs // 16
    side = export_plate_gds(levels, 16, PITCH, tmp_path / "blocks.gds", WL)
    assert side["polygons_total"] < side["row_runs_total"]
    assert side["polygons_total"] <= 4 * 8          # at most 8 block rectangles per layer
    np.testing.assert_array_equal(read_plate_gds(tmp_path / "blocks.gds"), levels)


def test_sidecar_depths_and_metadata(tmp_path):
    L = 16
    levels = np.arange(64 * 64).reshape(64, 64) % L
    side = export_plate_gds(levels, L, PITCH, tmp_path / "d.gds", WL, n_material=N_SIO2)
    on_disk = json.loads((tmp_path / "d.json").read_text())
    assert on_disk == side
    u = WL / ((N_SIO2 - 1) * L)                              # one phase level of relief
    assert side["unit_step_m"] == pytest.approx(u, rel=1e-12)
    assert side["bits"] == 4 and side["L"] == L
    for j, lay in enumerate(side["layers"]):
        assert lay["layer"] == j + 1 and lay["bit"] == j
        assert lay["etch_depth_m"] == pytest.approx((2 ** j) * u, rel=1e-12)
    # binary weights sum to the deepest level; full 2*pi relief would be lambda / (n - 1)
    assert sum(l_["etch_depth_m"] for l_ in side["layers"]) == pytest.approx((L - 1) * u, rel=1e-12)
    assert side["max_etch_depth_m"] * L / (L - 1) == pytest.approx(WL / (N_SIO2 - 1), rel=1e-12)
    assert side["pitch_m"] == PITCH and side["wavelength_m"] == WL and side["n_material"] == N_SIO2
    assert side["shape"] == [64, 64] and sum(side["level_histogram"]) == 64 * 64
    assert side["outline_layer"] == OUTLINE_LAYER


def test_realised_phase_matches_design_phase_up_to_global_constant(tmp_path):
    """Physics check of the etch convention.

    Phase of a pixel relative to the unetched surface is -2 pi (n - 1) depth / lambda (exp(-i w t) convention:
    removing glass removes phase). With the exporter's etch index the realised phase must equal the design
    phase 2 pi l / L up to ONE global constant (absorbed by the reference-phase calibration), for every pixel.
    The literal "etch depth proportional to l" mapping would instead realise -2 pi l / L (conjugate plate).
    """
    L = 16
    rng = np.random.default_rng(3)
    levels = rng.integers(0, L, size=(32, 32))
    side = export_plate_gds(levels, L, PITCH, tmp_path / "s.gds", WL, n_material=N_SIO2)
    # Recover the etched depth per pixel from the GDS itself (read-back planes + sidecar depths).
    back = read_plate_gds(tmp_path / "s.gds")
    planes = bit_planes(back, L)
    depth = sum(planes[j] * side["layers"][j]["etch_depth_m"] for j in range(side["bits"]))
    phi_real = -2 * math.pi * (N_SIO2 - 1) * depth / WL
    phi_design = 2 * math.pi * levels / L
    rel = np.exp(1j * (phi_real - phi_design))
    # float64 relative rounding of depth (~1e-16 * 2 pi * 15) -> 1e-12 is a safe bound
    np.testing.assert_allclose(rel, rel.flat[0], atol=1e-12)
    # and it is NOT the conjugate plate
    conj = np.exp(1j * (phi_real + phi_design))
    assert np.abs(conj - conj.flat[0]).max() > 0.5


def test_top_cell_alignment_and_label(tmp_path):
    levels = np.random.default_rng(0).integers(0, 4, size=(16, 16))
    export_plate_gds(levels, 4, PITCH, tmp_path / "t.gds", WL, cell_name="PL")
    lib = gdstk.read_gds(str(tmp_path / "t.gds"))
    cells = {c.name: c for c in lib.cells}
    assert set(cells) == {"PL", "PL_TOP"}
    top = cells["PL_TOP"]
    assert [r.cell.name for r in top.references] == ["PL"]
    w = 16 * PITCH * 1e6
    assert top.references[0].origin == pytest.approx((-w / 2, -w / 2))
    for layer in (1, 2):
        crosses = [p for p in top.polygons if p.layer == layer and len(p.points) == 12]
        assert len(crosses) >= 4                        # one cross per corner on every etch layer
    assert len([p for p in top.polygons if p.layer == 1]) > 4   # + text label polygons
    assert any(p.layer == OUTLINE_LAYER for p in cells["PL"].polygons)


def test_gds_bytes_reproducible(tmp_path):
    levels = np.random.default_rng(5).integers(0, 8, size=(20, 20))
    export_plate_gds(levels, 8, PITCH, tmp_path / "a.gds", WL)
    export_plate_gds(levels, 8, PITCH, tmp_path / "b.gds", WL)
    assert (tmp_path / "a.gds").read_bytes() == (tmp_path / "b.gds").read_bytes()


@pytest.mark.parametrize("L", [0, 1, 3, 12, 24])
def test_L_must_be_power_of_two(tmp_path, L):
    with pytest.raises(ValueError):
        export_plate_gds(np.zeros((4, 4), int), L, PITCH, tmp_path / "x.gds", WL)


def test_levels_out_of_range_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_plate_gds(np.full((4, 4), 16), 16, PITCH, tmp_path / "x.gds", WL)


def test_phase_png_16bit(tmp_path):
    from PIL import Image

    L = 16
    levels = np.random.default_rng(9).integers(0, L, size=(24, 40))
    levels[0, 0], levels[0, 1] = 0, L - 1
    export_phase_png(levels, L, tmp_path / "p.png")
    img = Image.open(tmp_path / "p.png")
    assert img.mode in ("I;16", "I;16B", "I")
    arr = np.array(img).astype(np.int64)
    assert arr.shape == levels.shape
    np.testing.assert_array_equal(arr, levels * 65535 // (L - 1))
    assert arr[0, 0] == 0 and arr[0, 1] == 65535
    # continuous phases stored with L = 65536 keep the full 16-bit resolution
    lv = np.arange(0, 65536, 257).reshape(16, 16)
    export_phase_png(lv, 65536, tmp_path / "c.png")
    np.testing.assert_array_equal(np.array(Image.open(tmp_path / "c.png")).astype(np.int64), lv)
