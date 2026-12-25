"""Tests for ricemap.tiles: grid tiling, UTM snapping, and own-cell de-duplication."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds

from ricemap.tiles import (
    BANGLADESH_BBOX,
    GRID_RESOLUTION_DEG,
    TARGET_CRS,
    TARGET_RES_M,
    generate_national_grid,
    get_tile_by_id,
    make_tile_id,
    own_cell_mask,
    parse_tile_id,
)


def test_tile_id_roundtrip_and_validation() -> None:
    tid = make_tile_id(89.4, 24.2)
    assert tid == "89.4_24.2"
    assert parse_tile_id(tid) == (89.4, 24.2, 89.6, 24.4)
    assert parse_tile_id("tile_89.4_24.2") == (89.4, 24.2, 89.6, 24.4)

    with pytest.raises(ValueError, match="Invalid tile_id"):
        parse_tile_id("invalid")
    with pytest.raises(ValueError, match="numeric"):
        parse_tile_id("abc_def")


def test_tile_utm_grid_snapping() -> None:
    tile = get_tile_by_id("90.2_23.6")
    grid = tile.get_utm_grid()

    assert grid["crs"] == TARGET_CRS
    assert grid["res"] == TARGET_RES_M
    assert grid["pixel_area_ha"] == pytest.approx(0.04)
    assert grid["minx"] % TARGET_RES_M == 0
    assert grid["miny"] % TARGET_RES_M == 0
    assert grid["maxx"] % TARGET_RES_M == 0
    assert grid["maxy"] % TARGET_RES_M == 0
    assert grid["width"] * grid["height"] == grid["total_pixels"]
    assert grid["transform"].a == pytest.approx(TARGET_RES_M)
    assert grid["transform"].e == pytest.approx(-TARGET_RES_M)


def test_generate_national_grid_unfiltered_stays_within_bbox(tmp_path: Path) -> None:
    out_json = tmp_path / "tiles.json"
    tiles = generate_national_grid(out_json=out_json)

    expected_cols = round((BANGLADESH_BBOX[2] - BANGLADESH_BBOX[0]) / GRID_RESOLUTION_DEG)
    expected_rows = round((BANGLADESH_BBOX[3] - BANGLADESH_BBOX[1]) / GRID_RESOLUTION_DEG)
    assert len(tiles) == expected_cols * expected_rows == 744
    assert min(t.min_lon for t in tiles) == pytest.approx(BANGLADESH_BBOX[0])
    assert max(t.max_lon for t in tiles) == pytest.approx(BANGLADESH_BBOX[2])
    assert min(t.min_lat for t in tiles) == pytest.approx(BANGLADESH_BBOX[1])
    assert max(t.max_lat for t in tiles) == pytest.approx(BANGLADESH_BBOX[3])

    saved = json.loads(out_json.read_text())
    assert len(saved) == 744


@pytest.mark.parametrize("nodata_val", [-128, None])
def test_generate_national_grid_filtered_by_label_raster(tmp_path: Path, nodata_val: int | None) -> None:
    # Create a tiny synthetic WGS84 label raster covering tiles 89.4_24.2 and 89.6_24.2
    raster_path = tmp_path / "Boro_BGD_2017_V1.tif"
    arr = np.full((20, 40), -128 if nodata_val == -128 else 0, dtype=np.int16)
    # Left half (89.4..89.6): 25 boro pixels; right half (89.6..89.8): 5 boro pixels
    arr[5:10, 5:10] = 100
    arr[5:10, 25:26] = 100
    if nodata_val == -128:
        arr[0:5, 20:25] = 0  # non-rice valid pixel

    transform = from_bounds(89.4, 24.2, 89.8, 24.4, 40, 20)
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=20,
        width=40,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata_val,
    ) as dst:
        dst.write(arr, 1)

    tiles = generate_national_grid(boro_label_path=raster_path)
    ids = [t.tile_id for t in tiles]
    assert "89.4_24.2" in ids
    assert "89.6_24.2" in ids
    # Sorted descending by boro_pixels
    assert tiles[0].tile_id == "89.4_24.2"
    assert tiles[0].boro_pixels == 25
    assert tiles[1].boro_pixels == 5


def test_own_cell_mask_prevents_double_counting_between_neighbors() -> None:
    # Use coarse 500 m resolution for fast exact overlap checking between east-west neighbors
    t_left = get_tile_by_id("89.4_24.2")
    t_right = get_tile_by_id("89.6_24.2")
    g_left = t_left.get_utm_grid(res=500.0)
    g_right = t_right.get_utm_grid(res=500.0)

    mask_left = own_cell_mask(t_left.tile_id, g_left["transform"], (g_left["height"], g_left["width"]))
    mask_right = own_cell_mask(t_right.tile_id, g_right["transform"], (g_right["height"], g_right["width"]))

    # Both tiles share UTM coordinates in their rotated overlap strip; collect owned (x, y) centres
    def owned_coords(grid: dict, mask: np.ndarray) -> set[tuple[int, int]]:
        rows, cols = np.where(mask)
        tr = grid["transform"]
        xs = np.round(tr.c + (cols + 0.5) * tr.a).astype(int)
        ys = np.round(tr.f + (rows + 0.5) * tr.e).astype(int)
        return set(zip(xs.tolist(), ys.tolist(), strict=True))

    coords_left = owned_coords(g_left, mask_left)
    coords_right = owned_coords(g_right, mask_right)
    assert len(coords_left) > 0
    assert len(coords_right) > 0
    # Zero overlapping pixel centres claimed by both tiles
    assert coords_left.isdisjoint(coords_right)

    # Every owned coordinate in left tile indeed maps back into [89.4, 89.6) x [24.2, 24.4)
    to_wgs = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    xs_l, ys_l = zip(*coords_left, strict=True)
    lons, lats = to_wgs.transform(xs_l, ys_l)
    assert np.all((np.asarray(lons) >= 89.4) & (np.asarray(lons) < 89.6))
    assert np.all((np.asarray(lats) >= 24.2) & (np.asarray(lats) < 24.4))
