"""Tests for ricemap.tiles: grid tiling, UTM snapping, own-cell partition, and geodesic scale."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Geod, Proj, Transformer
from rasterio.transform import Affine, from_bounds
from shapely.geometry import Polygon
from shapely.ops import transform as shp_transform

from ricemap.tiles import (
    BANGLADESH_BBOX,
    GRID_RESOLUTION_DEG,
    TARGET_CRS,
    TARGET_RES_M,
    Tile,
    extract_tile_id_from_filename,
    generate_national_grid,
    get_tile_by_id,
    make_tile_id,
    own_cell_mask,
    parse_tile_id,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_tile_id_roundtrip_and_validation() -> None:
    tid = make_tile_id(89.4, 24.2)
    assert tid == "89.4_24.2"
    assert parse_tile_id(tid) == (89.4, 24.2, 89.6, 24.4)
    assert parse_tile_id("tile_89.4_24.2") == (89.4, 24.2, 89.6, 24.4)

    assert extract_tile_id_from_filename("89.4_24.2_2022_rice_20m.tif") == "89.4_24.2"
    assert extract_tile_id_from_filename("/tmp/pred/tile_89.4_24.2_2022_rice_20m.tif") == "89.4_24.2"

    with pytest.raises(ValueError, match="Invalid tile_id"):
        parse_tile_id("invalid")
    with pytest.raises(ValueError, match="numeric"):
        parse_tile_id("abc_def")
    with pytest.raises(ValueError, match="finite"):
        parse_tile_id("nan_24.2")
    with pytest.raises(ValueError, match="finite"):
        parse_tile_id("89.4_inf")
    with pytest.raises(ValueError, match="Cannot extract tile_id"):
        extract_tile_id_from_filename("single.tif")


def test_tile_utm_grid_snapping_and_lattice_alignment() -> None:
    t1 = get_tile_by_id("90.2_23.6")
    t2 = get_tile_by_id("90.4_23.6")
    g1 = t1.get_utm_grid()
    g2 = t2.get_utm_grid()

    assert g1["crs"] == TARGET_CRS
    assert g1["res"] == TARGET_RES_M
    assert g1["pixel_area_ha"] == pytest.approx(0.04)
    assert g1["minx"] % TARGET_RES_M == 0
    assert g1["miny"] % TARGET_RES_M == 0
    assert g1["maxx"] % TARGET_RES_M == 0
    assert g1["maxy"] % TARGET_RES_M == 0
    assert g1["width"] * g1["height"] == g1["total_pixels"]
    assert g1["transform"].a == pytest.approx(TARGET_RES_M)
    assert g1["transform"].e == pytest.approx(-TARGET_RES_M)

    # Adjacent tiles snap onto the exact same global 20 m UTM lattice
    assert (g2["minx"] - g1["minx"]) % TARGET_RES_M == 0
    assert (g2["maxy"] - g1["maxy"]) % TARGET_RES_M == 0

    with pytest.raises(ValueError, match="positive"):
        t1.get_utm_grid(res=0.0)
    with pytest.raises(ValueError, match="positive"):
        t1.get_utm_grid(res=-20.0)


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


def test_own_cell_mask_exact_four_tile_partition() -> None:
    """Four tiles meeting at (89.6, 24.4) partition the interior lattice with zero overlaps and zero holes."""
    tids = ["89.4_24.2", "89.6_24.2", "89.4_24.4", "89.6_24.4"]
    res = 500.0
    owned_sets: list[set[tuple[int, int]]] = []

    for tid in tids:
        grid = get_tile_by_id(tid).get_utm_grid(res=res)
        mask = own_cell_mask(tid, grid["transform"], (grid["height"], grid["width"]))
        rows, cols = np.where(mask)
        tr = grid["transform"]
        xs = np.round(tr.c + (cols + 0.5) * tr.a).astype(int)
        ys = np.round(tr.f + (rows + 0.5) * tr.e).astype(int)
        coords = set(zip(xs.tolist(), ys.tolist(), strict=True))
        assert len(coords) > 0
        owned_sets.append(coords)

    # Pairwise disjoint: zero double-counted pixel centres across all 4 tiles
    for i in range(4):
        for j in range(i + 1, 4):
            assert owned_sets[i].isdisjoint(owned_sets[j])

    # Union covers every global 500 m lattice pixel whose WGS84 centre falls inside [89.4, 89.8) x [24.2, 24.6)
    union = set().union(*owned_sets)
    to_wgs = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    xs_u, ys_u = zip(*union, strict=True)
    lons, lats = to_wgs.transform(xs_u, ys_u)
    assert np.all((np.asarray(lons) >= 89.4) & (np.asarray(lons) < 89.8))
    assert np.all((np.asarray(lats) >= 24.2) & (np.asarray(lats) < 24.6))

    # Build a single combined grid spanning all 4 cells and verify zero interior holes
    minx = min(x for x, _ in union) - int(res // 2)
    maxx = max(x for x, _ in union) + int(res // 2)
    miny = min(y for _, y in union) - int(res // 2)
    maxy = max(y for _, y in union) + int(res // 2)
    xs_all = np.arange(minx + res / 2, maxx, res)
    ys_all = np.arange(miny + res / 2, maxy, res)
    xx, yy = np.meshgrid(xs_all, ys_all)
    glon, glat = to_wgs.transform(xx, yy)
    in_quad = (glon >= 89.4) & (glon < 89.8) & (glat >= 24.2) & (glat < 24.6)
    expected = set(
        zip(
            np.round(xx[in_quad]).astype(int).tolist(),
            np.round(yy[in_quad]).astype(int).tolist(),
            strict=True,
        )
    )
    assert union == expected


def test_own_cell_mask_handles_rotated_affine_and_invalid_shape() -> None:
    # Verify non-zero rotation terms (b, d) are respected rather than ignored
    t = get_tile_by_id("90.0_24.0")
    g = t.get_utm_grid(res=1000.0)
    cx = (g["minx"] + g["maxx"]) / 2.0
    cy = (g["miny"] + g["maxy"]) / 2.0
    rot = Affine.translation(cx, cy) @ Affine.rotation(15.0) @ Affine.scale(1000.0, -1000.0)
    mask = own_cell_mask("90.0_24.0", rot, (4, 4))
    assert mask.shape == (4, 4)
    assert mask.any()

    with pytest.raises(ValueError, match="positive integers"):
        own_cell_mask("90.0_24.0", g["transform"], (0, 5))


def test_utm_areal_scale_range_and_geodesic_accuracy_across_all_413_tiles() -> None:
    """Verify the true EPSG:32646 areal scale range (0.9992-1.0053) and geodesic area correction."""
    split = json.loads((REPO_ROOT / "results" / "split.json").read_text())
    all_tiles = split["train"] + split["val"] + split["test"]
    assert len(all_tiles) == 413

    utm = Proj(TARGET_CRS)
    geod = Geod(ellps="WGS84")
    to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True).transform

    scales = []
    for tid in all_tiles:
        lon0, lat0, lon1, lat1 = parse_tile_id(tid)
        scales.append((utm.get_factors((lon0 + lon1) / 2, (lat0 + lat1) / 2).areal_scale, tid))

    min_s, min_tid = min(scales)
    max_s, max_tid = max(scales)
    assert min_s == pytest.approx(0.999224, abs=1e-5)
    assert max_s == pytest.approx(1.005307, abs=1e-5)
    assert sum(1 for s, _ in scales if s < 1.0) == 117

    # Scale-corrected UTM area matches WGS84 ellipsoid geodesic area to < 0.01% at both extremes
    for s, tid in ((min_s, min_tid), (max_s, max_tid)):
        lon0, lat0, lon1, lat1 = parse_tile_id(tid)
        poly_wgs = Polygon([(lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1)])
        geod_ha = abs(geod.geometry_area_perimeter(poly_wgs)[0]) / 10000.0
        utm_ha = shp_transform(to_utm, poly_wgs).area / 10000.0
        assert (utm_ha / s) == pytest.approx(geod_ha, rel=1e-4)


def test_tiles_adversarial_missing_label_negative_zero_and_filename_extensions(tmp_path: Path) -> None:
    """Missing label raster raises FileNotFoundError; negative-zero and compact filenames normalize cleanly."""
    with pytest.raises(FileNotFoundError, match="not found"):
        generate_national_grid(boro_label_path=tmp_path / "missing_Boro_BGD_2017_V1.tif")

    # Small negative coordinates that round to 0.0 at 1 decimal must never emit '-0.0'
    assert make_tile_id(-0.01, -0.04) == "0.0_0.0"

    # Compact filenames without extra underscore metadata and bare tile IDs
    assert extract_tile_id_from_filename("89.4_24.2.tif") == "89.4_24.2"
    assert extract_tile_id_from_filename("tile_89.4_24.2.npz") == "89.4_24.2"
    assert extract_tile_id_from_filename("89.4_24.2") == "89.4_24.2"

    # Inverted / non-finite bounds and boolean resolution must raise ValueError
    inverted = Tile(tile_id="89.4_24.2", min_lon=89.6, min_lat=24.2, max_lon=89.4, max_lat=24.4)
    with pytest.raises(ValueError, match="min < max"):
        inverted.get_utm_grid()
    nonfinite = Tile(tile_id="89.4_24.2", min_lon=float("nan"), min_lat=24.2, max_lon=89.6, max_lat=24.4)
    with pytest.raises(ValueError, match="finite"):
        nonfinite.get_utm_grid()
    with pytest.raises(ValueError, match="finite and positive"):
        get_tile_by_id("89.4_24.2").get_utm_grid(res=True)  # type: ignore[arg-type]


def test_generate_national_grid_and_s1_reject_or_skip_missing_crs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CRS-less label raster raises ValueError in generate_national_grid; CRS-less S1 skips without retrying."""
    from types import SimpleNamespace

    from ricemap.s1 import fetch_s1_band_20m

    nocrs_tif = tmp_path / "nocrs.tif"
    with rasterio.open(
        nocrs_tif,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs=None,
        transform=from_bounds(89.4, 24.2, 89.6, 24.4, 10, 10),
    ) as dst:
        dst.write(np.full((10, 10), 0.1, dtype=np.float32), 1)

    with pytest.raises(ValueError, match="no CRS"):
        generate_national_grid(boro_label_path=nocrs_tif)

    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=1000.0)
    fake_item = SimpleNamespace(id="S1_NOCRS", assets={"vv": SimpleNamespace(href=str(nocrs_tif))})
    sleep_calls: list[float] = []
    monkeypatch.setattr("ricemap.s1.pc.sign", lambda it: it)
    monkeypatch.setattr("ricemap.s1.time.sleep", lambda s: sleep_calls.append(s))

    res = fetch_s1_band_20m(
        fake_item, "vv", grid["crs"], grid["transform"], grid["width"], grid["height"], tile.bbox, max_retries=3
    )
    assert res is None
    assert sleep_calls == []
