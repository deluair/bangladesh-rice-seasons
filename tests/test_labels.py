"""Tests for ricemap.labels: resampling, valid footprint masking, caching, and border-tile alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from ricemap.labels import SEASONS, extract_tile_labels
from ricemap.tiles import Tile


def _write_label_tif(
    path: Path,
    arr: np.ndarray,
    bounds: tuple[float, float, float, float],
    nodata: float | int = -128,
    dtype: str = "int16",
) -> None:
    h, w = arr.shape
    tr = from_bounds(*bounds, w, h)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=tr,
        nodata=nodata,
    ) as dst:
        dst.write(arr.astype(dtype), 1)


def test_extract_tile_labels_fractions_valid_and_caching(tmp_path: Path) -> None:
    # Small tile (0.02 deg) so test executes in milliseconds at 20m UTM
    tile = Tile(tile_id="89.4_24.2", min_lon=89.4, min_lat=24.2, max_lon=89.42, max_lat=24.22)
    labels_dir = tmp_path / "labels_raw"
    labels_dir.mkdir()
    bounds = (89.39, 24.19, 89.43, 24.23)

    # Aus: all rice (100); Aman: all non-rice (0); Boro: half nodata (-128), half rice (100)
    aus = np.full((80, 80), 100, dtype=np.int16)
    aman = np.zeros((80, 80), dtype=np.int16)
    boro = np.full((80, 80), 100, dtype=np.int16)
    # Mark western half of Aus/Aman/Boro as nodata (-128) to test footprint masking
    aus[:, :40] = -128
    aman[:, :40] = -128
    boro[:, :40] = -128

    _write_label_tif(labels_dir / "Aus_BGD_2017_V1.tif", aus, bounds)
    _write_label_tif(labels_dir / "Aman_BGD_2017_V1.tif", aman, bounds)
    _write_label_tif(labels_dir / "Boro_BGD_2017_V1.tif", boro, bounds)

    out_dir = tmp_path / "labels_out"
    res = extract_tile_labels(tile, labels_dir, out_dir=out_dir)

    n_pix = tile.get_utm_grid()["total_pixels"]
    assert res["labels"].shape == (n_pix, 3)
    assert res["valid"].shape == (n_pix,)
    assert res["fractions"].shape == (n_pix, 3)

    # Inside valid footprint (eastern half), Aus=1, Aman=0, Boro=1; deep inside nodata half, labels=0
    grid = tile.get_utm_grid()
    valid_bool = res["valid"].astype(bool)
    assert 0.35 < valid_bool.mean() < 0.65
    assert res["labels"][valid_bool, 0].mean() > 0.95
    assert res["labels"][valid_bool, 1].mean() == 0.0
    assert res["labels"][valid_bool, 2].mean() > 0.95
    labels_2d = res["labels"].reshape((grid["height"], grid["width"], 3))
    assert labels_2d[:, : grid["width"] // 4, :].sum() == 0

    # Cache hit returns identical arrays
    cached = extract_tile_labels(tile, labels_dir, out_dir=out_dir, force=False)
    np.testing.assert_array_equal(cached["labels"], res["labels"])
    np.testing.assert_array_equal(cached["valid"], res["valid"])


def test_extract_tile_labels_intersects_validity_across_seasons_and_handles_nan_nodata(tmp_path: Path) -> None:
    """Valid mask must exclude pixels that are nodata in Aman/Boro even if valid in Aus, incl. float NaN nodata."""
    tile = Tile(tile_id="89.4_24.2", min_lon=89.4, min_lat=24.2, max_lon=89.42, max_lat=24.22)
    labels_dir = tmp_path / "labels_raw"
    labels_dir.mkdir()
    bounds = (89.39, 24.19, 89.43, 24.23)

    # Aus valid everywhere; Aman has northern half as NaN nodata; Boro valid everywhere
    aus = np.full((80, 80), 100.0, dtype=np.float32)
    aman = np.full((80, 80), 100.0, dtype=np.float32)
    aman[:40, :] = np.nan
    boro = np.zeros((80, 80), dtype=np.float32)

    _write_label_tif(labels_dir / "Aus_BGD_2017_V1.tif", aus, bounds, nodata=np.nan, dtype="float32")
    _write_label_tif(labels_dir / "Aman_BGD_2017_V1.tif", aman, bounds, nodata=np.nan, dtype="float32")
    _write_label_tif(labels_dir / "Boro_BGD_2017_V1.tif", boro, bounds, nodata=np.nan, dtype="float32")

    res = extract_tile_labels(tile, labels_dir)
    grid = tile.get_utm_grid()
    valid_2d = res["valid"].reshape((grid["height"], grid["width"]))

    # Northern half must be marked invalid because Aman is NaN there; southern half must be valid
    assert valid_2d[: grid["height"] // 3, :].sum() == 0
    assert valid_2d[2 * grid["height"] // 3 :, :].mean() > 0.95


def test_extract_tile_labels_border_tile_does_not_shift_data(tmp_path: Path) -> None:
    """Regression test: tile overhanging top-left edge of raster must not shift data to origin."""
    # Raster covers only the southeastern quarter [89.41, 89.42] x [24.20, 24.21]
    tile = Tile(tile_id="89.4_24.2", min_lon=89.40, min_lat=24.20, max_lon=89.42, max_lat=24.22)
    labels_dir = tmp_path / "labels_raw"
    labels_dir.mkdir()
    se_bounds = (89.41, 24.20, 89.42, 24.21)

    for season in SEASONS:
        arr = np.full((40, 40), 100, dtype=np.int16)
        _write_label_tif(labels_dir / f"{season}_BGD_2017_V1.tif", arr, se_bounds)

    res = extract_tile_labels(tile, labels_dir)
    grid = tile.get_utm_grid()
    valid_2d = res["valid"].reshape((grid["height"], grid["width"]))

    # Top-left quadrant (outside raster bounds) must be invalid (0); bottom-right must be valid (1)
    h, w = valid_2d.shape
    assert valid_2d[: h // 3, : w // 3].sum() == 0
    assert valid_2d[2 * h // 3 :, 2 * w // 3 :].mean() > 0.8


def test_extract_tile_labels_missing_file_raises(tmp_path: Path) -> None:
    tile = Tile(tile_id="89.4_24.2", min_lon=89.4, min_lat=24.2, max_lon=89.42, max_lat=24.22)
    with pytest.raises(FileNotFoundError, match=r"Aus_BGD_2017_V1\.tif"):
        extract_tile_labels(tile, tmp_path)


def test_extract_tile_labels_uint8_untagged_nodata_and_missing_crs(tmp_path: Path) -> None:
    """Regression: overhanging a uint8 raster with nodata=None must mark out-of-bounds invalid, not wrap -128."""
    tile = Tile(tile_id="89.4_24.2", min_lon=89.40, min_lat=24.20, max_lon=89.42, max_lat=24.22)
    labels_dir = tmp_path / "u8_labels"
    labels_dir.mkdir()
    se_bounds = (89.41, 24.20, 89.42, 24.21)

    for season in SEASONS:
        arr = np.full((40, 40), 100, dtype=np.uint8)
        tr = from_bounds(*se_bounds, 40, 40)
        with rasterio.open(
            labels_dir / f"{season}_BGD_2017_V1.tif",
            "w",
            driver="GTiff",
            height=40,
            width=40,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=tr,
            nodata=None,
        ) as dst:
            dst.write(arr, 1)

    res = extract_tile_labels(tile, labels_dir)
    grid = tile.get_utm_grid()
    valid_2d = res["valid"].reshape((grid["height"], grid["width"]))
    h, w = valid_2d.shape
    assert valid_2d[: h // 3, : w // 3].sum() == 0
    assert valid_2d[2 * h // 3 :, 2 * w // 3 :].mean() > 0.8

    # Ungeoreferenced label raster (crs=None) raises explicit ValueError
    nocrs_dir = tmp_path / "nocrs"
    nocrs_dir.mkdir()
    for season in SEASONS:
        with rasterio.open(
            nocrs_dir / f"{season}_BGD_2017_V1.tif",
            "w",
            driver="GTiff",
            height=10,
            width=10,
            count=1,
            dtype="int16",
            crs=None,
            transform=from_bounds(*se_bounds, 10, 10),
        ) as dst:
            dst.write(np.zeros((10, 10), dtype=np.int16), 1)
    with pytest.raises(ValueError, match="no CRS"):
        extract_tile_labels(tile, nocrs_dir)
