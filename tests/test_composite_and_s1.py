"""Tests for ricemap.s1 and ricemap.composite."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from ricemap.composite import NUM_BINS, assign_items_to_bins, compute_bin_median, interpolate_temporal_gaps
from ricemap.s1 import fetch_s1_band_20m, linear_power_to_db
from ricemap.tiles import get_tile_by_id


def test_linear_power_to_db_conversion_and_clamping() -> None:
    raw = np.array([1.0, 0.1, 1e-8, 0.0, -0.5, np.nan, np.inf], dtype=np.float32)
    db = linear_power_to_db(raw)

    assert db[0] == pytest.approx(0.0, abs=1e-5)
    assert db[1] == pytest.approx(-10.0, abs=1e-5)
    assert db[2] == pytest.approx(-50.0, abs=1e-5)  # clamped to 1e-5
    assert np.isnan(db[3])
    assert np.isnan(db[4])
    assert np.isnan(db[5])
    assert np.isnan(db[6])


def test_assign_items_to_bins_partitions_360_days() -> None:
    items = [
        SimpleNamespace(id="jan01", datetime=datetime(2022, 1, 1, 6, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="jan12", datetime=datetime(2022, 1, 12, 23, 59, tzinfo=timezone.utc)),
        SimpleNamespace(id="jan13", datetime=datetime(2022, 1, 13, 0, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="dec26", datetime=datetime(2022, 12, 26, 12, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="dec30", datetime=datetime(2022, 12, 30, 12, 0, tzinfo=timezone.utc)),
    ]
    binned = assign_items_to_bins(items, 2022)

    assert len(binned) == NUM_BINS
    assert [it.id for it in binned[0]] == ["jan01", "jan12"]
    assert [it.id for it in binned[1]] == ["jan13"]
    assert [it.id for it in binned[29]] == ["dec26"]
    # Day 363 (Dec 30) lies outside the 30 x 12 = 360-day grid
    total_binned = sum(len(v) for v in binned.values())
    assert total_binned == 4


def test_compute_bin_median_has_no_runtime_warning_on_all_nan() -> None:
    a1 = np.array([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float32)
    a2 = np.array([[3.0, np.nan], [np.nan, 6.0]], dtype=np.float32)
    a3 = np.array([[5.0, np.nan], [2.0, np.nan]], dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        med = compute_bin_median([a1, a2, a3])

    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert med[0, 0] == pytest.approx(3.0)
    assert np.isnan(med[0, 1])
    assert med[1, 0] == pytest.approx(2.0)
    assert med[1, 1] == pytest.approx(5.0)


def test_interpolate_temporal_gaps_fills_interior_edge_and_all_nan() -> None:
    # 3 pixels, 5 time steps, 2 channels
    data = np.zeros((3, 5, 2), dtype=np.float32)
    # Pixel 0: interior gap at index 2 (between -10 and -14 -> -12) and edge gap at index 0
    data[0, :, 0] = [np.nan, -10.0, np.nan, -14.0, -16.0]
    data[0, :, 1] = [-20.0, -18.0, -16.0, -14.0, -12.0]
    # Pixel 1: all NaN in channel 0 -> fallback -20.0
    data[1, :, 0] = np.nan
    data[1, :, 1] = -15.0
    # Pixel 2: no gaps
    data[2, :, 0] = -8.0
    data[2, :, 1] = -17.0

    filled = interpolate_temporal_gaps(data, fallback_db=-20.0)
    assert not np.isnan(filled).any()
    assert filled[0, 0, 0] == pytest.approx(-10.0)
    assert filled[0, 2, 0] == pytest.approx(-12.0)
    assert np.allclose(filled[1, :, 0], -20.0)
    assert np.allclose(filled[2, :, 0], -8.0)


def test_fetch_s1_band_20m_disjoint_window_returns_none_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Write a synthetic GeoTIFF far away from tile 89.4_24.2 (e.g. around lon 10..11)
    tif_path = tmp_path / "far_away.tif"
    arr = np.full((16, 16), 0.1, dtype=np.float32)
    tr = from_bounds(10.0, 10.0, 10.2, 10.2, 16, 16)
    with rasterio.open(
        tif_path, "w", driver="GTiff", height=16, width=16, count=1, dtype="float32", crs="EPSG:4326", transform=tr
    ) as dst:
        dst.write(arr, 1)

    fake_item = SimpleNamespace(id="S1_TEST", assets={"vv": SimpleNamespace(href=str(tif_path))})
    monkeypatch.setattr("ricemap.s1.pc.sign", lambda it: it)

    sleep_calls: list[float] = []
    monkeypatch.setattr("ricemap.s1.time.sleep", lambda s: sleep_calls.append(s))

    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=1000.0)
    res = fetch_s1_band_20m(
        fake_item,
        "vv",
        grid["crs"],
        grid["transform"],
        grid["width"],
        grid["height"],
        tile.bbox,
        max_retries=3,
    )
    assert res is None
    assert sleep_calls == [], "Disjoint window should return None immediately without retrying"
