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
from ricemap.s1 import fetch_s1_band_20m, item_utc_datetime, linear_power_to_db, query_s1_scenes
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

    with pytest.raises(ValueError, match="positive"):
        linear_power_to_db(raw, min_power=0.0)


def test_assign_items_to_bins_partitions_360_days_and_handles_naive_datetimes() -> None:
    items = [
        SimpleNamespace(id="jan01", datetime=datetime(2022, 1, 1, 6, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="jan12_naive", datetime=datetime(2022, 1, 12, 23, 59)),
        SimpleNamespace(id="jan13", datetime=datetime(2022, 1, 13, 0, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="dec26", datetime=datetime(2022, 12, 26, 12, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="dec30", datetime=datetime(2022, 12, 30, 12, 0, tzinfo=timezone.utc)),
        SimpleNamespace(id="missing_dt", datetime=None),
    ]
    binned = assign_items_to_bins(items, 2022)

    assert len(binned) == NUM_BINS
    assert [it.id for it in binned[0]] == ["jan01", "jan12_naive"]
    assert [it.id for it in binned[1]] == ["jan13"]
    assert [it.id for it in binned[29]] == ["dec26"]
    # Day 363 (Dec 30) lies outside the 30 x 12 = 360-day grid; None datetime skipped
    total_binned = sum(len(v) for v in binned.values())
    assert total_binned == 4


def test_assign_items_to_bins_handles_stac_properties_start_datetime_and_bad_iso() -> None:
    """STAC range items (datetime=None with properties.start_datetime) must bin consistently with query_s1_scenes."""
    range_item = SimpleNamespace(
        id="range_bin1",
        datetime=None,
        properties={"start_datetime": "2022-01-13T00:15:00Z"},
    )
    prop_dt_item = SimpleNamespace(
        id="prop_bin0",
        datetime=None,
        properties={"datetime": "2022-01-05T12:00:00+00:00"},
    )
    bad_iso_item = SimpleNamespace(
        id="bad_iso",
        datetime=None,
        properties={"start_datetime": "not-a-timestamp"},
    )

    assert item_utc_datetime(range_item) == datetime(2022, 1, 13, 0, 15, tzinfo=timezone.utc)
    assert item_utc_datetime(prop_dt_item) == datetime(2022, 1, 5, 12, 0, tzinfo=timezone.utc)
    assert item_utc_datetime(bad_iso_item) is None

    binned = assign_items_to_bins([range_item, prop_dt_item, bad_iso_item], 2022)
    assert [it.id for it in binned[0]] == ["prop_bin0"]
    assert [it.id for it in binned[1]] == ["range_bin1"]
    assert sum(len(v) for v in binned.values()) == 2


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

    with pytest.raises(ValueError, match="at least one"):
        compute_bin_median([])


def test_interpolate_temporal_gaps_fills_interior_edge_inf_and_all_nan() -> None:
    # 4 pixels, 5 time steps, 2 channels
    data = np.zeros((4, 5, 2), dtype=np.float32)
    # Pixel 0: interior gap at index 2 (between -10 and -14 -> -12) and edge gap at index 0
    data[0, :, 0] = [np.nan, -10.0, np.nan, -14.0, -16.0]
    data[0, :, 1] = [-20.0, -18.0, -16.0, -14.0, -12.0]
    # Pixel 1: all NaN in channel 0 -> fallback -20.0
    data[1, :, 0] = np.nan
    data[1, :, 1] = -15.0
    # Pixel 2: no gaps
    data[2, :, 0] = -8.0
    data[2, :, 1] = -17.0
    # Pixel 3: +inf / -inf only (no NaN) must still be interpolated rather than left non-finite
    data[3, :, 0] = [-10.0, np.inf, -14.0, -np.inf, -18.0]
    data[3, :, 1] = [np.inf, np.nan, -12.0, -np.inf, np.nan]

    filled = interpolate_temporal_gaps(data, fallback_db=-20.0)
    assert np.isfinite(filled).all()
    assert filled[0, 0, 0] == pytest.approx(-10.0)
    assert filled[0, 2, 0] == pytest.approx(-12.0)
    assert np.allclose(filled[1, :, 0], -20.0)
    assert np.allclose(filled[2, :, 0], -8.0)
    assert filled[3, :, 0] == pytest.approx([-10.0, -12.0, -14.0, -16.0, -18.0])
    assert np.allclose(filled[3, :, 1], -12.0)


def test_interpolate_temporal_gaps_matches_reference_np_interp_on_random_masks() -> None:
    """Vectorized interpolator matches per-row np.interp to float32 precision across random gap masks."""
    rng = np.random.default_rng(123)
    data = rng.uniform(-25.0, -3.0, size=(200, 30, 2)).astype(np.float32)
    mask = rng.random(data.shape) < 0.35
    data[mask] = np.nan
    # Force special edge cases: all-missing, single valid, leading-only, trailing-only
    data[0, :, 0] = np.nan
    data[1, :, 0] = np.nan
    data[1, 17, 0] = -11.25
    data[2, :10, 1] = np.nan
    data[3, 20:, 1] = np.nan

    actual = interpolate_temporal_gaps(data, fallback_db=-20.0)
    expected = data.copy()
    t = np.arange(30)
    for c in range(2):
        for r in range(data.shape[0]):
            row = expected[r, :, c]
            v = np.isfinite(row)
            expected[r, :, c] = -20.0 if not v.any() else np.interp(t, t[v], row[v])

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_fetch_s1_band_20m_happy_path_linear_average_clamp_and_reproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise full happy path: window read, linear average overview, clamp -> dB, reproject to UTM."""
    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=1000.0)

    # Write a synthetic WGS84 S1 linear-power GeoTIFF spanning the tile bbox with uniform 0.1 power (-10 dB)
    # on western half and 1e-8 (clamped to 1e-5 => -50 dB) on eastern half.
    tif_path = tmp_path / "s1_scene_vv.tif"
    arr = np.full((64, 64), 0.1, dtype=np.float32)
    arr[:, 32:] = 1e-8
    tr = from_bounds(89.35, 24.15, 89.65, 24.45, 64, 64)
    with rasterio.open(
        tif_path, "w", driver="GTiff", height=64, width=64, count=1, dtype="float32", crs="EPSG:4326", transform=tr
    ) as dst:
        dst.write(arr, 1)

    fake_item = SimpleNamespace(id="S1_HAPPY", assets={"vv": SimpleNamespace(href=str(tif_path))})
    monkeypatch.setattr("ricemap.s1.pc.sign", lambda it: it)

    out = fetch_s1_band_20m(
        fake_item,
        "vv",
        grid["crs"],
        grid["transform"],
        grid["width"],
        grid["height"],
        tile.bbox,
        max_retries=1,
    )
    assert out is not None
    assert out.shape == (grid["height"], grid["width"])
    assert out.dtype == np.float32
    # Deep west interior should be ~-10 dB; deep east interior should be clamped at ~-50 dB
    west_interior = out[grid["height"] // 4 : 3 * grid["height"] // 4, 2 : grid["width"] // 4]
    east_interior = out[grid["height"] // 4 : 3 * grid["height"] // 4, 3 * grid["width"] // 4 : -2]
    assert np.nanmedian(west_interior) == pytest.approx(-10.0, abs=0.5)
    assert np.nanmedian(east_interior) == pytest.approx(-50.0, abs=0.5)
    # Missing band returns None cleanly
    assert (
        fetch_s1_band_20m(
            fake_item, "vh", grid["crs"], grid["transform"], grid["width"], grid["height"], tile.bbox
        )
        is None
    )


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


def test_compute_bin_median_and_interpolation_inf_sanitization_and_invariants() -> None:
    """Infinities never poison bin medians; interpolation stays within row convex hull and guards fallback_db."""
    a1 = np.array([[np.inf, -10.0], [-np.inf, np.inf]], dtype=np.float32)
    a2 = np.array([[-14.0, -12.0], [np.nan, -np.inf]], dtype=np.float32)
    a1_orig = a1.copy()

    med_multi = compute_bin_median([a1, a2])
    assert med_multi[0, 0] == pytest.approx(-14.0)
    assert med_multi[0, 1] == pytest.approx(-11.0)
    assert np.isnan(med_multi[1, 0])
    assert np.isnan(med_multi[1, 1])

    med_single = compute_bin_median([a1])
    assert np.isnan(med_single[0, 0])
    assert med_single[0, 1] == pytest.approx(-10.0)
    assert np.isnan(med_single[1, 0])
    # Must not mutate caller buffer
    np.testing.assert_array_equal(a1, a1_orig)

    # Empty pixel array returns empty array with identical shape; non-finite fallback_db rejected
    empty = np.empty((0, 30, 2), dtype=np.float32)
    assert interpolate_temporal_gaps(empty).shape == (0, 30, 2)
    with pytest.raises(ValueError, match="fallback_db must be finite"):
        interpolate_temporal_gaps(empty, fallback_db=float("nan"))

    # Convex-hull property: every interpolated entry lies inside [min(finite), max(finite)] for rows with >=1 valid
    rng = np.random.default_rng(99)
    series = rng.uniform(-30.0, -2.0, size=(50, 30, 2)).astype(np.float32)
    series[rng.random(series.shape) < 0.4] = np.nan
    series[:, 0, 0] = -15.0  # ensure at least one valid entry in channel 0
    series[:, -1, 1] = -8.0  # ensure at least one valid entry in channel 1
    filled = interpolate_temporal_gaps(series)
    for c in range(2):
        row_min = np.nanmin(series[:, :, c], axis=1, keepdims=True)
        row_max = np.nanmax(series[:, :, c], axis=1, keepdims=True)
        assert np.all(filled[:, :, c] >= row_min - 1e-5)
        assert np.all(filled[:, :, c] <= row_max + 1e-5)


def test_s1_datetime_variants_positive_nodata_and_sas_sign_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify STAC dict/offset/fallback timestamps, positive nodata masking, SAS sign retry, and bbox validation."""
    # Offset timestamp: 2022-01-13 02:00+06:00 == 2022-01-12 20:00Z -> still bin 0 (day 11), NOT bin 1
    bst_dict_item = {"id": "bst_item", "properties": {"datetime": "2022-01-13T02:00:00+06:00"}}
    str_dt_item = SimpleNamespace(id="str_dt", datetime="2022-01-13T00:00:00z")
    fallback_item = SimpleNamespace(
        id="fallback",
        datetime=None,
        properties={"start_datetime": "invalid-ts", "datetime": "2022-01-25T06:00:00Z"},
    )
    assert item_utc_datetime(bst_dict_item) == datetime(2022, 1, 12, 20, 0, tzinfo=timezone.utc)
    assert item_utc_datetime(str_dt_item) == datetime(2022, 1, 13, 0, 0, tzinfo=timezone.utc)
    assert item_utc_datetime(fallback_item) == datetime(2022, 1, 25, 6, 0, tzinfo=timezone.utc)

    binned = assign_items_to_bins([bst_dict_item, str_dt_item, fallback_item], 2022)
    assert [it["id"] for it in binned[0]] == ["bst_item"]
    assert [it.id for it in binned[1]] == ["str_dt"]
    assert [it.id for it in binned[2]] == ["fallback"]

    # Positive nodata (9999.0) must become NaN rather than +40 dB; transient pc.sign failure must retry and succeed
    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=1000.0)
    tif_path = tmp_path / "s1_pos_nodata.tif"
    arr = np.full((64, 64), 9999.0, dtype=np.float32)
    arr[:, :32] = 0.1  # west half = -10 dB; east half = positive nodata sentinel 9999.0
    tr = from_bounds(89.35, 24.15, 89.65, 24.45, 64, 64)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=tr,
        nodata=9999.0,
    ) as dst:
        dst.write(arr, 1)

    sign_attempts = {"n": 0}

    def flaky_sign(it):
        sign_attempts["n"] += 1
        if sign_attempts["n"] == 1:
            raise ConnectionError("transient 503 from Planetary Computer SAS endpoint")
        return it

    fake_item = SimpleNamespace(id="S1_FLAKY", assets={"vv": SimpleNamespace(href=str(tif_path))})
    monkeypatch.setattr("ricemap.s1.pc.sign", flaky_sign)
    monkeypatch.setattr("ricemap.s1.time.sleep", lambda _s: None)

    out = fetch_s1_band_20m(
        fake_item, "vv", grid["crs"], grid["transform"], grid["width"], grid["height"], tile.bbox, max_retries=2
    )
    assert sign_attempts["n"] == 2
    assert out is not None
    # East half must be NaN (never +40 dB from unmasked 9999.0 nodata)
    east_interior = out[grid["height"] // 4 : 3 * grid["height"] // 4, 3 * grid["width"] // 4 : -2]
    assert np.isnan(east_interior).all()
    west_interior = out[grid["height"] // 4 : 3 * grid["height"] // 4, 2 : grid["width"] // 4]
    assert np.nanmedian(west_interior) == pytest.approx(-10.0, abs=0.5)

    # Invalid bbox / year rejected immediately before hitting network
    with pytest.raises(ValueError, match="min < max"):
        query_s1_scenes([90.0, 24.0, 89.0, 25.0], 2022)
    with pytest.raises(ValueError, match="year must be"):
        query_s1_scenes([89.0, 24.0, 90.0, 25.0], 1800)
