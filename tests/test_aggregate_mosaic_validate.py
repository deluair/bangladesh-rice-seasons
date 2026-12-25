"""Tests for aggregation, mosaic building, BBS validation, diagnostics, CLI help, and published artifacts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Geod
from shapely.geometry import shape

from ricemap.aggregate import UTM, aggregate_rice_area_by_admin
from ricemap.tiles import get_tile_by_id, own_cell_mask, parse_tile_id
from ricemap.validate import (
    build_district_name_map,
    calendar_to_bbs_crop_year,
    load_bbs_season_totals,
    summarize_validation,
    validate_district_predictions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_prediction_tif(
    path: Path,
    tile_id: str,
    bitmask_val: int,
    nodata: int | None = None,
    res: float = 1000.0,
) -> Path:
    tile = get_tile_by_id(tile_id)
    grid = tile.get_utm_grid(res=res)
    arr = np.full((grid["height"], grid["width"]), bitmask_val, dtype=np.uint8)
    if nodata is not None:
        arr[: grid["height"] // 2, :] = nodata

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=1,
        dtype="uint8",
        crs=grid["crs"],
        transform=grid["transform"],
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
    return path


def _write_cached_admin_geojson(cache_dir: Path, level: str = "ADM2") -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Polygon spanning both 89.4_24.2 and 89.6_24.2
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "shapeID": "TEST_DIST_1",
                    "shapeName": "TestDistrict",
                    "shapeGroup": "BGD",
                    "shapeType": level,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [89.45, 24.25],
                            [89.75, 24.25],
                            [89.75, 24.35],
                            [89.45, 24.35],
                            [89.45, 24.25],
                        ]
                    ],
                },
            }
        ],
    }
    meta = {"boundaryLicense": "CC BY 3.0 IGO (synthetic test)"}
    (cache_dir / f"BGD_{level}.geojson").write_text(json.dumps(gj))
    (cache_dir / f"BGD_{level}_meta.json").write_text(json.dumps(meta))
    return gj


def test_aggregate_unpacks_bitmask_excludes_nodata_and_matches_geodesic_area(tmp_path: Path) -> None:
    cache_dir = tmp_path / "geoboundaries"
    gj = _write_cached_admin_geojson(cache_dir, "ADM2")

    # Bitmask 6 = Aman (2) + Boro (4), no Aus (1), at 1000 m grid resolution (100 ha nominal pixel)
    tif_a = _write_synthetic_prediction_tif(tmp_path / "89.4_24.2_2022_rice_20m.tif", "89.4_24.2", 6, res=1000.0)
    tif_b = _write_synthetic_prediction_tif(tmp_path / "tile_89.6_24.2_2022_rice_20m.tif", "89.6_24.2", 6, res=1000.0)

    df = aggregate_rice_area_by_admin([tif_a, tif_b], admin_level="ADM2", year=2022, cache_dir=cache_dir)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["pixel_count_total"] > 0
    assert row["aus_pixels"] == 0
    assert row["aman_pixels"] == row["pixel_count_total"]
    assert row["boro_pixels"] == row["pixel_count_total"]
    assert row["any_rice_pixels"] == row["pixel_count_total"]

    # Dynamic pixel area scaling: 1000 m pixels (~100 ha each) must match polygon's WGS84 geodesic area (~33,700 ha)
    geod = Geod(ellps="WGS84")
    geod_area_ha = abs(geod.geometry_area_perimeter(shape(gj["features"][0]["geometry"]))[0]) / 10000.0
    assert row["mapped_area_ha"] == pytest.approx(geod_area_ha, rel=0.05)

    # UTM areal scale factor at 89.5E is > 1.0, so corrected area is strictly less than n * 100 ha
    lon0, lat0, lon1, lat1 = parse_tile_id("89.4_24.2")
    scale = UTM.get_factors((lon0 + lon1) / 2, (lat0 + lat1) / 2).areal_scale
    assert scale > 1.0
    assert row["mapped_area_ha"] < row["pixel_count_total"] * 100.0

    # Duplicate tile_id in pred_tifs must raise rather than silently double-counting
    with pytest.raises(ValueError, match="Duplicate tile_id"):
        aggregate_rice_area_by_admin([tif_a, tif_a], admin_level="ADM2", year=2022, cache_dir=cache_dir)

    # Regression test: nodata=255 must NOT be counted as triple-cropped rice or total_pixels
    tif_nodata = _write_synthetic_prediction_tif(
        tmp_path / "89.4_24.2_2023_rice_20m.tif", "89.4_24.2", bitmask_val=0, nodata=255, res=1000.0
    )
    df_nd = aggregate_rice_area_by_admin([tif_nodata], admin_level="ADM2", year=2023, cache_dir=cache_dir)
    row_nd = df_nd.iloc[0]
    assert row_nd["aus_pixels"] == 0
    assert row_nd["aman_pixels"] == 0
    assert row_nd["boro_pixels"] == 0
    assert row_nd["any_rice_pixels"] == 0
    assert row_nd["pixel_count_total"] > 0

    with pytest.raises(ValueError, match="Unsupported level"):
        aggregate_rice_area_by_admin([tif_a], admin_level="ADM9", year=2022, cache_dir=cache_dir)
    with pytest.raises(FileNotFoundError):
        aggregate_rice_area_by_admin([tmp_path / "missing.tif"], admin_level="ADM2", year=2022, cache_dir=cache_dir)


def test_build_mosaics_merges_tiles_remaps_nodata_and_skips_missing_years(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_mosaics

    work = tmp_path / "work"
    pred_dir = work / "predictions"
    pred_dir.mkdir(parents=True)

    # Two overlapping tiles with distinct bitmask codes (1=Aus on left, 4=Boro on right)
    # Include non-255 input nodata (99) on left tile to verify remapping to 255
    t1 = _write_synthetic_prediction_tif(pred_dir / "89.4_24.2_2022_rice_20m.tif", "89.4_24.2", 1, nodata=99)
    t2 = _write_synthetic_prediction_tif(pred_dir / "tile_89.6_24.2_2022_rice_20m.tif", "89.6_24.2", 4)

    # CLI runs cleanly across all 3 years even though 2017 & 2023 are absent
    build_mosaics.main(["--work", str(work)])

    out_2022 = work / "bangladesh_rice_seasons_2022_20m.tif"
    assert out_2022.exists()
    assert not (work / "bangladesh_rice_seasons_2017_20m.tif").exists()

    with rasterio.open(out_2022) as src:
        arr = src.read(1)
        assert src.nodata == 255
        assert len(src.overviews(1)) == 5
        assert src.overviews(1)[:2] == [2, 4]
        assert src.tags()["bits"] == "1=Aus, 2=Aman, 4=Boro; 255=no data"
        assert src.tags()["pixel"] == "1000 m"
        assert int((arr == 99).sum()) == 0  # remapped to 255 nodata
        assert int((arr == 1).sum()) > 0
        assert int((arr == 4).sum()) > 0

    # Verify exact pixel counts match valid own_cell_mask counts of the two source tiles
    with rasterio.open(t1) as s1, rasterio.open(t2) as s2:
        expected_1 = int((own_cell_mask("89.4_24.2", s1.transform, s1.shape) & (s1.read(1) != 99)).sum())
        expected_4 = int(own_cell_mask("89.6_24.2", s2.transform, s2.shape).sum())
    with rasterio.open(out_2022) as src:
        arr = src.read(1)
        assert int((arr == 1).sum()) == expected_1
        assert int((arr == 4).sum()) == expected_4


def test_calendar_to_bbs_crop_year_and_standardized_district_matching(tmp_path: Path) -> None:
    # Boro harvested Jan-May of calendar year Y belongs to fiscal year (Y-1)-Y
    assert calendar_to_bbs_crop_year(2017, "Boro") == "2016-17"
    assert calendar_to_bbs_crop_year(2017, "Aus") == "2017-18"
    assert calendar_to_bbs_crop_year(2017, "Aman") == "2017-18"
    assert calendar_to_bbs_crop_year(2022, "Boro") == "2021-22"
    assert calendar_to_bbs_crop_year(2022, "Aman") == "2022-23"
    assert calendar_to_bbs_crop_year(2023, "Boro") == "2022-23"
    assert calendar_to_bbs_crop_year(2023, "Aus") == "2023-24"
    with pytest.raises(ValueError, match="Unknown season"):
        calendar_to_bbs_crop_year(2023, "Rabi")

    # Future BBS CSV with ASCII "Cox's Bazar" must match EXACT_MATCH instead of remapping to curly apostrophe
    df_map = build_district_name_map(
        ["Cox's Bazar", "Bogra", "UnknownDistrict"],
        ["Cox's Bazar", "Bogura"],
    )
    status = dict(zip(df_map["geoboundaries_district"], df_map["match_status"], strict=True))
    mapped = dict(zip(df_map["geoboundaries_district"], df_map["bbs_district"], strict=True))
    assert status == {"Bogra": "RENAMED_MATCH", "Cox's Bazar": "EXACT_MATCH", "UnknownDistrict": "UNMATCHED"}
    assert mapped["Cox's Bazar"] == "Cox's Bazar"
    assert mapped["Bogra"] == "Bogura"

    # Dynamic validatability: supplying a synthetic 2023-24 BBS CSV automatically enables 2023 Aus/Aman validation
    pred_csv = tmp_path / "pred.csv"
    bbs_csv = tmp_path / "bbs_2024.csv"
    pd.DataFrame([
        {
            "unit_name": "Dhaka",
            "pixel_count_total": 1000,
            "aus_area_ha": 100.0,
            "aman_area_ha": 200.0,
            "boro_area_ha": 300.0,
        }
    ]).to_csv(pred_csv, index=False)
    pd.DataFrame([
        {"season": "Aus", "year": "2023-24", "district": "Dhaka", "area_ha": 110.0, "table_title": "Total Aus"},
        {"season": "Aman", "year": "2023-24", "district": "Dhaka", "area_ha": 210.0, "table_title": "Total Aman"},
        {"season": "Boro", "year": "2022-23", "district": "Dhaka", "area_ha": 290.0, "table_title": "Total Boro"},
    ]).to_csv(bbs_csv, index=False)

    df_val = validate_district_predictions(pred_csv, bbs_csv, calendar_year=2023)
    assert df_val["validatable"].all()
    assert df_val.set_index("season")["bbs_area_ha"].to_dict() == {"Aus": 110.0, "Aman": 210.0, "Boro": 290.0}


def test_summarize_validation_exact_mathematical_identities_and_published_csvs() -> None:
    # 1. Exact synthetic identity: perfect predictions -> r=1, rho=1, R2=1, CCC=1, slope=1, intercept=0, RMSE=0
    perfect = pd.DataFrame([
        {"calendar_year": 2022, "season": "Boro", "bbs_year": "2021-22", "validatable": True,
         "predicted_area_ha": float(v), "bbs_area_ha": float(v)}
        for v in (100, 250, 500, 800)
    ])
    s_perf = summarize_validation(perfect).iloc[0]
    assert s_perf["pearson_r"] == 1.0
    assert s_perf["spearman_rho"] == 1.0
    assert s_perf["r2"] == 1.0
    assert s_perf["lin_ccc"] == 1.0
    assert s_perf["ols_slope"] == 1.0
    assert s_perf["ols_intercept_ha"] == 0.0
    assert s_perf["rmse_ha"] == 0.0
    assert s_perf["wape_pct"] == 0.0

    # 2. Pure scaling bias (pred = 0.5 * bbs): r=1.0, slope=0.5, intercept=0, WAPE=50%, CCC < 1.0
    scaled = perfect.copy()
    scaled["predicted_area_ha"] = scaled["bbs_area_ha"] * 0.5
    s_half = summarize_validation(scaled).iloc[0]
    assert s_half["pearson_r"] == 1.0
    assert s_half["ols_slope"] == 0.5
    assert s_half["ols_intercept_ha"] == 0.0
    assert s_half["wape_pct"] == 50.0
    assert s_half["lin_ccc"] < 0.7

    # 3. Verify exact published validation diagnostics for 2022 and 2023
    v22 = pd.read_csv(REPO_ROOT / "results" / "validation_2022.csv")
    v23 = pd.read_csv(REPO_ROOT / "results" / "validation_2023.csv")
    summary = summarize_validation(pd.concat([v22, v23], ignore_index=True))
    assert len(summary) == 4  # 2022 Aus/Aman/Boro + 2023 Boro
    by_key = summary.set_index(["calendar_year", "season"])
    assert by_key.loc[(2022, "Boro"), "map_to_bbs_ratio"] == pytest.approx(1.0063, abs=1e-4)
    assert by_key.loc[(2022, "Aman"), "pearson_r"] == pytest.approx(0.8931, abs=1e-4)
    assert by_key.loc[(2022, "Aman"), "lin_ccc"] == pytest.approx(0.6977, abs=1e-4)
    assert by_key.loc[(2022, "Aus"), "r2"] < 0.0
    assert by_key.loc[(2023, "Boro"), "pearson_r"] == pytest.approx(0.7781, abs=1e-4)


def test_published_bbs_validation_reproduces_committed_csvs_and_ascii_numerics() -> None:
    bbs_csv = REPO_ROOT / "data" / "bbs" / "district_rice_area.csv"
    # All numeric columns in BBS CSV must be pure ASCII digits (no Bengali numerals breaking numeric dtypes)
    raw_bbs = pd.read_csv(bbs_csv, dtype=str)
    for col in ("area_acres", "area_ha", "production_mt", "pdf_page"):
        assert raw_bbs[col].str.match(r"^[0-9]+(\.[0-9]+)?$").all(), f"Non-ASCII numeric found in {col}"

    totals = load_bbs_season_totals(bbs_csv)
    assert len(totals) == 64 * 3 * 2  # 64 districts x 3 seasons x 2 BBS years

    # All 64 districts reconcile cleanly with zero unmatched names
    committed_map = pd.read_csv(REPO_ROOT / "results" / "district_name_map.csv")
    assert len(committed_map) == 64
    assert (committed_map["match_status"] == "UNMATCHED").sum() == 0
    assert (committed_map["match_status"] == "RENAMED_MATCH").sum() == 13
    assert (committed_map["match_status"] == "EXACT_MATCH").sum() == 51

    recomputed_map = build_district_name_map(
        committed_map["geoboundaries_district"].tolist(),
        sorted(totals["district"].unique()),
    )
    pd.testing.assert_frame_equal(recomputed_map, committed_map)

    for year in (2022, 2023):
        recomputed = validate_district_predictions(
            REPO_ROOT / "results" / f"district_area_{year}.csv",
            bbs_csv,
            year,
        )
        committed = pd.read_csv(REPO_ROOT / "results" / f"validation_{year}.csv")
        pd.testing.assert_frame_equal(recomputed, committed)


def test_published_results_internal_consistency() -> None:
    # 1. ADM2 (64 districts) and ADM3 (544 upazilas) national totals agree within 0.25 ha
    #    and every administrative unit satisfies physical set bounds: max(s) <= any_rice <= sum(s) and <= total
    for year in (2017, 2022, 2023):
        adm2 = pd.read_csv(REPO_ROOT / "results" / f"district_area_{year}.csv")
        adm3 = pd.read_csv(REPO_ROOT / "results" / f"upazila_area_{year}.csv")
        assert len(adm2) == 64
        assert len(adm3) == 544
        for col in ("mapped_area_ha", "aus_area_ha", "aman_area_ha", "boro_area_ha", "any_rice_area_ha"):
            assert abs(adm2[col].sum() - adm3[col].sum()) < 0.25
        for df in (adm2, adm3):
            season_cols = ["aus_pixels", "aman_pixels", "boro_pixels"]
            assert (df["any_rice_pixels"] >= df[season_cols].max(axis=1)).all()
            assert (df["any_rice_pixels"] <= df[season_cols].sum(axis=1)).all()
            assert (df["any_rice_pixels"] <= df["pixel_count_total"]).all()

    # 2. test_metrics.json confusion counts and derived metrics match exactly
    tm = json.loads((REPO_ROOT / "results" / "test_metrics.json").read_text())
    for model_name in ("cnn", "logistic_regression"):
        m = tm[model_name]
        assert m["tiles"] == 42
        assert m["pixels"] == 33_623_081
        for season in ("Aus", "Aman", "Boro"):
            c = m[season]
            tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
            assert tp + fp + fn + tn == m["pixels"]
            assert c["precision"] == round(tp / (tp + fp), 4)
            assert c["recall"] == round(tp / (tp + fn), 4)
            assert c["f1"] == round(2 * tp / (2 * tp + fp + fn), 4)
            assert c["iou"] == round(tp / (tp + fp + fn), 4)

    # 3. gap_summary.json covers all 413 tile-years per mapped year
    gs = json.loads((REPO_ROOT / "results" / "gap_summary.json").read_text())
    for yr in ("2017", "2022", "2023"):
        assert gs[yr]["tile_years"] == 413


def test_cli_entrypoints_help() -> None:
    for cmd in (
        [sys.executable, "-m", "ricemap", "--help"],
        [sys.executable, "-m", "ricemap.national", "--help"],
        [sys.executable, str(REPO_ROOT / "scripts" / "build_mosaics.py"), "--help"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
