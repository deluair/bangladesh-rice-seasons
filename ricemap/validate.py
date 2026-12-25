"""BBS Ground-Truth Validation Module for District-Level Rice Area.

Joins predicted district rice areas with BBS Yearbook of Agricultural Statistics data.
Uses the printed season Total tables.
Handles the explicit district name reconciliation between geoBoundaries and BBS,
implements the Bangladesh July-June fiscal crop calendar mapping for any calendar year,
and computes district-level econometric and remote-sensing validation diagnostics.

Bangladesh crop-calendar mapping (July-June BBS fiscal year):
  - Boro (Jan-May harvest in calendar year Y) -> BBS fiscal year (Y-1)-Y
  - Aus  (Jul-Aug harvest in calendar year Y) -> BBS fiscal year Y-(Y+1)
  - Aman (Nov-Dec harvest in calendar year Y) -> BBS fiscal year Y-(Y+1)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEASONS = ("Aus", "Aman", "Boro")

# Explicit 1-to-1 name mapping between geoBoundaries ADM2 and BBS 64 districts
GEOBOUNDARIES_TO_BBS_DISTRICTS: dict[str, str] = {
    "Barisal": "Barishal",
    "Bogra": "Bogura",
    "Brahamanbaria": "Brahmanbaria",
    "Chittagong": "Chattogram",
    "Comilla": "Cumilla",
    "Cox's Bazar": "Cox\u2019s Bazar",  # ascii apostrophe to right curly apostrophe \u2019
    "Jessore": "Jashore",
    "Jhalokati": "Jhallokati",
    "Khagrachhari": "Khagrachari",
    "Maulvibazar": "Moulvibazar",
    "Nawabganj": "Chapai Nawabganj",
    "Netrakona": "Netrokona",
    "Panchagarh": "Panchagar",
}

_BENGALI_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def calendar_to_bbs_crop_year(calendar_year: int, season: str) -> str:
    """Map calendar year and rice season to Bangladesh's July-June BBS fiscal crop year.

    Boro is harvested in Apr-May of calendar year Y -> fiscal year (Y-1)-Y.
    Aus (Jul-Aug) and Aman (Nov-Dec) of calendar year Y -> fiscal year Y-(Y+1).
    """
    if isinstance(calendar_year, bool) or not isinstance(calendar_year, (int, np.integer)) or int(calendar_year) < 1900:
        raise ValueError(f"calendar_year must be an integer >= 1900, got {calendar_year!r}")
    yr = int(calendar_year)
    if season not in SEASONS:
        raise ValueError(f"Unknown season {season!r}; expected one of {SEASONS}")
    if season == "Boro":
        return f"{yr - 1}-{yr % 100:02d}"
    return f"{yr}-{(yr + 1) % 100:02d}"


def build_district_name_map(
    geoboundaries_districts: list[str],
    bbs_districts: list[str],
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Build explicit district name mapping table between geoBoundaries and BBS.

    Checks exact match first so standardized spellings in future BBS releases match
    directly, then falls back to GEOBOUNDARIES_TO_BBS_DISTRICTS if the alias target
    exists in bbs_districts.
    """
    rows = []
    bbs_set = set(bbs_districts)

    for g_name in sorted(geoboundaries_districts):
        if g_name in bbs_set:
            b_name = g_name
            status = "EXACT_MATCH"
        elif g_name in GEOBOUNDARIES_TO_BBS_DISTRICTS and GEOBOUNDARIES_TO_BBS_DISTRICTS[g_name] in bbs_set:
            b_name = GEOBOUNDARIES_TO_BBS_DISTRICTS[g_name]
            status = "RENAMED_MATCH"
        else:
            b_name = ""
            status = "UNMATCHED"

        rows.append({
            "geoboundaries_district": g_name,
            "bbs_district": b_name,
            "match_status": status,
        })

    df_map = pd.DataFrame(rows, columns=["geoboundaries_district", "bbs_district", "match_status"])
    if out_csv:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        try:
            df_map.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, out_p)
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()
        print(f"Saved district name map to {out_p}")

    return df_map


def load_bbs_season_totals(bbs_csv_path: str | Path) -> pd.DataFrame:
    """Load BBS district season totals from the printed Total tables.

    Each season has one printed total table (Aus TOTAL=LOCAL+HYV, Total Aman, Total Boro).
    The printed totals are used rather than summing the component tables, so a misprint
    in a component row (Barguna HYV Aman 2021-22 reads 19 acres) does not propagate.
    """
    df = pd.read_csv(bbs_csv_path)
    required = {"district", "season", "year", "table_title", "area_ha"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"BBS CSV missing required columns: {missing}")
    df["district"] = df["district"].astype(str).str.strip()
    df["season"] = df["season"].astype(str).str.strip()
    df["year"] = df["year"].astype(str).str.strip()
    df = df[df["district"].str.upper() != "BANGLADESH"]
    totals = df[df["table_title"].str.contains("total", case=False, na=False)].copy()
    if pd.api.types.is_string_dtype(totals["area_ha"]) or totals["area_ha"].dtype == object:
        totals["area_ha"] = (
            totals["area_ha"]
            .astype(str)
            .str.translate(_BENGALI_DIGIT_TRANS)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
    totals["area_ha"] = pd.to_numeric(totals["area_ha"], errors="raise")
    if not np.isfinite(totals["area_ha"]).all() or (totals["area_ha"] < 0).any():
        raise ValueError("BBS area_ha column contains non-finite or negative values")
    if totals.duplicated(["season", "year", "district"]).any():
        raise ValueError("Expected one printed total row per (season, year, district)")
    return totals[["season", "year", "district", "area_ha"]].reset_index(drop=True)


def _coerce_bool_series(series: pd.Series) -> np.ndarray:
    """Safely convert booleans, integers, or 'true'/'false' strings to a boolean mask."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    out = np.zeros(len(series), dtype=bool)
    for idx, val in enumerate(series):
        if isinstance(val, (bool, np.bool_)):
            out[idx] = bool(val)
        elif isinstance(val, (int, float, np.integer, np.floating)):
            out[idx] = bool(val) if np.isfinite(val) else False
        elif isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("true", "1", "yes"):
                out[idx] = True
            elif norm in ("false", "0", "no", ""):
                out[idx] = False
            else:
                raise ValueError(f"Cannot parse validatable flag {val!r} as boolean")
    return out


def validate_district_predictions(
    pred_district_csv: str | Path,
    bbs_csv_path: str | Path,
    calendar_year: int,
    out_csv: str | Path | None = None,
    name_map_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Join predicted district areas with BBS ground truth data.

    Applies the Bangladesh July-June BBS crop calendar dynamically against all
    (season, bbs_year) combinations available in bbs_csv_path.
    """
    # Validate calendar_year up front even if active_pred is empty
    calendar_to_bbs_crop_year(calendar_year, SEASONS[0])

    df_pred = pd.read_csv(pred_district_csv)
    required_pred_cols = {
        "unit_name",
        "pixel_count_total",
        "aus_area_ha",
        "aman_area_ha",
        "boro_area_ha",
    }
    missing_pred = sorted(required_pred_cols - set(df_pred.columns))
    if missing_pred:
        raise ValueError(f"Prediction CSV missing required columns: {missing_pred}")
    df_bbs = load_bbs_season_totals(bbs_csv_path)

    # Export name map
    bbs_districts = sorted(df_bbs["district"].unique())
    pred_districts = sorted(df_pred["unit_name"].unique())
    df_name_map = build_district_name_map(pred_districts, bbs_districts, out_csv=name_map_csv)

    name_dict = dict(zip(df_name_map["geoboundaries_district"], df_name_map["bbs_district"], strict=False))
    available_pairs = set(zip(df_bbs["season"], df_bbs["year"], strict=True))
    available_years = sorted(df_bbs["year"].unique())
    bbs_lookup = {
        (row.district, row.season, row.year): float(row.area_ha) for row in df_bbs.itertuples(index=False)
    }

    results = []

    # Filter to districts with mapped pixels > 0
    active_pred = df_pred[df_pred["pixel_count_total"] > 0]

    for _, row in active_pred.iterrows():
        g_name = row["unit_name"]
        b_name = name_dict.get(g_name, g_name)

        for season in SEASONS:
            col_name = f"{season.lower()}_area_ha"
            pred_ha = row.get(col_name, 0.0)
            bbs_year = calendar_to_bbs_crop_year(calendar_year, season)
            validatable = (season, bbs_year) in available_pairs

            # Preserve exact human-readable provenance notes for the published 2022/2023 yearbook runs
            if calendar_year == 2022 and validatable:
                note = "Validatable against BBS 2023 yearbook"
            elif calendar_year == 2023 and season == "Boro" and validatable:
                note = "Boro 2022-23 validatable (Jan-May 2023 harvest)"
            elif calendar_year == 2023 and season != "Boro" and not validatable:
                note = "Not in run/yearbook (Aus/Aman 2023-24 requires 2024 yearbook)"
            elif validatable:
                note = f"Validatable against BBS {bbs_year}"
            else:
                span = f"{available_years[0]} to {available_years[-1]}" if available_years else "none"
                note = f"Crop year {bbs_year} not in BBS table (available: {span})"

            bbs_val = bbs_lookup.get((b_name, season, bbs_year)) if validatable else None
            pred_finite = pred_ha is not None and np.isfinite(float(pred_ha))
            diff_ha = round(float(pred_ha) - bbs_val, 2) if (bbs_val is not None and pred_finite) else None
            ratio = (
                round(float(pred_ha) / bbs_val, 4)
                if (bbs_val is not None and bbs_val > 0 and pred_finite)
                else None
            )

            results.append({
                "calendar_year": calendar_year,
                "season": season,
                "geoboundaries_district": g_name,
                "bbs_district": b_name,
                "bbs_year": bbs_year,
                "validatable": validatable,
                "predicted_area_ha": pred_ha,
                "bbs_area_ha": bbs_val,
                "diff_ha": diff_ha,
                "pred_to_bbs_ratio": ratio,
                "notes": note,
            })

    val_columns = [
        "calendar_year",
        "season",
        "geoboundaries_district",
        "bbs_district",
        "bbs_year",
        "validatable",
        "predicted_area_ha",
        "bbs_area_ha",
        "diff_ha",
        "pred_to_bbs_ratio",
        "notes",
    ]
    df_res = pd.DataFrame(results, columns=val_columns)
    if out_csv:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        try:
            df_res.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, out_p)
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()
        print(f"Saved validation comparison to {out_p}")

    return df_res


def summarize_validation(df_val: pd.DataFrame) -> pd.DataFrame:
    """Compute district-level econometric and remote-sensing validation diagnostics.

    Groups validatable rows with finite BBS observations by (calendar_year, season, bbs_year)
    and reports national totals, bias, Pearson r, Spearman rho, Nash-Sutcliffe R2
    (1 - SSE/SST), Lin's Concordance Correlation Coefficient (CCC), OLS calibration
    (Pred = intercept + slope * BBS), RMSE, MAE, WAPE (area-weighted absolute % error),
    and median district absolute % error (MedAPE).
    """
    summary_cols = [
        "calendar_year",
        "season",
        "bbs_year",
        "n_districts",
        "mapped_total_ha",
        "bbs_total_ha",
        "total_diff_ha",
        "map_to_bbs_ratio",
        "pct_bias",
        "pearson_r",
        "spearman_rho",
        "r2",
        "lin_ccc",
        "ols_slope",
        "ols_intercept_ha",
        "rmse_ha",
        "mae_ha",
        "wape_pct",
        "median_ape_pct",
    ]
    if df_val.empty:
        return pd.DataFrame(columns=summary_cols)

    p_num = pd.to_numeric(df_val["predicted_area_ha"], errors="coerce")
    b_num = pd.to_numeric(df_val["bbs_area_ha"], errors="coerce")
    finite_pair = np.isfinite(p_num.to_numpy(dtype=np.float64)) & np.isfinite(b_num.to_numpy(dtype=np.float64))
    is_validatable = _coerce_bool_series(df_val["validatable"])
    keep = is_validatable & finite_pair
    if not np.any(keep):
        return pd.DataFrame(columns=summary_cols)
    valid = df_val.loc[keep].copy()
    valid["predicted_area_ha"] = p_num.loc[keep].to_numpy(dtype=np.float64)
    valid["bbs_area_ha"] = b_num.loc[keep].to_numpy(dtype=np.float64)

    rows = []
    for (cal_yr, season, bbs_yr), grp in valid.groupby(["calendar_year", "season", "bbs_year"], sort=False):
        p = grp["predicted_area_ha"].to_numpy(dtype=np.float64)
        b = grp["bbs_area_ha"].to_numpy(dtype=np.float64)
        n = len(p)

        mapped_total = float(p.sum())
        bbs_total = float(b.sum())
        total_diff = mapped_total - bbs_total
        ratio = mapped_total / bbs_total if bbs_total > 0 else np.nan
        pct_bias = (total_diff / bbs_total) * 100.0 if bbs_total > 0 else np.nan

        err = p - b
        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        wape = float(np.sum(np.abs(err)) / bbs_total * 100.0) if bbs_total > 0 else np.nan
        pos_b = b > 0
        med_ape = float(np.median(np.abs(err[pos_b]) / b[pos_b]) * 100.0) if np.any(pos_b) else np.nan

        var_b = float(np.var(b, ddof=0))
        var_p = float(np.var(p, ddof=0))
        sst = float(np.sum((b - b.mean()) ** 2))
        sse = float(np.sum(err**2))
        r2 = 1.0 - sse / sst if sst > 0 else np.nan

        if n >= 2 and var_b > 0:
            cov_bp = float(np.mean((b - b.mean()) * (p - p.mean())))
            ols_slope = cov_bp / var_b
            ols_intercept = float(p.mean() - ols_slope * b.mean())
            ccc_denom = var_b + var_p + float((b.mean() - p.mean()) ** 2)
            lin_ccc = (2.0 * cov_bp) / ccc_denom if ccc_denom > 0 else np.nan
            if var_p > 0:
                pearson_r = float(stats.linregress(b, p).rvalue)
                spearman_rho = float(stats.spearmanr(b, p).statistic)
            else:
                pearson_r = np.nan
                spearman_rho = np.nan
        else:
            pearson_r = np.nan
            ols_slope = np.nan
            ols_intercept = np.nan
            spearman_rho = np.nan
            lin_ccc = np.nan

        rows.append({
            "calendar_year": int(cal_yr),
            "season": str(season),
            "bbs_year": str(bbs_yr),
            "n_districts": n,
            "mapped_total_ha": round(mapped_total, 2),
            "bbs_total_ha": round(bbs_total, 2),
            "total_diff_ha": round(total_diff, 2),
            "map_to_bbs_ratio": round(ratio, 4) if np.isfinite(ratio) else np.nan,
            "pct_bias": round(pct_bias, 2) if np.isfinite(pct_bias) else np.nan,
            "pearson_r": round(pearson_r, 4) if np.isfinite(pearson_r) else np.nan,
            "spearman_rho": round(spearman_rho, 4) if np.isfinite(spearman_rho) else np.nan,
            "r2": round(r2, 4) if np.isfinite(r2) else np.nan,
            "lin_ccc": round(lin_ccc, 4) if np.isfinite(lin_ccc) else np.nan,
            "ols_slope": round(ols_slope, 4) if np.isfinite(ols_slope) else np.nan,
            "ols_intercept_ha": round(ols_intercept, 1) if np.isfinite(ols_intercept) else np.nan,
            "rmse_ha": round(rmse, 1),
            "mae_ha": round(mae, 1),
            "wape_pct": round(wape, 2) if np.isfinite(wape) else np.nan,
            "median_ape_pct": round(med_ape, 2) if np.isfinite(med_ape) else np.nan,
        })

    return pd.DataFrame(rows)
