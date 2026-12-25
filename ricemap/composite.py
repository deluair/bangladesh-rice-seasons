"""Temporal compositing and gap interpolation module for Sentinel-1 time series.

Groups acquisitions into 30 regular 12-day median bins per calendar year (360 days total),
evaluates temporal gaps in VV and VH channels, and applies 1D linear temporal interpolation
to fill any missing acquisitions. Stored as compressed float16 npz arrays.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ricemap.s1 import fetch_s1_band_20m, item_utc_datetime, query_s1_scenes
from ricemap.tiles import Tile

NUM_BINS = 30
BIN_DAYS = 12


def assign_items_to_bins(items: list[Any], year: int) -> dict[int, list[Any]]:
    """Partition STAC items into 30 regular 12-day temporal bins."""
    start_dt = datetime(year, 1, 1, tzinfo=timezone.utc)
    binned: dict[int, list[Any]] = {b: [] for b in range(NUM_BINS)}
    for it in items:
        dt_utc = item_utc_datetime(it)
        if dt_utc is None:
            continue
        b = (dt_utc - start_dt).days // BIN_DAYS
        if 0 <= b < NUM_BINS:
            binned[b].append(it)
    return binned


def compute_bin_median(arrays: list[np.ndarray]) -> np.ndarray:
    """Compute elementwise finite median without emitting All-NaN slice warnings.

    Non-finite entries (NaN, +inf, -inf) are treated as missing so infinities cannot
    contaminate medians.
    """
    if not arrays:
        raise ValueError("arrays must contain at least one 2D array")
    if len(arrays) == 1:
        single = arrays[0].astype(np.float32, copy=True)
        single[~np.isfinite(single)] = np.nan
        return single
    stack = np.stack([a.astype(np.float32, copy=False) for a in arrays], axis=0)
    finite_mask = np.isfinite(stack)
    if not finite_mask.all():
        stack = np.where(finite_mask, stack, np.nan)
    out = np.full(stack.shape[1:], np.nan, dtype=np.float32)
    valid = np.any(finite_mask, axis=0)
    if np.any(valid):
        out[valid] = np.nanmedian(stack[:, valid], axis=0)
    return out


def interpolate_temporal_gaps(data_pixels: np.ndarray, fallback_db: float = -20.0) -> np.ndarray:
    """Fill non-finite gaps along axis 1 (time) via vectorized 1D linear interpolation.

    Equivalent to per-pixel ``np.interp`` (constant edge clamping at leading/trailing gaps)
    with ``fallback_db`` for rows where every time step in a channel is non-finite.
    """
    if isinstance(fallback_db, bool) or not math.isfinite(fallback_db):
        raise ValueError(f"fallback_db must be finite, got {fallback_db!r}")
    if data_pixels.ndim != 3:
        raise ValueError(f"Expected 3D array [pixels, time, channels], got shape {data_pixels.shape}")
    filled_data = data_pixels.copy()
    n_pix, num_bins, n_ch = filled_data.shape
    if n_pix == 0 or num_bins == 0:
        return filled_data

    time_idx = np.arange(num_bins, dtype=np.int64)

    for c in range(n_ch):
        ch_data = filled_data[:, :, c]
        valid = np.isfinite(ch_data)
        bad_rows = np.where(~valid.all(axis=1))[0]
        if bad_rows.size == 0:
            continue

        sub = ch_data[bad_rows].astype(np.float64, copy=True)
        sub_valid = valid[bad_rows]
        all_missing = ~sub_valid.any(axis=1)

        if all_missing.any():
            sub[all_missing] = fallback_db

        has_valid = ~all_missing
        if has_valid.any():
            sv = sub[has_valid]
            vv = sub_valid[has_valid]
            idx = np.broadcast_to(time_idx, sv.shape)

            # Nearest valid observation to the left and right of every bin
            prev_idx = np.maximum.accumulate(np.where(vv, idx, -1), axis=1)
            next_idx = np.minimum.accumulate(np.where(vv, idx, num_bins)[:, ::-1], axis=1)[:, ::-1]

            # Clamp leading gaps to first valid value and trailing gaps to last valid value
            prev_clamped = np.where(prev_idx < 0, next_idx, prev_idx)
            next_clamped = np.where(next_idx >= num_bins, prev_clamped, next_idx)

            left_val = np.take_along_axis(sv, prev_clamped, axis=1)
            right_val = np.take_along_axis(sv, next_clamped, axis=1)
            span = np.maximum(next_clamped - prev_clamped, 1)
            weight = (idx - prev_clamped) / span
            interp_vals = left_val + weight * (right_val - left_val)

            sv = np.where(vv, sv, interp_vals)
            sub[has_valid] = sv

        ch_data[bad_rows] = sub.astype(ch_data.dtype, copy=False)
        filled_data[:, :, c] = ch_data

    return filled_data


def build_tile_timeseries(
    tile: Tile,
    year: int,
    out_dir: str | Path,
    max_workers: int = 8,
    force: bool = False,
) -> Path:
    """Build, interpolate, and save 20m Sentinel-1 time series for a tile-year.

    Outputs a compressed .npz archive containing:
      - data: float16 array of shape [pixels, 30, 2] (channels: 0=VV, 1=VH)
      - row, col: coordinate arrays of shape [pixels]
      - dst_crs, dst_transform, dst_shape
      - metadata: JSON string with gap statistics and processing metrics
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{tile.tile_id}_{year}_timeseries.npz"

    if out_npz.exists() and not force:
        try:
            # Check if file is readable and structurally complete
            with np.load(out_npz) as npz:
                required = {"data", "dst_crs", "dst_transform", "dst_shape", "metadata"}
                if required.issubset(npz.files) and npz["data"].ndim == 3 and npz["data"].shape[1] == NUM_BINS:
                    print(f"Tile {tile.tile_id} {year} already exists at {out_npz}. Skipping.")
                    return out_npz
        except Exception:  # noqa: BLE001
            print(f"Existing file {out_npz} corrupt; re-generating...")

    t0 = time.time()
    grid = tile.get_utm_grid()
    dst_crs = grid["crs"]
    dst_transform = grid["transform"]
    dst_width = grid["width"]
    dst_height = grid["height"]
    total_pixels = grid["total_pixels"]

    print(f"[{tile.tile_id} {year}] Querying S-1 RTC scenes...")
    items = query_s1_scenes(tile.bbox, year)
    print(f"[{tile.tile_id} {year}] Found {len(items)} scenes across 365 days.")

    binned_items = assign_items_to_bins(items, year)

    # Composites accumulator: shape [30, 2, height, width], channels: 0=VV, 1=VH
    composites = np.full((NUM_BINS, 2, dst_height, dst_width), np.nan, dtype=np.float32)

    t_fetch0 = time.time()
    bin_vvs: dict[int, list[np.ndarray]] = {b: [] for b in range(NUM_BINS)}
    bin_vhs: dict[int, list[np.ndarray]] = {b: [] for b in range(NUM_BINS)}

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_info = {}
        for b in range(NUM_BINS):
            for sc in binned_items[b]:
                f_vv = ex.submit(
                    fetch_s1_band_20m, sc, "vv", dst_crs, dst_transform, dst_width, dst_height, tile.bbox
                )
                future_to_info[f_vv] = (b, "vv")
                f_vh = ex.submit(
                    fetch_s1_band_20m, sc, "vh", dst_crs, dst_transform, dst_width, dst_height, tile.bbox
                )
                future_to_info[f_vh] = (b, "vh")

        for fut in as_completed(future_to_info):
            b_idx, pol = future_to_info[fut]
            arr = fut.result()
            if arr is not None:
                if pol == "vv":
                    bin_vvs[b_idx].append(arr)
                else:
                    bin_vhs[b_idx].append(arr)

    for b in range(NUM_BINS):
        vv_list = bin_vvs[b]
        vh_list = bin_vhs[b]
        if vv_list:
            composites[b, 0] = compute_bin_median(vv_list)
        if vh_list:
            composites[b, 1] = compute_bin_median(vh_list)

    t_fetch = time.time() - t_fetch0

    # Reshape from [30, 2, H, W] to [total_pixels, 30, 2]
    # Transpose to [H, W, 30, 2] then reshape to [H*W, 30, 2]
    composites_hwbc = np.transpose(composites, (2, 3, 0, 1))
    data_pixels = composites_hwbc.reshape((total_pixels, NUM_BINS, 2))

    # Gap analysis
    vv_nans = (~np.isfinite(data_pixels[:, :, 0])).sum(axis=1)
    vh_nans = (~np.isfinite(data_pixels[:, :, 1])).sum(axis=1)

    any_gap_mask = (vv_nans > 0) | (vh_nans > 0)
    any_gap_count = int(any_gap_mask.sum())
    any_gap_share = float(any_gap_count / total_pixels)
    vv_gap_share = float((vv_nans > 0).sum() / total_pixels)
    vh_gap_share = float((vh_nans > 0).sum() / total_pixels)

    print(
        f"[{tile.tile_id} {year}] Gap share: {any_gap_share * 100:.2f}% pixels have gaps "
        f"(VV: {vv_gap_share * 100:.2f}%, VH: {vh_gap_share * 100:.2f}%)"
    )

    # 1D Linear temporal interpolation
    t_interp0 = time.time()
    filled_data = interpolate_temporal_gaps(data_pixels)
    t_interp = time.time() - t_interp0

    # Verify no non-finite values remain
    if not np.isfinite(filled_data).all():
        raise RuntimeError(f"Non-finite values remain in {tile.tile_id} {year} time series!")

    # Coordinate grids (avoid int16 overflow on oversized custom grids)
    coord_dtype = np.int16 if max(dst_height, dst_width) <= np.iinfo(np.int16).max else np.int32
    row_grid, col_grid = np.indices((dst_height, dst_width), dtype=coord_dtype)
    row_flat = row_grid.ravel()
    col_flat = col_grid.ravel()

    # Cast to float16 and verify finiteness survives float16 range
    data_fp16 = filled_data.astype(np.float16)
    if not np.isfinite(data_fp16).all():
        raise RuntimeError(f"Float16 overflow/non-finite values in {tile.tile_id} {year} time series!")

    t_save0 = time.time()
    meta_dict = {
        "tile_id": tile.tile_id,
        "year": year,
        "bbox": tile.bbox,
        "total_pixels": total_pixels,
        "dst_crs": dst_crs,
        "dst_shape": [dst_height, dst_width],
        "res_m": grid["res"],
        "num_scenes": len(items),
        "gap_statistics": {
            "any_gap_share": any_gap_share,
            "vv_gap_share": vv_gap_share,
            "vh_gap_share": vh_gap_share,
            "vv_mean_empty_bins": float(vv_nans.mean()),
            "vh_mean_empty_bins": float(vh_nans.mean()),
        },
        "timings": {
            "fetch_seconds": round(t_fetch, 2),
            "interpolation_seconds": round(t_interp, 2),
            "total_seconds": round(time.time() - t0, 2),
        },
    }

    tmp_npz = out_dir / f".{out_npz.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_npz, "wb") as f:
            np.savez_compressed(
                f,
                data=data_fp16,
                row=row_flat,
                col=col_flat,
                dst_crs=dst_crs,
                dst_transform=np.array(dst_transform)[:6],
                dst_shape=np.array([dst_height, dst_width]),
                gap_share=np.float32(any_gap_share),
                metadata=json.dumps(meta_dict),
            )
        os.replace(tmp_npz, out_npz)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink()
    t_save = time.time() - t_save0

    file_size_bytes = out_npz.stat().st_size
    print(
        f"[{tile.tile_id} {year}] Saved {out_npz.name} ({file_size_bytes / (1024*1024):.2f} MB) "
        f"in {time.time() - t0:.2f}s (fetch: {t_fetch:.1f}s, interp: {t_interp:.2f}s, save: {t_save:.2f}s)"
    )
    return out_npz
