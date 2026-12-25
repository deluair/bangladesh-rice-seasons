"""Sentinel-1 data access module for Microsoft Planetary Computer.

Uses anonymous SAS signing and fetches Radiometric Terrain Corrected (RTC)
Cloud-Optimized GeoTIFFs (sentinel-1-rtc).
Reads 20m overviews (average-resampling in linear power before dB conversion)
and reprojects to EPSG:32646 target grid.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as win_from_bounds

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION_ID = "sentinel-1-rtc"


def _validate_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 elements [min_lon, min_lat, max_lon, max_lat], got {bbox!r}")
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (min_lon, min_lat, max_lon, max_lat)):
        raise ValueError(f"bbox coordinates must be finite, got {bbox!r}")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(f"bbox must satisfy min < max on both axes, got {bbox!r}")
    return min_lon, min_lat, max_lon, max_lat


def _coerce_utc_datetime(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def item_utc_datetime(item: Any) -> datetime | None:
    """Extract a timezone-aware UTC datetime from a STAC item or GeoJSON feature mapping."""
    if isinstance(item, Mapping):
        props = item.get("properties") or {}
        candidates = (item.get("datetime"), props.get("start_datetime"), props.get("datetime"))
    else:
        props = getattr(item, "properties", None) or {}
        candidates = (getattr(item, "datetime", None), props.get("start_datetime"), props.get("datetime"))
    for raw in candidates:
        dt = _coerce_utc_datetime(raw)
        if dt is not None:
            return dt
    return None


def query_s1_scenes(
    bbox: list[float],
    year: int,
    collection: str = COLLECTION_ID,
    stac_url: str = STAC_API_URL,
) -> list[Any]:
    """Query Planetary Computer STAC for Sentinel-1 scenes covering bbox in a year."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    if isinstance(year, bool) or not isinstance(year, int) or year < 1900:
        raise ValueError(f"year must be an integer >= 1900, got {year!r}")
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"
    datetime_range = f"{start_date}/{end_date}"

    catalog = pystac_client.Client.open(stac_url)
    search = catalog.search(
        collections=[collection],
        bbox=[min_lon, min_lat, max_lon, max_lat],
        datetime=datetime_range,
    )
    items = [it for it in search.items() if item_utc_datetime(it) is not None]
    # Sort chronologically in UTC
    items.sort(key=lambda it: item_utc_datetime(it))
    return items


def linear_power_to_db(raw_linear: np.ndarray, min_power: float = 1e-5) -> np.ndarray:
    """Convert linear backscatter power to decibels, clamping positives to min_power (-50 dB)."""
    if isinstance(min_power, bool) or not math.isfinite(min_power) or min_power <= 0:
        raise ValueError(f"min_power must be finite and positive, got {min_power!r}")
    arr = np.asarray(raw_linear)
    valid_src = np.isfinite(arr) & (arr > 0)
    db_data = np.full(arr.shape, np.nan, dtype=np.float32)
    clamped = np.maximum(arr[valid_src], min_power)
    db_data[valid_src] = 10.0 * np.log10(clamped)
    return db_data


def fetch_s1_band_20m(
    item: Any,
    band: str,
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
    bbox: list[float],
    max_retries: int = 3,
) -> np.ndarray | None:
    """Fetch window from S1 RTC COG at ~20m overview, convert to dB, and reproject.

    Per decided design:
    - Reads S-1 at 20 m using COG overview with Resampling.average in linear power.
    - Clamps minimum linear power to 1e-5 (-50 dB).
    - Converts to dB scale: 10 * log10(power).
    - Reprojects to target grid in dst_crs at 20 m using bilinear resampling.
    """
    if isinstance(max_retries, bool) or max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries!r}")
    if dst_width <= 0 or dst_height <= 0:
        raise ValueError(f"Destination dimensions must be positive, got ({dst_width!r}, {dst_height!r})")
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    if band not in item.assets:
        return None

    for attempt in range(max_retries):
        try:
            signed = pc.sign(item)
            url = signed.assets[band].href
            with rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif",
                GDAL_HTTP_TIMEOUT="30",
                GDAL_HTTP_MAX_RETRY="3",
            ), rasterio.open(url) as src:
                if src.crs is None:
                    return None
                src_bounds = transform_bounds("EPSG:4326", src.crs, min_lon, min_lat, max_lon, max_lat)
                src_win = win_from_bounds(*src_bounds, src.transform)
                try:
                    src_win_clipped = src_win.intersection(Window(0, 0, src.width, src.height))
                except rasterio.errors.WindowError:
                    return None

                if src_win_clipped.width <= 0 or src_win_clipped.height <= 0:
                    return None

                # Compute 20m overview dimensions (~half resolution from native 10m)
                out_h = max(1, round(src_win_clipped.height / 2))
                out_w = max(1, round(src_win_clipped.width / 2))

                # Read linear power from 20m overview with average resampling
                raw_linear = src.read(
                    1,
                    window=src_win_clipped,
                    out_shape=(out_h, out_w),
                    resampling=Resampling.average,
                ).astype(np.float32, copy=False)
                if src.nodata is not None and not (
                    isinstance(src.nodata, (float, np.floating)) and np.isnan(src.nodata)
                ):
                    raw_linear = np.where(raw_linear == src.nodata, np.nan, raw_linear)

                # Filter valid positive finite values and convert to dB
                db_data = linear_power_to_db(raw_linear)

                # Window affine transform scaled for overview (use @ matmul per affine>=3)
                win_trans = rasterio.windows.transform(src_win_clipped, src.transform)
                scaled_trans = win_trans @ Affine.scale(
                    src_win_clipped.width / out_w,
                    src_win_clipped.height / out_h,
                )

                # Reproject to target grid
                dst_arr = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
                reproject(
                    source=db_data,
                    destination=dst_arr,
                    src_transform=scaled_trans,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
                return dst_arr

        except Exception as e:  # noqa: BLE001
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
            else:
                print(f"[WARN] Failed to fetch {item.id} {band} after {max_retries} attempts: {e}")
                return None
    return None
