"""Administrative unit aggregation module for district and upazila seasonal rice area.

Fetches geoBoundaries gbOpen ADM2 (districts) and ADM3 (upazilas), records the exact
license string, overlays administrative polygons with 20m prediction bitmasks in EPSG:32646,
and computes ground rice area (ha) by dividing projected pixel area by the UTM Zone 46N
areal scale factor at each tile centre (0.9992 to 1.0053 across the 413 Bangladesh tiles).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Proj, Transformer
from rasterio.crs import CRS
from rasterio.features import rasterize
from shapely import make_valid
from shapely.geometry import box, shape
from shapely.ops import transform

from ricemap.tiles import TARGET_CRS, extract_tile_id_from_filename, own_cell_mask, parse_tile_id

GEOBOUNDARIES_API = {
    "ADM2": "https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM2/",
    "ADM3": "https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM3/",
}
PIXEL_AREA_HA = 0.04  # Nominal 20m x 20m UTM grid = 400 m2 = 0.04 ha (before areal scale correction)
UTM = Proj(TARGET_CRS)


def fetch_admin_boundaries(
    level: str = "ADM2",
    cache_dir: str | Path = "data/geoboundaries",
    use_simplified: bool = False,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch geoBoundaries metadata and GeoJSON for BGD ADM2 or ADM3.

    Records the license field exactly as returned by the API.
    Returns (geojson_dict, api_metadata_dict).
    """
    if level not in ("ADM2", "ADM3"):
        raise ValueError(f"Unsupported level: {level}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_file = cache_dir / f"BGD_{level}_meta.json"
    gj_file = cache_dir / f"BGD_{level}.geojson"

    if meta_file.exists() and gj_file.exists() and not force:
        with open(meta_file) as f:
            api_meta = json.load(f)
        with open(gj_file) as f:
            gj = json.load(f)
        return gj, api_meta

    print(f"Fetching geoBoundaries {level} metadata from {GEOBOUNDARIES_API[level]}...")
    resp = requests.get(GEOBOUNDARIES_API[level], timeout=30)
    resp.raise_for_status()
    api_meta = resp.json()

    # Exact license string as returned by the API
    license_str = api_meta.get("boundaryLicense", "Unknown")
    print(f"geoBoundaries {level} License: '{license_str}'")

    download_url = (
        api_meta["simplifiedGeometryGeoJSON"]
        if use_simplified and "simplifiedGeometryGeoJSON" in api_meta
        else api_meta["gjDownloadURL"]
    )
    print(f"Downloading GeoJSON from {download_url}...")
    gj_resp = requests.get(download_url, timeout=60)
    gj_resp.raise_for_status()
    gj = gj_resp.json()

    tmp_meta = cache_dir / f".{meta_file.name}.{os.getpid()}.tmp"
    tmp_gj = cache_dir / f".{gj_file.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(api_meta, f, indent=2)
        with open(tmp_gj, "w", encoding="utf-8") as f:
            json.dump(gj, f, indent=2)
        os.replace(tmp_meta, meta_file)
        os.replace(tmp_gj, gj_file)
    finally:
        for tmp_p in (tmp_meta, tmp_gj):
            if tmp_p.exists():
                tmp_p.unlink()

    return gj, api_meta


def aggregate_rice_area_by_admin(
    pred_tifs: list[str | Path],
    admin_level: str = "ADM2",
    year: int = 2023,
    cache_dir: str | Path = "data/geoboundaries",
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Aggregate predicted seasonal rice area by administrative unit.

    Overlays each projected uint8 classification GeoTIFF with reprojected administrative polygons.
    Computes ground area in hectares as pixel count x grid pixel area / UTM areal scale factor
    at the tile centre (0.9992 near 93E to 1.0053 near 88E across Bangladesh).
    """
    gj, api_meta = fetch_admin_boundaries(level=admin_level, cache_dir=cache_dir)
    license_field = api_meta.get("boundaryLicense", "")

    wgs84_to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True).transform
    expected_crs = CRS.from_string(TARGET_CRS)

    # Prepare features and reproject geometries to EPSG:32646
    admin_units = []
    for feat in gj["features"]:
        props = feat.get("properties") or {}
        raw_geom = feat.get("geometry")
        if raw_geom is None:
            geom_utm = box(0.0, 0.0, 0.0, 0.0).intersection(box(1.0, 1.0, 2.0, 2.0))
        else:
            geom_wgs = shape(raw_geom)
            geom_utm = transform(wgs84_to_utm, geom_wgs)
            if not geom_utm.is_valid:
                geom_utm = make_valid(geom_utm)
        admin_units.append({
            "shapeID": props.get("shapeID", ""),
            "shapeName": props.get("shapeName", ""),
            "shapeGroup": props.get("shapeGroup", "BGD"),
            "shapeType": props.get("shapeType", admin_level),
            "geometry_utm": geom_utm,
            "bounds_utm": geom_utm.bounds,
        })

    # Accumulators for pixel counts and scale-corrected areas
    counts: dict[str, dict[str, int]] = {
        u["shapeID"]: {"Aus": 0, "Aman": 0, "Boro": 0, "any_rice": 0, "total_pixels": 0}
        for u in admin_units
    }
    if len(counts) != len(admin_units):
        raise ValueError(f"Duplicate shapeID entries found in {admin_level} boundaries GeoJSON")
    areas: dict[str, dict[str, float]] = {
        u["shapeID"]: {"Aus": 0.0, "Aman": 0.0, "Boro": 0.0, "any_rice": 0.0, "total": 0.0} for u in admin_units
    }

    seen_tile_ids: set[str] = set()
    for tif_p in pred_tifs:
        tif_p = Path(tif_p)
        if not tif_p.exists():
            raise FileNotFoundError(f"Prediction file not found: {tif_p}")

        tile_id = extract_tile_id_from_filename(tif_p)
        if tile_id in seen_tile_ids:
            raise ValueError(f"Duplicate tile_id {tile_id!r} in pred_tifs (would double-count pixels)")
        seen_tile_ids.add(tile_id)

        with rasterio.open(tif_p) as src:
            if src.dtypes[0] != "uint8":
                raise ValueError(f"Expected uint8 bitmask raster in {tif_p}, got {src.dtypes[0]}")
            if src.crs is None or src.crs != expected_crs:
                raise ValueError(f"Expected prediction raster CRS {TARGET_CRS}, got {src.crs} in {tif_p}")
            data = src.read(1)
            t_bounds = src.bounds
            tile_box = box(t_bounds.left, t_bounds.bottom, t_bounds.right, t_bounds.top)
            t_transform = src.transform
            t_shape = src.shape
            # Neighbouring tile grids overlap; count each pixel in exactly one tile.
            own = own_cell_mask(tile_id, t_transform, t_shape, crs=TARGET_CRS)
            if src.nodata is not None:
                own &= data != src.nodata
            if np.any(data[own] > 7):
                bad_vals = sorted(int(v) for v in np.unique(data[own & (data > 7)]))
                raise ValueError(
                    f"Unexpected non-nodata bitmask values {bad_vals} (> 7) in {tif_p}; "
                    "expected 0..7 or declared raster nodata"
                )
            # True ground area of a UTM pixel: projected pixel area (0.04 ha at 20 m)
            # divided by the UTM areal scale factor at the tile centre (0.9992 to 1.0053 across Bangladesh).
            lon0, lat0, lon1, lat1 = parse_tile_id(tile_id)
            grid_pixel_area_ha = abs(float(t_transform.determinant)) / 10000.0
            if grid_pixel_area_ha <= 0:
                raise ValueError(f"Degenerate raster transform (zero pixel area) in {tif_p}")
            px_ha = grid_pixel_area_ha / UTM.get_factors((lon0 + lon1) / 2, (lat0 + lat1) / 2).areal_scale

            # Unpack bitmask:
            # bit 1 = Aus, bit 2 = Aman, bit 4 = Boro
            aus_mask = (data & 1) > 0
            aman_mask = (data & 2) > 0
            boro_mask = (data & 4) > 0
            any_mask = (data & 7) > 0

            # Find overlapping admin units
            for u in admin_units:
                geom_utm = u["geometry_utm"]
                if geom_utm.is_empty or not tile_box.intersects(geom_utm):
                    continue

                # Clip geometry to tile box; skip zero-area boundary grazes (Points/LineStrings)
                clipped_geom = geom_utm.intersection(tile_box)
                if clipped_geom.is_empty or clipped_geom.area == 0.0:
                    continue

                # Rasterize polygon into tile grid (pixel-centre inclusion prevents boundary double-counting)
                poly_mask = (
                    rasterize(
                        [(clipped_geom, 1)],
                        out_shape=t_shape,
                        transform=t_transform,
                        fill=0,
                        dtype=np.uint8,
                    )
                    == 1
                )
                poly_mask &= own

                n_poly_pix = int(poly_mask.sum())
                if n_poly_pix == 0:
                    continue

                sid = u["shapeID"]
                n_aus = int((poly_mask & aus_mask).sum())
                n_aman = int((poly_mask & aman_mask).sum())
                n_boro = int((poly_mask & boro_mask).sum())
                n_any = int((poly_mask & any_mask).sum())

                counts[sid]["total_pixels"] += n_poly_pix
                counts[sid]["Aus"] += n_aus
                counts[sid]["Aman"] += n_aman
                counts[sid]["Boro"] += n_boro
                counts[sid]["any_rice"] += n_any

                areas[sid]["Aus"] += n_aus * px_ha
                areas[sid]["Aman"] += n_aman * px_ha
                areas[sid]["Boro"] += n_boro * px_ha
                areas[sid]["any_rice"] += n_any * px_ha
                areas[sid]["total"] += n_poly_pix * px_ha

    # Build results table
    rows = []
    for u in admin_units:
        sid = u["shapeID"]
        c = counts[sid]
        rows.append({
            "admin_level": admin_level,
            "shape_id": sid,
            "unit_name": u["shapeName"],
            "year": year,
            "pixel_count_total": c["total_pixels"],
            "aus_pixels": c["Aus"],
            "aman_pixels": c["Aman"],
            "boro_pixels": c["Boro"],
            "any_rice_pixels": c["any_rice"],
            "mapped_area_ha": round(areas[sid]["total"], 2),
            "aus_area_ha": round(areas[sid]["Aus"], 2),
            "aman_area_ha": round(areas[sid]["Aman"], 2),
            "boro_area_ha": round(areas[sid]["Boro"], 2),
            "any_rice_area_ha": round(areas[sid]["any_rice"], 2),
            "license": license_field,
        })

    agg_columns = [
        "admin_level",
        "shape_id",
        "unit_name",
        "year",
        "pixel_count_total",
        "aus_pixels",
        "aman_pixels",
        "boro_pixels",
        "any_rice_pixels",
        "mapped_area_ha",
        "aus_area_ha",
        "aman_area_ha",
        "boro_area_ha",
        "any_rice_area_ha",
        "license",
    ]
    df = pd.DataFrame(rows, columns=agg_columns)
    # Deterministic sort (breaks upazila name ties via shape_id)
    df.sort_values(by=["unit_name", "shape_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    if out_csv:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        try:
            df.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, out_p)
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()
        print(f"Saved {admin_level} aggregated rice area to {out_p}")

    return df
