"""Build one national GeoTIFF per year from the per-tile predictions in <work>/predictions.

Each pixel is taken from exactly one tile (the tile whose lat/lon cell holds its centre),
so overlapping tile grids are not double counted. 255 = no data.

    uv run python scripts/build_mosaics.py --work work
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge

from ricemap.national import YEARS
from ricemap.tiles import TARGET_CRS, extract_tile_id_from_filename, own_cell_mask


def build_year_mosaic(pred_tifs: Sequence[str | Path], out_path: str | Path) -> Path:
    """Merge per-tile uint8 prediction GeoTIFFs into one national GeoTIFF with overviews."""
    tif_paths = sorted(Path(p) for p in pred_tifs)
    if not tif_paths:
        raise ValueError("pred_tifs must contain at least one GeoTIFF path")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ricemap_mosaic_") as tmp_dir:
        tmp = Path(tmp_dir)
        srcs: list[Path] = []
        seen_tids: set[str] = set()
        mosaic_crs = None
        for idx, tif in enumerate(tif_paths):
            if not tif.exists():
                raise FileNotFoundError(f"Prediction file not found: {tif}")
            tid = extract_tile_id_from_filename(tif)
            if tid in seen_tids:
                raise ValueError(f"Duplicate tile_id {tid!r} in pred_tifs (would overlap in mosaic)")
            seen_tids.add(tid)
            with rasterio.open(tif) as s:
                if s.dtypes[0] != "uint8":
                    raise ValueError(f"Expected uint8 bitmask raster in {tif}, got {s.dtypes[0]}")
                if mosaic_crs is None:
                    mosaic_crs = s.crs
                elif s.crs != mosaic_crs:
                    raise ValueError(f"CRS mismatch in {tif}: {s.crs} != {mosaic_crs}")
                crs_str = str(s.crs) if s.crs is not None else TARGET_CRS
                arr_tile = s.read(1)
                own = own_cell_mask(tid, s.transform, s.shape, crs=crs_str)
                valid_owned = own if s.nodata is None else (own & (arr_tile != s.nodata))
                if np.any(arr_tile[valid_owned] > 7):
                    bad_vals = sorted(int(v) for v in np.unique(arr_tile[valid_owned & (arr_tile > 7)]))
                    raise ValueError(
                        f"Unexpected non-nodata bitmask values {bad_vals} (> 7) in {tif}; "
                        "expected 0..7 or declared raster nodata"
                    )
                if s.nodata is not None and s.nodata != 255:
                    arr_tile[arr_tile == s.nodata] = 255
                arr_tile[~own] = 255
                prof = s.profile | {"nodata": 255}
                if not prof.get("tiled", False):
                    prof.pop("blockxsize", None)
                    prof.pop("blockysize", None)
            masked_tif = tmp / f"{idx:04d}_{tif.name}"
            with rasterio.open(masked_tif, "w", **prof) as d:
                d.write(arr_tile, 1)
            srcs.append(masked_tif)

        arr, tr = merge([str(p) for p in srcs], nodata=255, method="first")
        crs_out = mosaic_crs if mosaic_crs is not None else TARGET_CRS
        res_m = math.hypot(float(tr.a), float(tr.d))
        pixel_tag = f"{round(res_m)} m" if abs(res_m - round(res_m)) < 1e-6 else f"{res_m:g} m"
        mosaic_prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": arr.shape[2],
            "height": arr.shape[1],
            "crs": crs_out,
            "transform": tr,
            "nodata": 255,
            "compress": "deflate",
            "predictor": 2,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
        }
        tmp_out = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp.tif"
        try:
            with rasterio.open(tmp_out, "w", **mosaic_prof) as d:
                d.write(arr[0], 1)
                d.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
                d.update_tags(bits="1=Aus, 2=Aman, 4=Boro; 255=no data", crs=str(crs_out), pixel=pixel_tag)
            os.replace(tmp_out, out_p)
        finally:
            if tmp_out.exists():
                tmp_out.unlink()

    print(f"{out_p}: {out_p.stat().st_size:,} bytes, shape {arr.shape[1:]}")
    return out_p


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build national 20 m rice-season GeoTIFF mosaics.")
    ap.add_argument("--work", required=True, help="Work directory containing predictions/")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS, help="Calendar years to mosaic")
    args = ap.parse_args(argv)

    work = Path(args.work)
    pred_dir = work / "predictions"
    for yr in args.years:
        tifs = sorted(pred_dir.glob(f"*_{yr}_rice_20m.tif"))
        if not tifs:
            print(f"[SKIP] No prediction GeoTIFFs found for {yr} in {pred_dir}")
            continue
        build_year_mosaic(tifs, work / f"bangladesh_rice_seasons_{yr}_20m.tif")


if __name__ == "__main__":
    main()
