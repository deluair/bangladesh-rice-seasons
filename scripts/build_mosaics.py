"""Build one national GeoTIFF per year from the per-tile predictions in <work>/predictions.

Each pixel is taken from exactly one tile (the tile whose lat/lon cell holds its centre),
so overlapping tile grids are not double counted. 255 = no data.

    uv run python scripts/build_mosaics.py --work work
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Sequence
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge

from ricemap.national import YEARS
from ricemap.tiles import own_cell_mask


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
        for tif in tif_paths:
            tid = "_".join(tif.name.split("_")[:2])
            with rasterio.open(tif) as s:
                arr_tile = s.read(1)
                arr_tile[~own_cell_mask(tid, s.transform, s.shape)] = 255
                prof = s.profile | {"nodata": 255}
                if not prof.get("tiled", False):
                    prof.pop("blockxsize", None)
                    prof.pop("blockysize", None)
            masked_tif = tmp / tif.name
            with rasterio.open(masked_tif, "w", **prof) as d:
                d.write(arr_tile, 1)
            srcs.append(masked_tif)

        arr, tr = merge([str(p) for p in srcs], nodata=255, method="first")
        mosaic_prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": arr.shape[2],
            "height": arr.shape[1],
            "crs": "EPSG:32646",
            "transform": tr,
            "nodata": 255,
            "compress": "deflate",
            "predictor": 2,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(out_p, "w", **mosaic_prof) as d:
            d.write(arr[0], 1)
            d.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
            d.update_tags(bits="1=Aus, 2=Aman, 4=Boro; 255=no data", crs="EPSG:32646", pixel="20 m")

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
