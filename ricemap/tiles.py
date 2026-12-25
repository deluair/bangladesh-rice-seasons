"""Grid tiling module for bangladesh-rice-seasons.

Partitions Bangladesh land area into regular 0.2 deg x 0.2 deg geographic tiles
and maps each tile to the national standard projected coordinate system
(EPSG:32646, UTM Zone 46N) at 20-meter resolution.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as win_from_bounds

GRID_RESOLUTION_DEG = 0.2
TARGET_CRS = "EPSG:32646"
TARGET_RES_M = 20.0
# Bounding box encompassing all Bangladesh territory
BANGLADESH_BBOX = [88.0, 20.6, 92.8, 26.8]


@dataclass
class Tile:
    tile_id: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    boro_pixels: int = 0
    total_pixels_10m: int = 0

    @property
    def bbox(self) -> list[float]:
        return [self.min_lon, self.min_lat, self.max_lon, self.max_lat]

    def get_utm_grid(
        self, target_crs: str = TARGET_CRS, res: float = TARGET_RES_M
    ) -> dict[str, Any]:
        """Compute snapped UTM grid bounds, shape, and affine transform."""
        if isinstance(res, bool) or not math.isfinite(res) or res <= 0:
            raise ValueError(f"Resolution must be finite and positive, got {res!r}")
        if not all(math.isfinite(v) for v in (self.min_lon, self.min_lat, self.max_lon, self.max_lat)):
            raise ValueError(f"Tile bounds must be finite, got {self.bbox!r}")
        if self.min_lon >= self.max_lon or self.min_lat >= self.max_lat:
            raise ValueError(f"Tile bounds must satisfy min < max, got {self.bbox!r}")
        tb = transform_bounds("EPSG:4326", target_crs, self.min_lon, self.min_lat, self.max_lon, self.max_lat)
        minx = float(np.floor(tb[0] / res) * res)
        miny = float(np.floor(tb[1] / res) * res)
        maxx = float(np.ceil(tb[2] / res) * res)
        maxy = float(np.ceil(tb[3] / res) * res)
        width = round((maxx - minx) / res)
        height = round((maxy - miny) / res)
        transform = from_bounds(minx, miny, maxx, maxy, width, height)
        return {
            "crs": target_crs,
            "minx": minx,
            "miny": miny,
            "maxx": maxx,
            "maxy": maxy,
            "width": width,
            "height": height,
            "transform": transform,
            "res": res,
            "pixel_area_ha": (res * res) / 10000.0,  # 400 m2 = 0.04 ha at 20 m
            "total_pixels": width * height,
        }


def make_tile_id(min_lon: float, min_lat: float) -> str:
    if not (math.isfinite(min_lon) and math.isfinite(min_lat)):
        raise ValueError(f"Tile coordinates must be finite, got ({min_lon!r}, {min_lat!r})")
    lon = 0.0 if round(float(min_lon), 1) == 0.0 else float(min_lon)
    lat = 0.0 if round(float(min_lat), 1) == 0.0 else float(min_lat)
    return f"{lon:.1f}_{lat:.1f}"


def parse_tile_id(tile_id: str) -> tuple[float, float, float, float]:
    parts = tile_id.removeprefix("tile_").split("_")
    if len(parts) != 2:
        raise ValueError(f"Invalid tile_id {tile_id!r}; expected '<min_lon>_<min_lat>'")
    try:
        min_lon = float(parts[0])
        min_lat = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid tile_id {tile_id!r}; coordinates must be numeric") from exc
    if not (math.isfinite(min_lon) and math.isfinite(min_lat)):
        raise ValueError(f"Invalid tile_id {tile_id!r}; coordinates must be finite")
    return (
        round(min_lon, 4),
        round(min_lat, 4),
        round(min_lon + GRID_RESOLUTION_DEG, 4),
        round(min_lat + GRID_RESOLUTION_DEG, 4),
    )


def extract_tile_id_from_filename(path: str | Path) -> str:
    """Extract canonical '<min_lon>_<min_lat>' tile_id from a tile-prefixed artifact filename.

    Supports '<lon>_<lat>_...', 'tile_<lon>_<lat>_...', '<lon>_<lat>.tif', and bare '<lon>_<lat>'.
    """
    raw_name = Path(path).name
    name = re.sub(r"\.[A-Za-z][A-Za-z0-9]*$", "", raw_name.removeprefix("tile_"))
    parts = name.split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot extract tile_id from filename {raw_name!r}")
    candidate = f"{parts[0]}_{parts[1]}"
    min_lon, min_lat, _, _ = parse_tile_id(candidate)
    return make_tile_id(min_lon, min_lat)


def generate_national_grid(
    boro_label_path: str | Path | None = None,
    out_json: str | Path | None = None,
) -> list[Tile]:
    """Scan Bangladesh territory and identify all 0.2 deg tiles.

    If boro_label_path is given, keeps tiles with any valid (non-nodata) label pixel,
    i.e. every tile that touches the Bangladesh label footprint.
    """
    min_lon, min_lat, max_lon, max_lat = BANGLADESH_BBOX
    lon_bins = np.arange(min_lon, max_lon - 1e-6, GRID_RESOLUTION_DEG)
    lat_bins = np.arange(min_lat, max_lat - 1e-6, GRID_RESOLUTION_DEG)

    tiles: list[Tile] = []

    if boro_label_path is not None:
        boro_path = Path(boro_label_path)
        if not boro_path.exists():
            raise FileNotFoundError(f"Boro label raster not found: {boro_path}")
        with rasterio.open(boro_path) as src:
            if src.crs is None:
                raise ValueError(f"Boro label raster has no CRS: {boro_path}")
            full_window = Window(0, 0, src.width, src.height)
            needs_reproj = src.crs != rasterio.crs.CRS.from_epsg(4326)
            for lon in lon_bins:
                for lat in lat_bins:
                    cell_bounds = (lon, lat, lon + GRID_RESOLUTION_DEG, lat + GRID_RESOLUTION_DEG)
                    bounds = (
                        transform_bounds("EPSG:4326", src.crs, *cell_bounds)
                        if needs_reproj
                        else cell_bounds
                    )
                    w = win_from_bounds(*bounds, src.transform)
                    try:
                        w_clipped = w.intersection(full_window)
                    except rasterio.errors.WindowError:
                        continue
                    if w_clipped.width <= 0 or w_clipped.height <= 0:
                        continue
                    w_int = w_clipped.round_offsets().round_lengths()
                    try:
                        w_int = w_int.intersection(full_window)
                    except rasterio.errors.WindowError:
                        continue
                    if w_int.width <= 0 or w_int.height <= 0:
                        continue
                    data = src.read(1, window=w_int)
                    boro_pixels = int((data == 100).sum())
                    # Keep every tile that touches the label footprint (Bangladesh), not only
                    # tiles with 2017 Boro, so district totals cover the whole country.
                    if src.nodata is None:
                        valid_pixels = int(data.size)
                    elif isinstance(src.nodata, float) and np.isnan(src.nodata):
                        valid_pixels = int(np.isfinite(data).sum())
                    else:
                        valid_pixels = int((data != src.nodata).sum())
                    if valid_pixels > 0:
                        t = Tile(
                            tile_id=make_tile_id(lon, lat),
                            min_lon=round(float(lon), 4),
                            min_lat=round(float(lat), 4),
                            max_lon=round(float(lon + GRID_RESOLUTION_DEG), 4),
                            max_lat=round(float(lat + GRID_RESOLUTION_DEG), 4),
                            boro_pixels=boro_pixels,
                            total_pixels_10m=int(data.size),
                        )
                        tiles.append(t)
    else:
        for lon in lon_bins:
            for lat in lat_bins:
                t = Tile(
                    tile_id=make_tile_id(lon, lat),
                    min_lon=round(float(lon), 4),
                    min_lat=round(float(lat), 4),
                    max_lon=round(float(lon + GRID_RESOLUTION_DEG), 4),
                    max_lat=round(float(lat + GRID_RESOLUTION_DEG), 4),
                )
                tiles.append(t)

    tiles.sort(key=lambda t: t.boro_pixels, reverse=True)

    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        try:
            with open(tmp_p, "w", encoding="utf-8") as f:
                json.dump([asdict(t) for t in tiles], f, indent=2)
            os.replace(tmp_p, out_p)
        finally:
            if tmp_p.exists():
                tmp_p.unlink()

    return tiles


def get_tile_by_id(tile_id: str) -> Tile:
    min_lon, min_lat, max_lon, max_lat = parse_tile_id(tile_id)
    return Tile(
        tile_id=make_tile_id(min_lon, min_lat),
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat,
    )


def own_cell_mask(tile_id: str, transform: Any, shape: tuple[int, int], crs: str = TARGET_CRS) -> np.ndarray:
    """Boolean mask of pixels whose centres fall inside the tile's own lon/lat cell.

    A tile's UTM grid is the envelope of a rotated lon/lat box, so neighbouring grids
    overlap. Half-open intervals [min, max) assign every pixel centre to exactly one tile.
    """
    from pyproj import Transformer

    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"shape must be a pair of positive integers, got {shape!r}")
    min_lon, min_lat, max_lon, max_lat = parse_tile_id(tile_id)
    rows, cols = np.indices(shape)
    col_c = cols + 0.5
    row_c = rows + 0.5
    xs = transform.c + col_c * transform.a + row_c * transform.b
    ys = transform.f + col_c * transform.d + row_c * transform.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    return (lon >= min_lon) & (lon < max_lon) & (lat >= min_lat) & (lat < max_lat)
