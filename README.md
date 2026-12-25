# bangladesh-rice-seasons

National 20 m seasonal paddy rice mapping for Bangladesh (**Aus**, **Aman**, and **Boro**) from Sentinel-1 C-band synthetic aperture radar (SAR) time series for **2017**, **2022**, and **2023**, aggregated to all **64 districts (ADM2)** and **544 upazilas (ADM3)** and benchmarked against the Bangladesh Bureau of Statistics (BBS).

## Problem Statement

Bangladesh cultivates rice across three overlapping annual cropping seasons:
- **Aus** (pre-monsoon rainfed, April–August)
- **Aman** (monsoon rainfed/floodplain, July–December)
- **Boro** (dry-season irrigated, January–May)

Official district crop area statistics from the BBS *Yearbook of Agricultural Statistics* arrive annually with a publication lag and no sub-district spatial detail. Optical satellite monitoring is severely obstructed during Aus and Aman by persistent monsoon cloud cover. This repository implements an open, reproducible pipeline using all-weather Sentinel-1 Radiometric Terrain Corrected (RTC) backscatter from the Microsoft Planetary Computer to classify each 20 m pixel independently across all three seasons (supporting single-, double-, and triple-cropped fields) and publish both national area tables and 20 m GeoTIFF bitmask maps.

## Pipeline Architecture & Methodology

```mermaid
flowchart TD
    A["0.2 deg National Grid (413 tiles) - ricemap/tiles.py (EPSG:32646, 20 m)"] --> B["Sentinel-1 RTC STAC Fetch - ricemap/s1.py (VV/VH power to dB)"]
    A --> C["2017 Consensus Labels (10 m to 20 m) - ricemap/labels.py (Singha et al. 2019)"]
    B --> D["30 x 12-Day Median Composites - ricemap/composite.py (1D linear gap-fill)"]
    C --> E["Spatial Tile Split (80/10/10, seed 42) - 330 train / 41 val / 42 test tiles"]
    D --> E
    E --> F["Float64 Normalization & Training - ricemap/model.py (CNN + Logistic Regression)"]
    F --> G["Validation IoU Threshold Calibration - ricemap/national.py (frozen on 41 val tiles)"]
    G --> H["One-Shot Test Evaluation - 42 test tiles (33,623,081 pixels)"]
    G --> I["2017 / 2022 / 2023 Tile Inference - ricemap/infer.py (uint8 bitmask GeoTIFFs)"]
    I --> J["National GeoTIFF Mosaics - scripts/build_mosaics.py (nodata=255)"]
    I --> K["UTM Scale-Corrected Aggregation - ricemap/aggregate.py (64 ADM2, 544 ADM3)"]
    K --> L["BBS Yearbook 2023 Reconciliation - ricemap/validate.py (crop-calendar join)"]
```

### Methodological Specifications

1. **National Tiling & De-duplication ([`ricemap/tiles.py`](ricemap/tiles.py)).** Bangladesh (`[88.0, 20.6, 92.8, 26.8]`) is partitioned into 0.2° × 0.2° geographic cells. Filtering against the 2017 label raster footprint yields **413 tiles** processed on snapped 20 m grids in UTM Zone 46N (`EPSG:32646`). Because a lon/lat box rotates in UTM, neighboring tile grids overlap; half-open geographic intervals (`own_cell_mask`, `[min_lon, max_lon) × [min_lat, max_lat)`) assign every 20 m pixel center to exactly one tile for training, evaluation, mosaicking, and aggregation.
2. **Sentinel-1 RTC Compositing ([`ricemap/s1.py`](ricemap/s1.py), [`ricemap/composite.py`](ricemap/composite.py)).** Anonymous Planetary Computer STAC queries (`sentinel-1-rtc`) retrieve VV and VH backscatter. Scenes are read at ~20 m overviews via `Resampling.average` in linear power, clamped at `1e-5` (`-50 dB`), converted to decibels (`10 * log10(power)`), bilinearly reprojected to the tile UTM grid, and reduced to **30 regular 12-day median composites** (360 days/year). Missing composites are filled per pixel/channel by 1D linear temporal interpolation (all-missing fallback `-20.0 dB`) and archived as compressed `float16` `.npz` files with per-tile gap statistics.
3. **2017 Training Labels ([`ricemap/labels.py`](ricemap/labels.py)).** The 10 m seasonal maps of Singha et al. (2019) are resampled to 20 m (`Resampling.average`) as rice area fractions; pixels with fraction `>= 0.5` are labeled positive. A separate footprint validity mask (`>= 50%` non-nodata 10 m cells) excludes out-of-country pixels (India and Bay of Bengal) from training and evaluation.
4. **Models & Spatial Split ([`ricemap/model.py`](ricemap/model.py), [`ricemap/national.py`](ricemap/national.py)).** Tiles (never pixels) are split **80/10/10** (`seed=42`, [`results/split.json`](results/split.json)): 330 train, 41 validation, and 42 test tiles. Channel normalization statistics are accumulated in `float64` across training pixels to avoid `float32` precision loss over >100M values. Models predict 3 independent sigmoid logits (`BCEWithLogitsLoss`):
   - **`TemporalRiceCNN` (production model):** 1D temporal CNN (`Conv1d(2->32, k=3)` + BatchNorm + ReLU + `MaxPool1d(2)` → `Conv1d(32->64, k=3)` + BatchNorm + ReLU + `AdaptiveAvgPool1d(1)` → `Linear(64->32)` + ReLU + Dropout(0.2) → `Linear(32->3)`).
   - **`BaselineLogisticRegression`:** linear baseline on the 60 flattened features (`30 VV + 30 VH`).
   - **`TemporalRiceTransformer`:** optional 2-layer temporal transformer encoder (`d_model=32`, 4 heads) available via CLI.
5. **Threshold Calibration ([`ricemap/national.py`](ricemap/national.py)).** At a naive `0.5` cutoff, the CNN predicted Boro on 10.3% of test pixels against a 20.6% label rate. Per-season thresholds are therefore grid-searched over `[0.05, 0.95]` (step `0.05`) to maximize IoU on the 41 validation tiles, stored in the checkpoint, and frozen before scoring the 42 test tiles once.
6. **Inference, Mosaics & Area Accounting ([`ricemap/infer.py`](ricemap/infer.py), [`ricemap/aggregate.py`](ricemap/aggregate.py), [`scripts/build_mosaics.py`](scripts/build_mosaics.py)).** The 2017-trained CNN runs over 2017, 2022, and 2023 composites to emit `uint8` bitmask GeoTIFFs. Ground area is computed as `pixel_count × 0.04 ha / areal_scale`, correcting for the `EPSG:32646` UTM areal scale factor at each tile center (`1.002`–`1.006` across Bangladesh), overlaid on geoBoundaries `gbOpen` ADM2 and ADM3 polygons.
7. **BBS Crop-Calendar Validation ([`ricemap/validate.py`](ricemap/validate.py)).** All 64 geoBoundaries districts reconcile 1-to-1 with BBS district names (51 exact, 13 spelling/script mappings in [`results/district_name_map.csv`](results/district_name_map.csv)). Calendar-year maps join to BBS fiscal crop years using harvest timing: 2022 Boro (`Jan–May 2022`) → BBS `2021-22`; 2022 Aus & Aman → BBS `2022-23`; 2023 Boro (`Jan–May 2023`) → BBS `2022-23`.

### Output Raster Bitmask Encoding

Release `v0.1.0` publishes one national GeoTIFF per year (`bangladesh_rice_seasons_{year}_20m.tif`: `EPSG:32646`, 20 m, `uint8`, DEFLATE, tiled 512×512, internal nearest-neighbor overviews `[2, 4, 8, 16, 32]`).

| Pixel Value | Binary | Seasonal Cropping Pattern |
|---:|:---:|---|
| `0` | `000` | No rice |
| `1` | `001` | Aus only |
| `2` | `010` | Aman only |
| `3` | `011` | Aus + Aman |
| `4` | `100` | Boro only |
| `5` | `101` | Aus + Boro |
| `6` | `110` | Aman + Boro |
| `7` | `111` | Triple-cropped (Aus + Aman + Boro) |
| `255` | — | No data (mosaic background outside owned tile cells) |

Mosaics cover the full 413-tile bounding grid (including border portions of India and the Bay of Bengal); only pixels inside the 64 Bangladesh ADM2 polygons enter the area tables.

## Verified Empirical Results

All published outputs live in [`results/`](results/): `district_area_{2017,2022,2023}.csv`, `upazila_area_{2017,2022,2023}.csv`, `validation_{2022,2023}.csv`, `district_name_map.csv`, `test_metrics.json`, `split.json`, and `gap_summary.json`.

### National Mapped Area (64 Districts, 544 Upazilas)

| Season | 2017 (ha) | 2022 (ha) | 2023 (ha) |
|---|---:|---:|---:|
| Aus | 2,269,672 | 1,678,819 | 1,758,175 |
| Aman | 4,290,560 | 3,881,200 | 4,124,876 |
| Boro | 4,726,679 | 4,844,697 | 4,515,677 |
| **Any rice (net physical area)** | **6,474,659** | **6,430,428** | **6,361,969** |

Mapped polygon area inside the 64 ADM2 boundaries is **13,985,088 ha** (`350,126,489` pixels) versus a geodesic polygon area of **13,985,202 ha** (103 ha of border slivers outside the 413-tile grid). ADM2 (64 districts) and ADM3 (544 upazilas) national sums agree within `0.20 ha` across every year and season.

### Held-Out 2017 Pixel-Level Test Metrics

Evaluated once on the 42 held-out test tiles (`33,623,081` valid own-cell pixels; [`results/test_metrics.json`](results/test_metrics.json)):

| Model | Season | Calibrated Threshold | Label Rate | Pred Rate | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **TemporalRiceCNN** | Aus | 0.25 | 9.3% | 12.0% | 0.497 | 0.641 | 0.560 | **0.389** |
| **TemporalRiceCNN** | Aman | 0.40 | 26.5% | 28.4% | 0.741 | 0.792 | 0.766 | **0.620** |
| **TemporalRiceCNN** | Boro | 0.30 | 20.6% | 31.6% | 0.474 | 0.726 | 0.574 | **0.402** |
| Logistic Regression | Aus | 0.20 | 9.3% | 13.3% | 0.468 | 0.668 | 0.551 | 0.380 |
| Logistic Regression | Aman | 0.30 | 26.5% | 27.3% | 0.711 | 0.732 | 0.721 | 0.564 |
| Logistic Regression | Boro | 0.20 | 20.6% | 36.1% | 0.374 | 0.656 | 0.476 | 0.312 |

The CNN outperforms the linear baseline on every season, with the largest gain on Boro (IoU `0.402` vs `0.312`) and the smallest on Aus (`0.389` vs `0.380`). Calibration raises Boro recall (`0.726`) at the cost of over-predicting 2017 Boro pixel share (`31.6%` vs `20.6%`).

### District-Level Validation Against BBS Yearbook 2023 (n = 64 Districts)

Computed directly from [`results/validation_2022.csv`](results/validation_2022.csv) and [`results/validation_2023.csv`](results/validation_2023.csv) against printed BBS season Total tables ([`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv)):

| Map Year | Season | BBS Year | Mapped Total (ha) | BBS Sum (ha) | Map / BBS | Pearson r | Median Abs. District Error |
|---|---|---|---:|---:|---:|---:|---:|
| 2022 | Boro | 2021-22 | 4,844,697 | 4,814,564 | **1.006** | 0.64 | 40.0% |
| 2023 | Boro | 2022-23 | 4,515,677 | 4,852,290 | **0.931** | 0.78 | 37.4% |
| 2022 | Aman | 2022-23 | 3,881,200 | 5,724,821 | **0.678** | **0.89** | 34.0% |
| 2022 | Aus | 2022-23 | 1,678,819 | 1,061,268 | 1.582 | 0.16 | 88.5% |

- **Boro:** National area lands within 7% of BBS in both 2022 (`+0.6%`) and 2023 (`-6.9%`), with moderate-to-strong cross-district correlation (`r = 0.64` in 2022, `r = 0.78` in 2023), though district-level dispersion remains substantial (median error 37–40%).
- **Aman:** Tracks the cross-district spatial distribution tightly (`r = 0.89`) but systematically undercounts total area by ~32%.
- **Aus:** **Not reliable at district level** (`+58%` national overestimate, `r = 0.16`, median error `88.5%`).
- **2023 Aus & Aman:** Belong to BBS crop year `2023-24` (requiring the 2024 yearbook) and are marked `validatable=False`.

*BBS Reference Integrity:* Only printed season Total tables are loaded (`load_bbs_season_totals`) so misprints in BBS component tables (such as Barguna HYV Aman `2021-22` reading 19 acres) do not propagate. Every extracted table is reconciled against its printed national total in [`data/bbs/CHECKS.md`](data/bbs/CHECKS.md) (district sums match printed totals within 5 ha for all Total tables: Aus 2022-23 printed `1,061,273 ha`, Aman 2022-23 `5,724,822 ha`, Boro 2021-22 `4,814,563 ha`, Boro 2022-23 `4,852,290 ha`).

### Sentinel-1 Temporal Gap Filling (413 Tile-Years per Year)

From [`results/gap_summary.json`](results/gap_summary.json):

| Year | Tile-Years | Mean Pixel Share with >=1 Gap | Mean Empty VV Bins (of 30) | Mean Empty VH Bins (of 30) |
|---|---:|---:|---:|---:|
| 2017 | 413 | 100.0% | 0.54 | 2.09 |
| 2022 | 413 | 1.2% | 0.31 | 0.31 |
| 2023 | 413 | 39.6% | 0.84 | 0.84 |

## Repository Structure

| Path | Role |
|---|---|
| [`ricemap/tiles.py`](ricemap/tiles.py) | 0.2° national tiling, UTM Zone 46N grid snapping, `own_cell_mask` de-duplication |
| [`ricemap/s1.py`](ricemap/s1.py) | Planetary Computer STAC search, linear-power overview read, dB conversion & reprojection |
| [`ricemap/composite.py`](ricemap/composite.py) | 30 × 12-day median compositing, gap metrics, 1D linear temporal interpolation |
| [`ricemap/labels.py`](ricemap/labels.py) | 10 m → 20 m fractional resampling & footprint validity masking for Singha et al. (2019) |
| [`ricemap/model.py`](ricemap/model.py) | `TemporalRiceCNN`, `TemporalRiceTransformer`, `BaselineLogisticRegression`, tile split, float64 normalization |
| [`ricemap/infer.py`](ricemap/infer.py) | Batched inference to DEFLATE-compressed `uint8` bitmask GeoTIFFs |
| [`ricemap/aggregate.py`](ricemap/aggregate.py) | geoBoundaries ADM2/ADM3 caching, bitmask unpacking, UTM areal scale-corrected summation |
| [`ricemap/validate.py`](ricemap/validate.py) | 64-district name reconciliation and BBS crop-calendar validation |
| [`ricemap/national.py`](ricemap/national.py) | End-to-end resumable national driver (grid → composites → train → calibrate → eval → stream → aggregate) |
| [`ricemap/__main__.py`](ricemap/__main__.py) | Single-stage CLI (`python -m ricemap <stage>`) |
| [`scripts/get_labels.sh`](scripts/get_labels.sh) | SHA-256 verified downloader for Singha et al. (2019) 2017 GeoTIFFs |
| [`scripts/build_mosaics.py`](scripts/build_mosaics.py) | National GeoTIFF mosaic builder with `own_cell_mask` clipping and overviews |
| [`scripts/verify.sh`](scripts/verify.sh) | Local verification gate (ruff lint, shell syntax, notebook JSON, pytest, leak & link checks) |
| [`notebooks/national_run.ipynb`](notebooks/national_run.ipynb) | Reproducible Colab GPU notebook for the full national run |
| [`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv) | Extracted BBS *Yearbook of Agricultural Statistics 2023* district tables |
| [`results/`](results/) | Published ADM2/ADM3 area tables, validation tables, split, test metrics, and gap summary |
| [`tests/`](tests/) | Offline unit, regression, and published-artifact consistency test suite (28 tests) |

## Quickstart & CLI Reference

### 1. Environment & Local Verification

```bash
uv sync
bash scripts/verify.sh
```

`scripts/verify.sh` runs Ruff linting, shell syntax validation, notebook JSON validation, the 28-test offline `pytest` suite (including exact reproduction of `results/split.json` and `results/validation_{2022,2023}.csv`), a privacy/path/secret scan, and a relative markdown link check.

### 2. Full Resumable National Run

```bash
# Download and SHA-256 verify Singha et al. (2019) 2017 label rasters
bash scripts/get_labels.sh labels_raw

# Execute all pipeline stages (each stage skips already-completed outputs)
uv run python -m ricemap.national \
  --work work \
  --labels-raw labels_raw \
  --bbs-csv data/bbs/district_rice_area.csv

# Build national 20 m uint8 mosaics with overviews
uv run python scripts/build_mosaics.py --work work
```

To smoke-test end-to-end on the first `N` tiles before launching a full run, pass `--limit 3` (or run a single stage via `--stage grid|composite17|labels|train|calibrate|eval|stream|reinfer|aggregate`). On a Colab A100 VM with 12 CPUs ([`notebooks/national_run.ipynb`](notebooks/national_run.ipynb)), the full 413-tile, 3-year run completed in ~7 h 10 min.

### 3. Single-Tile & Stage-Level CLI

```bash
uv run python -m ricemap tiles --labels-path labels_raw/Boro_BGD_2017_V1.tif --out work/tiles.json
uv run python -m ricemap s1-query --tile 89.4_24.2 --year 2022
uv run python -m ricemap composite --tile 89.4_24.2 --year 2022 --out-dir work/composites
uv run python -m ricemap labels --tile 89.4_24.2 --labels-dir labels_raw --out-dir work/labels
uv run python -m ricemap train --train-tiles 89.4_24.2 --model-type cnn --out work/models/cnn.pt
uv run python -m ricemap infer --model work/models/cnn.pt --comp-npz work/composites/89.4_24.2_2022_timeseries.npz
uv run python -m ricemap validate --pred-csv results/district_area_2022.csv --bbs-csv data/bbs/district_rice_area.csv --year 2022
```

## Limitations & Caveats

- **Temporal domain shift without new labels:** The classifier is trained exclusively on 2017 labels and applied directly to 2022 and 2023. Neither 2022 nor 2023 has pixel-level ground truth; validation is restricted to district totals against BBS.
- **Reference uncertainty:** BBS district figures are sample-survey estimates rather than error-free ground truth; discrepancies reflect errors in both satellite classification and official reporting.
- **Season-specific reliability:** Aus predictions are unreliable at district level (`r = 0.16`, `+58%` national overestimate), Aman undercounts total area by ~32% despite high spatial correlation (`r = 0.89`), and Boro exhibits 37–40% median district error despite close national totals.
- **v0.1.0 national run ingestion notes:** One Sentinel-1 scene-band read failed after three retries during the published run and was omitted from its 12-day composite. Some 2017 composites raised a `rasterio` `NotGeoreferencedWarning` during the run whose source was not traced and which was not independently rebuilt.

## Sources & Licenses

- **Sentinel-1 RTC:** Copernicus Sentinel data (2017, 2022, 2023), processed by ESA; RTC product hosted by the Microsoft Planetary Computer (`sentinel-1-rtc`).
- **2017 Seasonal Rice Labels:** Singha, M., Dong, J., Zhang, G., & Xiao, X. (2019). High resolution paddy rice maps in cloud-prone Bangladesh and Northeast India using Sentinel-1 data. *Scientific Data*, 6, 26. `doi:10.1038/s41597-019-0036-3`. Rasters: `doi:10.6084/m9.figshare.7873157.v1` (CC BY 4.0).
- **Administrative Boundaries:** geoBoundaries `gbOpen` BGD ADM2 and ADM3 (Creative Commons Attribution 3.0 Intergovernmental Organisations, CC BY 3.0 IGO).
- **Official District Statistics:** Bangladesh Bureau of Statistics, *Yearbook of Agricultural Statistics 2023* (`sha256: 5ccf7615ce397b2d1f768146b022795001793e7ec2b3664dad55de9c2ebee1aa`), extracted to [`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv) and audited in [`data/bbs/CHECKS.md`](data/bbs/CHECKS.md).
- **Code License:** [MIT](LICENSE) (Copyright © 2026 Md Deluair Hossen).
