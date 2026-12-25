# bangladesh-rice-seasons

National 20 m seasonal paddy rice mapping for Bangladesh (**Aus**, **Aman**, and **Boro**) from Sentinel-1 C-band synthetic aperture radar (SAR) time series for **2017**, **2022**, and **2023**, aggregated to all **64 districts (ADM2)** and **544 upazilas (ADM3)** and econometrically benchmarked against the Bangladesh Bureau of Statistics (BBS).

## Motivation & Policy Context

Bangladesh cultivates paddy rice across three overlapping annual cropping seasons. In the latest signed **BBS FY 2025-26 Final** crop estimates (signed `2026-12-21`, total **`41.106 million MT`** of clean rice across **`11.520 million ha`**, `3.568 MT/ha`, `+1.17%` YoY vs `40.630M MT` in FY 2024-25):
- **Aus** (pre-monsoon rainfed, April–August): **`2.708 million MT`** (`6.6%` of output; `0.945M ha`, `2.865 MT/ha`, `-3.05%` YoY)
- **Aman** (monsoon rainfed/floodplain, July–December): **`17.359 million MT`** (`42.2%` of output; `5.735M ha`, `3.027 MT/ha`, `+5.11%` YoY)
- **Boro** (dry-season irrigated, January–May): **`21.039 million MT`** (`51.2%` of output; `4.839M ha`, `4.347 MT/ha`, `-1.33%` YoY)

Official district surveys arrive annually with a publication lag and no sub-district spatial grid, while monsoon cloud cover blocks optical remote sensing throughout Aus and Aman. Measurement and revision gaps remain large: BBS's signed December 21, 2026 final Boro release (`21.039 MMT`) revised down the provisional DAE estimate cited in FPMU's *Bangladesh Food Situation Report* Vol. 145 (`22.53 MMT` Boro / `42.60 MMT` total) by **`-1.491 MMT` (`-6.62%`)**, alongside a December 24, 2026 final wheat revision to **`1.029 MMT`** (`1,028,781 MT`, `-1.18%` YoY across `277,279 ha`). BBS's final FY 2025-26 rice total (`41.106 MMT`) sits **`+9.18%` (`+3.46 MMT`)** above USDA FAS PSD's MY 2025/26 milled-rice estimate (`37.65 MMT`; Dec 10, 2026 WASDE-678; MY 2026/27 forecast `36.90 MMT`).

**Current Macro-Food, Input, Demographic & Climate-Risk Context (primary official releases checked `2026-12-25`, sealed in `deluair/bd-open-data@115a61c`):** Independent seasonal acreage tracking directly informs food-stock procurement, import timing, irrigation power pricing, fertilizer gas allocation, and monsoon disaster response for Bangladesh's **`175.69M`** population (2025 World Bank WDI; **`177.82M`** mid-2026 UN WPP 2024 projection, **`66.76%`** rural / `33.24%` urban; FY 2025-26 domestic clean rice output equals **`231.2 kg/capita`**). For FY 2026-27, DAE targets **`22.848 MMT`** of Boro across **`5.055M ha`** (`4.52 MT/ha`; `2026-11-09`), following FY 2025-26 foodgrain imports of **`8.60 MMT`** (`1.27 MMT` rice + `7.33 MMT` wheat; FPMU Vol. 145). In global grain and input markets (World Bank Pink Sheet Nov 2026, released `2026-12-02`), benchmark Thai 5% rice jumped **`+39.13%` YoY** to **`$512.00/mt`** and U.S. HRW wheat rose **`+14.27%` YoY** to **`$281.00/mt`**, while urea eased **`-51.64%`** from its April 2026 crisis peak (`$856.90/mt`) to **`$414.40/mt`** (`+1.25%` YoY) even as DAP stayed elevated at **`$779.80/mt`** (`+10.09%` YoY) — an import-parity squeeze that persists despite comfortable global cereal balances (FAO CSDB Dec 2026: **`2,999.9 MMT`** 2026/27 world cereal output including **`552.7 MMT`** milled rice, record **`979.9 MMT`** ending stocks, **`32.6%`** global cereal / **`38.3%`** rice stocks-to-use) alongside **`265.7M`** people in acute food insecurity across 47 countries (`87.5M` driven by weather extremes; GNAFC GRFC 2026). Domestically, Bangladesh's public foodgrain reserve held **`1,780,796 MT` of rice** (`2,096,911 MT` total excluding floating stocks; `2,102,298 MT` including floating; Ministry of Food live portal, ref. `2026-12-23`), Dhaka coarse rice (Guti Swarna) traded at **`BDT 39–44/kg` wholesale** and **`BDT 45–52/kg` retail** (MoFood/DAM, `2026-12-24`), food CPI inflation printed **`6.44%` YoY** against **`7.97%`** headline inflation with nominal agricultural wage growth at **`7.64%` YoY** (BBS, November 2026), and real agriculture GDP grew **`2.78%`** in FY 2025-26 provisional (up from **`2.42%`** in FY 2024-25 final; BBS; **`11.42%`** of GDP in 2025 per World Bank WDI `2026-12-16`). On the irrigated Boro energy-cost side, Strait of Hormuz vessel transits fell **`-96.26%`** to **`3.2/day`** in Dec 1–20 (IMF PortWatch live AIS, `2026-12-20`), keeping EIA STEO Dec 2026 Brent at **`$96.44/bbl`** (`$85.00/bbl` 2027f; Dec 22 spot `$93.05/bbl`) and Japan LNG cif at **`$16.66/MMBtu`** (`+49.42%` YoY); domestically, the LT-B agricultural irrigation power tariff stands at **`BDT 6.04/kWh`** (BERC Order No. 2026/22 & Review Order 2026/01, effective June 2026), while fertilizer plants received **`199.3 MMCFD`** of natural gas against **`329.0 MMCFD`** max demand on `2026-12-24` (Petrobangla) at **`BDT 29.25/m³`** (BERC Order No. 2025/20, effective December 2025). Cloud-penetrating SAR monitoring is particularly critical for rainfed Aus and Aman because Bangladesh remains among the world's most climate-exposed agrarian deltas: **ND-GAIN 2026** (data year 2024) scores Bangladesh **`37.04`** (rank **`#159`**, vulnerability `0.5435` vs readiness `0.2843`), **WorldRiskIndex 2026** ranks it **`#14/193`** (`25.70`), and **Germanwatch CRI 2027** ranks it **`#16`** long-term (`1996–2025`, `#34` in 2025).

*Validation Baseline & Vintage Note:* The satellite panel published in [`results/`](results/) covers **2017**, **2022**, and **2023**, and district-level econometric validation is anchored to the **BBS *Yearbook of Agricultural Statistics 2023*** (`2021-22` and `2022-23` crop years; [`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv)), in which Bangladesh harvested **39.10 million MT** across **11.64 million gross ha** in `2022-23` (Boro 20.77M MT / 4.85M ha at 4.28 MT/ha, Aman 15.43M MT / 5.72M ha, Aus 2.90M MT / 1.06M ha). BBS has since published the *Yearbook of Agricultural Statistics 2025* (FY 2024-25, released `2026-06-30`) and the signed FY 2025-26 seasonal finals above; all pipeline modules dynamically support newer Sentinel-1 calendar years and newer BBS crop-year tables once supplied.

## Pipeline Architecture & Methodology

```mermaid
flowchart TD
    A["0.2 deg National Grid (413 tiles) - ricemap/tiles.py (EPSG:32646, 20 m)"] --> B["Sentinel-1 RTC STAC Fetch - ricemap/s1.py (VV/VH power to dB)"]
    A --> C["2017 Consensus Labels (10 m to 20 m) - ricemap/labels.py (Singha et al. 2019)"]
    B --> D["30 x 12-Day Median Composites - ricemap/composite.py (vectorized 1D gap-fill)"]
    C --> E["Spatial Tile Split (80/10/10, seed 42) - 330 train / 41 val / 42 test tiles"]
    D --> E
    E --> F["Chan Parallel Float64 Normalization & Training - ricemap/model.py (CNN + LogReg)"]
    F --> G["Validation IoU Threshold Calibration - ricemap/national.py (frozen on 41 val tiles)"]
    G --> H["One-Shot Test Evaluation - 42 test tiles (33,623,081 pixels)"]
    G --> I["2017 / 2022 / 2023 Tile Inference - ricemap/infer.py (uint8 bitmask GeoTIFFs)"]
    I --> J["National GeoTIFF Mosaics - scripts/build_mosaics.py (nodata=255)"]
    I --> K["UTM Areal Scale-Corrected Aggregation - ricemap/aggregate.py (64 ADM2, 544 ADM3)"]
    K --> L["BBS Crop-Calendar Reconciliation & Diagnostics - ricemap/validate.py"]
```

### Methodological Specifications

1. **National Tiling & Exact Lattice Partition ([`ricemap/tiles.py`](ricemap/tiles.py)).** Bangladesh (`[88.0, 20.6, 92.8, 26.8]`) is partitioned into 0.2° × 0.2° geographic cells. Filtering against the 2017 label raster footprint yields **413 tiles** snapped to a single shared 20 m lattice in UTM Zone 46N (`EPSG:32646`). Because a geographic rectangle rotates in UTM, neighboring tile envelopes overlap; half-open geographic intervals (`own_cell_mask`, `[min_lon, max_lon) × [min_lat, max_lat)`) assign every 20 m pixel center to exactly one tile with zero overlap and zero interior gaps across training, evaluation, mosaicking, and aggregation.
2. **Sentinel-1 RTC Compositing ([`ricemap/s1.py`](ricemap/s1.py), [`ricemap/composite.py`](ricemap/composite.py)).** Anonymous Planetary Computer STAC queries (`sentinel-1-rtc`) retrieve VV and VH backscatter. Scenes are read at ~20 m overviews via `Resampling.average` in linear power, clamped at `1e-5` (`-50 dB`), converted to decibels (`10 * log10(power)`), bilinearly reprojected to the tile UTM grid, and reduced to **30 regular 12-day median composites** (360 days/year). Missing or non-finite composites are filled per pixel and channel by vectorized 1D linear temporal interpolation (constant edge clamping; all-missing fallback `-20.0 dB`) and atomically archived as compressed `float16` `.npz` files with per-tile gap statistics.
3. **2017 Training Labels ([`ricemap/labels.py`](ricemap/labels.py)).** The 10 m seasonal maps of Singha et al. (2019) are resampled to 20 m (`Resampling.average`, with a 2-pixel source buffer at tile edges) as rice area fractions; pixels with fraction `>= 0.5` are labeled positive. A footprint validity mask (`>= 50%` non-nodata 10 m cells, intersected across all three seasonal rasters) excludes out-of-country pixels (India and Bay of Bengal) from training and evaluation.
4. **Models & Spatial Split ([`ricemap/model.py`](ricemap/model.py), [`ricemap/national.py`](ricemap/national.py)).** Unique tiles (never pixels) are split **80/10/10** (`seed=42`, [`results/split.json`](results/split.json)): 330 train, 41 validation, and 42 test tiles. Channel normalization statistics are accumulated in `float64` via Chan's parallel Welford algorithm to eliminate catastrophic cancellation over >100M values. Models emit 3 independent sigmoid logits (`BCEWithLogitsLoss`):
   - **`TemporalRiceCNN` (production model):** 1D temporal CNN (`Conv1d(2->32, k=3)` + BatchNorm + ReLU + `MaxPool1d(2)` → `Conv1d(32->64, k=3)` + BatchNorm + ReLU + `AdaptiveAvgPool1d(1)` → `Linear(64->32)` + ReLU + Dropout(0.2) → `Linear(32->3)`).
   - **`BaselineLogisticRegression`:** linear baseline on the 60 flattened temporal features (`30 VV + 30 VH`).
   - **`TemporalRiceTransformer`:** optional 2-layer temporal transformer encoder (`d_model=32`, 4 heads) available via CLI.
5. **Validation Threshold Calibration ([`ricemap/national.py`](ricemap/national.py)).** At a naive `0.5` cutoff, the CNN predicted Boro on 10.3% of test pixels against a 20.6% label rate. Per-season probability thresholds are grid-searched over `[0.05, 0.95]` (step `0.05`) to maximize IoU on the 41 validation tiles, stored in the checkpoint, and frozen before scoring the 42 held-out test tiles once.
6. **Inference, Mosaics & Geodesic-Consistent Area Accounting ([`ricemap/infer.py`](ricemap/infer.py), [`ricemap/aggregate.py`](ricemap/aggregate.py), [`scripts/build_mosaics.py`](scripts/build_mosaics.py)).** The 2017-trained CNN runs over 2017, 2022, and 2023 composites to emit DEFLATE-compressed `uint8` bitmask GeoTIFFs. Ground area is computed as `pixel_count × grid_pixel_area_ha / areal_scale`, dividing the projected pixel area (`0.04 ha` at 20 m) by the `EPSG:32646` UTM areal scale factor at each tile center. Across the 413 Bangladesh tiles, `areal_scale` spans **`0.9992` to `1.0053`** (`< 1.0` on 117 eastern tiles near UTM 46N's 93°E central meridian, rising to `1.0053` along the 88°E western border), reconciling projected pixel sums with WGS84 ellipsoid geodesic area to `< 0.01%`.
7. **BBS Crop-Calendar Reconciliation & Econometric Diagnostics ([`ricemap/validate.py`](ricemap/validate.py)).** All 64 geoBoundaries districts reconcile 1-to-1 with BBS district names (51 exact, 13 spelling/script mappings in [`results/district_name_map.csv`](results/district_name_map.csv)). Calendar-year maps join to Bangladesh's July–June BBS fiscal crop year via `calendar_to_bbs_crop_year(year, season)`: Boro (`Jan–May` harvest in calendar year $Y$) → BBS `(Y-1)-Y`; Aus (`Jul–Aug`) and Aman (`Nov–Dec`) → BBS `Y-(Y+1)`. `summarize_validation()` computes national bias, Pearson $r$, Spearman $\rho$, Nash-Sutcliffe $R^2$, Lin's Concordance Correlation Coefficient (CCC), OLS calibration (`Pred = a + b · BBS`), RMSE, MAE, WAPE, and MedAPE.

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

### National Mapped Area & Implied Rice Cropping Intensity (64 Districts, 544 Upazilas)

| Season / Metric | 2017 | 2022 | 2023 |
|---|---:|---:|---:|
| Aus (ha) | 2,269,672 | 1,678,819 | 1,758,175 |
| Aman (ha) | 4,290,560 | 3,881,200 | 4,124,876 |
| Boro (ha) | 4,726,679 | 4,844,697 | 4,515,677 |
| Gross rice area (Aus + Aman + Boro, ha) | 11,286,911 | 10,404,717 | 10,398,727 |
| **Any rice (net physical area, ha)** | **6,474,659** | **6,430,428** | **6,361,969** |
| **Implied rice cropping intensity (gross / net)** | **1.74** | **1.62** | **1.63** |

Mapped polygon area inside the 64 ADM2 boundaries is **13,985,088 ha** (`350,126,489` pixels) versus a geodesic polygon area of **13,985,202 ha** (a 114 ha / 0.0008% net difference from border slivers outside the 413-tile grid and 20 m boundary discretization). ADM2 (64 districts) and ADM3 (544 upazilas) national sums agree within **0.15 ha** across every rice season and within **0.20 ha** on total mapped area across all three years, and every administrative unit satisfies exact physical set bounds (`max(s) <= any_rice <= sum(s)` and `<= total`). Gross totals are rounded from exact unrounded district sums (displayed seasonal integers may differ from their sum by ±1 ha).

### Held-Out 2017 Pixel-Level Test Metrics

Evaluated once on the 42 held-out test tiles (`33,623,081` valid own-cell pixels; [`results/test_metrics.json`](results/test_metrics.json)):

| Model | Season | Calibrated Thr. | Label Rate | Pred Rate | Precision | Recall | F1 | IoU | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TemporalRiceCNN** | Aus | 0.25 | 9.3% | 12.0% | 0.497 | 0.641 | 0.560 | **0.389** | 0.514 |
| **TemporalRiceCNN** | Aman | 0.40 | 26.5% | 28.4% | 0.741 | 0.792 | 0.766 | **0.620** | 0.678 |
| **TemporalRiceCNN** | Boro | 0.30 | 20.6% | 31.6% | 0.474 | 0.726 | 0.574 | **0.402** | 0.450 |
| Logistic Regression | Aus | 0.20 | 9.3% | 13.3% | 0.468 | 0.668 | 0.551 | 0.380 | 0.505 |
| Logistic Regression | Aman | 0.30 | 26.5% | 27.3% | 0.711 | 0.732 | 0.721 | 0.564 | 0.619 |
| Logistic Regression | Boro | 0.20 | 20.6% | 36.1% | 0.374 | 0.656 | 0.476 | 0.312 | 0.312 |

The CNN outperforms the linear baseline on every season across IoU, F1, and Matthews Correlation Coefficient (MCC), with the largest gain on Boro (IoU `0.402` vs `0.312`, MCC `0.450` vs `0.312`). Calibration lifts Boro recall (`0.726`) at the cost of over-predicting 2017 Boro pixel share (`31.6%` vs `20.6%`).

### District-Level Econometric Validation Against BBS Yearbook 2023 (n = 64 Districts)

Computed directly via `ricemap.summarize_validation` from [`results/validation_2022.csv`](results/validation_2022.csv) and [`results/validation_2023.csv`](results/validation_2023.csv) against printed BBS season Total tables ([`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv)):

| Map Year | Season | BBS Year | Mapped (ha) | BBS Sum (ha) | Map / BBS | Pearson r | Spearman ρ | R² | Lin's CCC | OLS Slope (Intercept) | RMSE (ha) | WAPE | MedAPE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | Boro | 2021-22 | 4,844,697 | 4,814,564 | **1.006** | 0.636 | 0.626 | 0.402 | 0.592 | 0.434 (+43.1k) | 45,240 | 44.8% | 40.0% |
| 2023 | Boro | 2022-23 | 4,515,677 | 4,852,290 | **0.931** | 0.778 | 0.733 | 0.577 | 0.701 | 0.496 (+33.0k) | 37,972 | 37.5% | 37.4% |
| 2022 | Aman | 2022-23 | 3,881,200 | 5,724,821 | **0.678** | **0.893** | **0.885** | 0.487 | 0.698 | 0.592 (+7.7k) | 40,677 | 34.6% | 34.0% |
| 2022 | Aus | 2022-23 | 1,678,819 | 1,061,268 | 1.582 | 0.159 | 0.230 | -2.985 | 0.126 | 0.288 (+21.5k) | 35,712 | 134.1% | 88.5% |

**Error Structure Diagnosis:**
- **Boro (slope compression with offsetting regional bias):** National totals land within 7% of BBS in both 2022 (`+0.6%`) and 2023 (`-6.9%`), but OLS calibration (`Pred = a + b · BBS`) shows slope `0.434`–`0.496` and a `+33k–43k ha` intercept: overprediction in low-Boro coastal, hill, and char districts (Patuakhali `+108k` / `+61k ha`, Rangamati `+49k` / `+65k ha`, Faridpur `+79k` / `+64k ha`, Pabna `+81k` / `+70k ha`) offsets underprediction in intensive irrigated Boro hubs (Mymensingh `-164k` / `-138k ha`, Jashore, Bogura, Naogaon, Tangail).
- **Aman (high spatial fidelity, proportional undercount):** Tracks cross-district ordering tightly ($r = 0.893$, $\rho = 0.885$) with a modest intercept (`+7,725 ha`) and consistent proportional under-estimation (`-32.2%`, slope `0.592`), driving the gap between correlation ($r = 0.893$) and agreement (Lin's CCC `0.698`, $R^2 = 0.487$).
- **Aus (Haor wetland confusion — unreliable at district level):** Fails cross-district validation ($R^2 = -2.985$, $r = 0.159$, WAPE `134.1%`). Four northeast Haor depression districts alone — Sunamganj (`+151,306 ha`), Netrokona (`+105,660 ha`), Sylhet (`+98,503 ha`), and Kishoreganj (`+82,415 ha`) — generate **`+437,884 ha` (`70.9%`)** of the entire `+617,551 ha` national overestimate as pre-monsoon flooding mimics Aus paddy backscatter, while coastal/southwestern Aus hubs (Bhola, Cumilla, Barguna, Chuadanga) are underpredicted.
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
| [`ricemap/tiles.py`](ricemap/tiles.py) | 0.2° national tiling, UTM Zone 46N lattice snapping, filename tile parsing, `own_cell_mask` de-duplication |
| [`ricemap/s1.py`](ricemap/s1.py) | Planetary Computer STAC search, linear-power overview read, dB conversion & reprojection |
| [`ricemap/composite.py`](ricemap/composite.py) | 30 × 12-day median compositing, gap metrics, vectorized 1D linear temporal interpolation |
| [`ricemap/labels.py`](ricemap/labels.py) | 10 m → 20 m fractional resampling & cross-season footprint validity masking for Singha et al. (2019) |
| [`ricemap/model.py`](ricemap/model.py) | `TemporalRiceCNN`, `TemporalRiceTransformer`, `BaselineLogisticRegression`, tile split, Chan float64 normalization |
| [`ricemap/infer.py`](ricemap/infer.py) | Batched inference to DEFLATE-compressed `uint8` bitmask GeoTIFFs |
| [`ricemap/aggregate.py`](ricemap/aggregate.py) | geoBoundaries ADM2/ADM3 caching, bitmask unpacking, UTM areal scale-corrected summation |
| [`ricemap/validate.py`](ricemap/validate.py) | 64-district name reconciliation, dynamic BBS crop-calendar join, econometric validation summary |
| [`ricemap/national.py`](ricemap/national.py) | End-to-end resumable national driver (grid → composites → train → calibrate → eval → stream → aggregate) |
| [`ricemap/__main__.py`](ricemap/__main__.py) | Single-stage CLI (`python -m ricemap <stage>`) |
| [`scripts/get_labels.sh`](scripts/get_labels.sh) | SHA-256 verified downloader for Singha et al. (2019) 2017 GeoTIFFs |
| [`scripts/build_mosaics.py`](scripts/build_mosaics.py) | National GeoTIFF mosaic builder with `own_cell_mask` clipping and overviews |
| [`scripts/verify.sh`](scripts/verify.sh) | Local verification gate (ruff lint, shell syntax, notebook JSON, pytest, leak & link checks) |
| [`notebooks/national_run.ipynb`](notebooks/national_run.ipynb) | Reproducible Colab GPU notebook for the full national run |
| [`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv) | Extracted BBS *Yearbook of Agricultural Statistics 2023* district tables |
| [`results/`](results/) | Published ADM2/ADM3 area tables, validation tables, split, test metrics, and gap summary |
| [`tests/`](tests/) | Offline unit, regression, adversarial, invariant, and published-artifact consistency suite (50 tests) |

## Quickstart & CLI Reference

### 1. Environment & Local Verification

```bash
uv sync
bash scripts/verify.sh
```

`scripts/verify.sh` runs Ruff linting, shell syntax validation, notebook JSON validation, the **50-test** offline `pytest` suite (including exact reproduction of `results/split.json` and `results/validation_{2022,2023}.csv`, 4-tile lattice partition checks, Chan float64 stability checks, geodesic area verification, BatchNorm singleton-tail and NaN/Inf/uint8-nodata/CRS/leakage guards, and econometric diagnostic inequalities), a privacy/path/secret scan, and a relative markdown link check.

### 2. Reproduce Econometric Validation Diagnostics Locally

```bash
uv run python -m ricemap validate \
  --pred-csv results/district_area_2022.csv \
  --bbs-csv data/bbs/district_rice_area.csv \
  --year 2022 \
  --out-csv work/validation_2022.csv
```

### 3. Full Resumable National Run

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

### 4. Single-Tile & Stage-Level CLI

```bash
uv run python -m ricemap tiles --labels-path labels_raw/Boro_BGD_2017_V1.tif --out work/tiles.json
uv run python -m ricemap s1-query --tile 89.4_24.2 --year 2017
uv run python -m ricemap composite --tile 89.4_24.2 --year 2017 --out-dir work/composites
uv run python -m ricemap labels --tile 89.4_24.2 --labels-dir labels_raw --out-dir work/labels
uv run python -m ricemap train --train-tiles 89.4_24.2 --model-type cnn --out work/models/cnn.pt
uv run python -m ricemap composite --tile 89.4_24.2 --year 2022 --out-dir work/composites
uv run python -m ricemap infer --model work/models/cnn.pt --comp-npz work/composites/89.4_24.2_2022_timeseries.npz
uv run python -m ricemap aggregate --pred-tifs work/predictions/*_2022_rice_20m.tif --level ADM2 --year 2022 --out-csv work/district_area_2022.csv
```

## Limitations & Caveats

- **Temporal domain shift without new labels:** The classifier is trained exclusively on 2017 labels and applied directly to 2022 and 2023. Neither 2022 nor 2023 has pixel-level ground truth; validation is restricted to district totals against BBS.
- **Reference uncertainty:** BBS district figures are sample-survey estimates rather than error-free ground truth; discrepancies reflect errors in both satellite classification and official reporting.
- **Season-specific reliability:** Aus predictions are unreliable at district level ($R^2 = -2.99$, $r = 0.16$, dominated by Haor wetland false positives), Aman undercounts total area by 32.2% despite high rank-order correlation ($\rho = 0.89$, $r = 0.89$), and Boro exhibits 37–40% median district error with slope compression (`0.43–0.50`) despite close national totals.
- **v0.1.0 national run ingestion notes:** One Sentinel-1 scene-band read failed after three retries during the published run and was omitted from its 12-day composite. Some 2017 composites raised a `rasterio` `NotGeoreferencedWarning` during the run whose source was not traced and which was not independently rebuilt.

## Sources & Licenses

- **Sentinel-1 RTC:** Copernicus Sentinel data (2017, 2022, 2023), processed by ESA; RTC product hosted by the Microsoft Planetary Computer (`sentinel-1-rtc`).
- **2017 Seasonal Rice Labels:** Singha, M., Dong, J., Zhang, G., & Xiao, X. (2019). High resolution paddy rice maps in cloud-prone Bangladesh and Northeast India using Sentinel-1 data. *Scientific Data*, 6, 26. `doi:10.1038/s41597-019-0036-3`. Rasters: `doi:10.6084/m9.figshare.7873157.v1` (CC BY 4.0).
- **Administrative Boundaries:** geoBoundaries `gbOpen` BGD ADM2 and ADM3 (Creative Commons Attribution 3.0 Intergovernmental Organisations, CC BY 3.0 IGO).
- **Official District Statistics:** Bangladesh Bureau of Statistics, *Yearbook of Agricultural Statistics 2023* (`sha256: 5ccf7615ce397b2d1f768146b022795001793e7ec2b3664dad55de9c2ebee1aa`), extracted to [`data/bbs/district_rice_area.csv`](data/bbs/district_rice_area.csv) and audited in [`data/bbs/CHECKS.md`](data/bbs/CHECKS.md).
- **Macro-Agricultural Context (primary sources verified `2026-12-25`):**
  - **BBS Crop & Macro Releases:** [BBS Agriculture Wing](https://bbs.gov.bd/pages/static-pages/6922e0f6933eb65569e29564); FY 2025-26 signed finals — [Aus PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/5/18461625-9a0e-4e8e-99f6-fb875fe21e0d.pdf) (`2026-06-07`), [Aman PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/5/90dbb196-5a89-4a20-828d-8cea5ae03f9b.pdf) (`2026-06-30`), [Boro PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/11/a30d5ec2-282f-4c01-a939-d34976665b16.pdf) (`2026-12-21`), and [Wheat PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/11/b02d9453-709b-43d0-bbe0-e7c34ec8fcb3.pdf) (`2026-12-24`); [*Yearbook of Agricultural Statistics 2025* PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/5/cfb80ec8-1c7f-4632-8a59-7649b6ac7ffe.pdf) (`2026-06-30`); [Nov 2026 CPI/WRI XLSX](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/11/9509f164-ba97-481b-9c7e-1dcaf5d35f3d.xlsx) (`2026-12-07`); [FY 2024-25 Final GDP XLSX](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/1/34098b51-1a7a-4dbc-8824-836997306dc9.xlsx) (`2026-02-26`) & [FY 2025-26 Provisional GDP XLSX](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/5/914037e3-5fbb-4bce-bb4b-72164d2a7610.xlsx) (`2026-06-10`).
  - **Food Balance, Stocks, Prices & Global Benchmarks:** [DAE FY 2026-27 Rabi Targets PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-dae/2026/10/a8619de6-0990-4b16-95fb-605e31cb5f2e.pdf) (`2026-11-09`), [FPMU *Bangladesh Food Situation Report* Vol. 145 PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-fpmu-mofood/2026/7/b8e0c2dc-fa88-484e-bddf-199eb4aed9a6.pdf) (`2026-08-09`), [MoFood Public Foodgrain Stock Portal](https://mofood.gov.bd/pages/static-pages/%E0%A6%AE%E0%A6%9C%E0%A7%81%E0%A6%A6-%E0%A6%AA%E0%A6%B0%E0%A6%BF%E0%A6%B8%E0%A7%8D%E0%A6%A5%E0%A6%BF%E0%A6%A4%E0%A6%BF-6948c608678c4d204257a2fe) (`2026-12-23`), [MoFood/DAM Daily Market Prices](https://mofood.gov.bd/pages/static-pages/%E0%A6%AC%E0%A6%BE%E0%A6%9C%E0%A6%BE%E0%A6%B0%E0%A6%A6%E0%A6%B0-694a53144b6f274a1ca54653) (`2026-12-24`), [USDA FAS PSD Grains & Pulses](https://apps.fas.usda.gov/psdonline/downloads/psd_grains_pulses_csv.zip) (`2026-12-10` WASDE-678), [FAO CSDB Dec 2026 Dataset](https://www.fao.org/media/docs/worldfoodsituationlibraries/wfs-library/csdb-data-2026-12.xlsx) (`2026-12-04`), [GNAFC GRFC 2026 In Brief PDF](https://www.fightfoodcrises.net/sites/default/files/resource/file/2026_GRFC_IN-BRIEF.pdf), [World Bank Pink Sheet Monthly Data](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx) (`2026-12-02`), and [World Bank WDI `NV.AGR.TOTL.ZS`](https://api.worldbank.org/v2/country/BGD;VNM;IND;IDN;KHM;PAK;LKA/indicator/NV.AGR.TOTL.ZS?date=2010:2026&format=json&per_page=1000) (`2026-12-16`).
  - **Irrigation Energy, Maritime & Fertilizer Inputs:** [EIA STEO Dec 2026 Table 2 PDF](https://www.eia.gov/outlooks/steo/tables/pdf/2tab.pdf) (`2026-12-08`) & [EIA Daily Brent PET](https://www.eia.gov/dnav/pet/hist/RBRTED.htm) (`2026-12-23`), [IMF PortWatch Daily Chokepoints AIS API](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0) (`2026-12-20`), [BERC Retail Power Notification (Order 2026/22)](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-berc/2026/9/dc423416-bb3d-4766-b7ed-88af9106ef26.pdf) & [Review Order 2026/01](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-berc/2026/9/160c5d17-c4bb-4e69-b4ec-0a22d201e89d.pdf) (`2026-06-04`), [BERC Fertilizer Gas Tariff (Order 2025/20)](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-berc/2026/9/418e58fc-910e-4efc-ad03-3341ecf16a01.pdf) (`2025-11-23`), and [Petrobangla Daily Gas Supply Report PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-petrobangla/2026/11/3639aaab-c0f3-4ab2-bf3e-898e669dd96e.pdf) (`2026-12-24`).
  - **Demography & Climate Risk (sealed in [`deluair/bd-open-data@115a61c`](https://github.com/deluair/bd-open-data/commit/115a61c)):** [World Bank WDI `SP.POP.TOTL`](https://api.worldbank.org/v2/country/BGD/indicator/SP.POP.TOTL?format=json&mrv=5) & [`SP.URB.TOTL.IN.ZS`](https://api.worldbank.org/v2/country/BGD/indicator/SP.URB.TOTL.IN.ZS?format=json&mrv=5) (`2026-12-16`), [UN WPP 2024 Indicators](https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/WPP2024_Demographic_Indicators_Medium.csv.gz), [ND-GAIN 2026 Country Index ZIP](https://gain.nd.edu/assets/647440/ndgain_countryindex_2026.zip), [WorldRiskIndex 2026 XLSX](https://weltrisikobericht.de/download/5125/), and [Germanwatch CRI 2027 PDF](https://www.germanwatch.org/sites/default/files/2026-11/CRI-2027-Full%20Report-English%20%286MB%29.pdf).
- **Code License:** [MIT](LICENSE) (Copyright © 2026 Md Deluair Hossen).

## Citation

```bibtex
@software{hossen2026bangladesh_rice_seasons,
  author  = {Hossen, Md Deluair},
  title   = {bangladesh-rice-seasons: National 20 m Seasonal Paddy Rice Mapping for Bangladesh from Sentinel-1 SAR Time Series},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/deluair/bangladesh-rice-seasons}
}
```
