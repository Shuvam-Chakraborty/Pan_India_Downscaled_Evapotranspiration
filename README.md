# Pan_India_Downscaled_Evapotranspiration

A reproducible, AEZ-stratified machine learning pipeline for downscaling MODIS evapotranspiration (ET) from 500 m to 30 m spatial resolution across 19 Agro-Ecological Zones (AEZs) of India(except Andaman and Nicobar Islands), using Landsat 8, GLDAS climate reanalysis, and Random Forest regression implemented in Google Earth Engine and Python(Google Colab).

---

## Table of Contents

1. [Overview](#1-overview)
2. [Pipeline Architecture](#2-pipeline-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Data Sources](#4-data-sources)
5. [Prerequisites and Dependencies](#5-prerequisites-and-dependencies)
6. [Step-by-Step Usage Guide](#6-step-by-step-usage-guide)
   - [Script 1 — AEZ Tile Visualization](#script-1--aez-tile-visualization)
   - [Script 2 — AEZ-Masked Training Tile Extraction](#script-2--aez-masked-training-tile-extraction)
   - [Script 3 — Training Data Export](#script-3--training-data-export)
   - [Script 4 — Data Preprocessing](#script-4--data-preprocessing)
   - [Script 5 — Model Training and GEE Export](#script-5--model-training-and-gee-export)
   - [Script 6 — Coordinate and AEZ Detection](#script-6--coordinate-and-aez-detection)
   - [Script 7 — Downscaled ET Inference and Time Series](#script-7--downscaled-et-inference-and-time-series)
   - [Script 8 — LULC-Stratified ET Comparison](#script-8--lulc-stratified-et-comparison)
7. [Configuration Reference](#7-configuration-reference)
8. [Pre-trained Assets and Public Data](#8-pre-trained-assets-and-public-data)
9. [Output Files](#9-output-files)
10. [Naming Conventions](#10-naming-conventions)

---

## 1. Overview

This pipeline addresses the spatial resolution mismatch between MODIS ET (500 m, 8-day composite) and Landsat 8 imagery (30 m) by training AEZ-specific Random Forest regressors. Each model learns the statistical relationship between high-resolution Landsat spectral indices, GLDAS climate variables, and coarsened MODIS ET observations within geographically stratified training tiles. The trained models are then serialized to Google Earth Engine assets, enabling cloud-based inference at 30 m resolution across any date range.

**Study Period:** 2016–2022 (training: 2016–2021, validation: 2022)  
**Spatial Coverage:** Pan-India, 19 Agro-Ecological Zones  
**Output Resolution:** 30 m daily ET (units: 0.1 mm/day)  
**Primary Platform:** Google Earth Engine (JavaScript API) + Google Colab (Python)

---

## 2. Pipeline Architecture

The full workflow proceeds in eight sequential stages. Scripts 1–3 and 6–8 run in the **GEE Code Editor** (JavaScript). Scripts 4–5 run in **Google Colab** (Python).

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                          PAN-INDIA DOWNSCALED EVAPOTRANSPIRATION PIPELINE                           │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                STAGE 1: TILE DESIGN
                      ┌──────────────────────────────────────┐
                      │           Script 1 (GEE)             │
                      │--------------------------------------│
                      │  Load AEZ asset(agro-eco-regions).   │
                      │  Define training point(buffer points)│
                      │  coordinates and visualize tile      │
                      └─────────────────┬────────────────────┘
                                        │
                                        │
                                        ▼
                              STAGE 2: TILE MASKING
                  ┌─────────────────────────────────────────────┐
                  │                Script 2 (GEE)               │
                  │---------------------------------------------│
                  │  Generate tiles based on the buffer         │
                  │  points clipped with with AEZ boundaries.   │
                  │  Generate the tiles boundary asset.         │
                  │  Export to GEE Asset.                       │
                  └────────────────────┬────────────────────────┘
                                       │
                                       │ GEE Asset: pan_india_aez_training_tiles_masked
                                       │
                                       ▼
                          STAGE 3: FEATURE EXTRACTION
                             ┌────────────────────┐
                             │   Script 3 (GEE)   │
                             │--------------------│
                             │  Per-AEZ batch     │   For each tile × year × season:
                             │  Landsat 8 L2,     │   ├── Compute spectral indices (NDVI, SAVI, etc)
                             │  MODIS MOD16A2,    │   ├── Pair with nearest MODIS ET composite
                             │  GLDAS V2.1        │   └── Sample 200 points per tile → CSV
                             │  → CSV to Drive    │   
                             └────────┬───────────┘
                                      │
                                      │  Google Drive (CSVs)
                                      │
                                      ▼
                             STAGE 4: PREPROCESSING
                            ┌─────────────────────┐
                            │   Script 4 (Colab)  │
                            │---------------------│
                            │  Sanity check.      │
                            │  Build hierarchy.   │
                            │  Compute stats.     │
                            │  Merge to AEZ CSVs. │
                            └─────────┬───────────┘ 
                                      │
                                      │
                                      ▼
                            STAGE 5: MODEL TRAINING
                         ┌───────────────────────────┐
                         │      Script 5 (Colab)     │
                         │---------------------------│
                         │   Per-AEZ Random Forest.  │
                         │   26-feature regression.  │
                         │   Evaluate(R², RMSE,etc). │
                         │   Save .pkl + GEE asset.  │
                         └─────────────┬─────────────┘
                                       │
              19 GEE FeatureCollection │
              assets (rf_aez{n}_final) │
                                       │
                                       ▼
                            STAGE 6: SITE DETECTION
                           ┌──────────────────────┐
                           │   Script 6 (GEE)     │
                           │----------------------│
                           │   Click map →        │
                           │  Print lon/lat/AEZ   │
                           │  (input for 7 & 8)   │
                           └──────────┬───────────┘
                                      │
                                      │
                                      ▼
                              STAGE 7: INFERENCE
                         ┌──────────────────────────┐
                         │      Script 7 (GEE)      │
                         │--------------------------│
                         │  Load RF asset.          │
                         │  Predict 30m ET.         │
                         │  Monthly time series.    │
                         │  Compare with MODIS ET.  │
                         └────────────┬─────────────┘
                                      │
                                      │
                                      ▼
                            STAGE 8: LULC COMPARISON
                         ┌──────────────────────────┐
                         │    Script 8 (GEE)        │
                         │--------------------------│
                         │   Multi-LULC site ET.    │
                         │   Monthly line chart.    │
                         │   Dynamic map overlay.   │
                         └──────────────────────────┘
```

---

## 3. Repository Structure

```
Pan_India_Downscaled_Evapotranspiration/
│
├── 1_Pan_India_Tiles_Selection_and_Visualization.js
├── 2_Pan_India_AEZ_Tiles_Boundary_Extraction.js
├── 3_Pan_India_Training_Tiles_Export.js
├── 4_Data_Preprocessing.ipynb
├── 5_Model_Training_and_Exporting.ipynb
├── 6_Detect_Longitude_&_Latitude_&_AEZ_for_Inferencing.js
├── 7_Downscaled_ET_Inference_&_Time_Series.js
├── 8_Comparison_of_Mean_Downscaled_ET_for_different_LULC.js
└── README.md
```

### Processed Data Directory (Google Drive)

```
Pan_India_Processed/
│
├── PanIndia/                            # Intermediate hierarchical tile data
│   ├── AEZ1/
│   │   ├── 2016/
│   │   │   ├── Tile1/
│   │   │   │   ├── aez1_tile1_2016_season1.csv
│   │   │   │   ├── aez1_tile1_2016_season2.csv
│   │   │   │   └── aez1_tile1_2016_season3.csv
│   │   │   └── ...
│   │   └── ...
│   └── AEZ2/ ... AEZ19/
│
├── Pan_India_Model_Data/                # Final merged inputs for Script 5
│   ├── AEZ1/
│   │   ├── train_data.csv              # Years 2016–2021, all tiles merged
│   │   └── val_data.csv               # Year 2022, all tiles merged
│   └── AEZ2/ ... AEZ19/
│
├── Trained_Model/                       # Serialized .pkl files
│   ├── AEZ1_model.pkl
│   └── ... AEZ19_model.pkl
│
├── Pan_India_Dataset_Master_Statistics.csv
└── Pan_India_AEZ_Model_Performance.csv
```

---

## 4. Data Sources

| Dataset | Product | Resolution | Role in Pipeline |
|---|---|---|---|
| Landsat 8 Collection 2 Tier 1 L2 | `LANDSAT/LC08/C02/T1_L2` | 30 m, ~16-day | Spectral indices and thermal features |
| MODIS ET | `MODIS/006/MOD16A2` | 500 m, 8-day | Training target (ET, 0.1 mm per 8 days) |
| GLDAS V2.1 NOAH | `NASA/GLDAS/V021/NOAH/G025/T3H` | ~28 km, 3-hourly | Climate covariates (humidity, temperature, radiation, soil moisture) |
| Agro-Ecological Zones | User-supplied GEE FeatureCollection | Vector | Spatial stratification |

---

## 5. Prerequisites and Dependencies

### Google Earth Engine

- A registered GEE account with a project (e.g., `your-gee-project-id`)
- The AEZ FeatureCollection uploaded as a GEE asset
- Sufficient GEE asset storage for 19 RF model assets

### Google Colab (Python)

| Package | Version | Purpose |
|---|---|---|
| `earthengine-api` | >= 0.1.370 | GEE Python client |
| `geemap` | >= 0.28.0 | RF serialization (`geemap.ml`) |
| `scikit-learn` | >= 1.3.0 | Random Forest regression |
| `pandas` | >= 2.0.0 | Data manipulation |
| `numpy` | >= 1.24.0 | Numerical operations |
| `joblib` | >= 1.3.0 | Model serialization |
| `matplotlib` | >= 3.7.0 | Performance plots |

### Google Drive

Raw CSV exports and processed datasets are stored on Google Drive. The account used for Colab must have access to the Drive folder specified in configuration.

---

## 6. Step-by-Step Usage Guide

### Script 1 — AEZ Tile Visualization

**File:** `1_Pan_India_Tiles_Selection_and_Visualization.js`  
**Platform:** GEE Code Editor  
**Purpose:** Inspect and verify training tile placement across all 19 AEZs before running any exports.

**Configuration:**

```javascript
var AEZ_ASSET = "users/mtpictd/agro_eco_regions";
```

**What to change:**

| Variable | Description | Example |
|---|---|---|
| `AEZ_ASSET` | Full GEE asset path to your AEZ FeatureCollection | `"users/mtpictd/agro_eco_regions"` |

**How to run:** Paste the script into the GEE Code Editor and click **Run**. Colored tile overlays will appear on the map. No export is triggered.

---

### Script 2 — AEZ-Masked Training Tile Extraction

**File:** `2_Pan_India_AEZ_Tiles_Boundary_Extraction.js`  
**Platform:** GEE Code Editor  
**Purpose:** Clips the 80 km raw tiles to their respective AEZ boundaries and exports the result as a GEE FeatureCollection asset. This asset is the input for Script 3.

**Configuration:**

```javascript
var AEZ_ASSET    = "users/mtpictd/agro_eco_regions";
var OUTPUT_ASSET = "projects/<your-gee-project>/assets/pan_india_aez_training_tiles_masked";
```

**What to change:**

| Variable | Description |
|---|---|
| `AEZ_ASSET` | Full GEE asset path to your AEZ FeatureCollection |
| `OUTPUT_ASSET` | Destination GEE asset path for the masked tiles |

**How to run:**
1. Paste the script and click **Run**.
2. Navigate to the **Tasks** tab on the right panel.
3. Locate the task named `Pan_India_Masked_Training_Tiles` and click **RUN**.
4. Wait for the task to complete before proceeding to Script 3.

**Output:** GEE FeatureCollection at `OUTPUT_ASSET` with one feature per training tile, each clipped to its parent AEZ boundary and annotated with `aez_group`, `tile_num`, `ae_regcode`, and `region` attributes.

---

### Script 3 — Training Data Export

**File:** `3_Pan_India_Training_Tiles_Export.js`  
**Platform:** GEE Code Editor  
**Purpose:** For each tile in a given AEZ, extracts Landsat spectral indices, GLDAS climate variables, and matched MODIS ET values across all years and seasons, exporting one CSV per tile-year-season combination to Google Drive.

**This script must be run 19 times — once per AEZ.**

**Configuration:**

```javascript
var TARGET_AEZ_NUM     = 1;   // Change this to 1, 2, 3, ... 19 for each run
var TARGET_YEARS       = [2016, 2017, 2018, 2019, 2020, 2021, 2022];
var MASKED_TILES_ASSET = "projects/<your-gee-project>/assets/pan_india_aez_training_tiles_masked";
var DRIVE_FOLDER       = 'Pan_India_Raw_Downloads';
```

**What to change:**

| Variable | Description |
|---|---|
| `TARGET_AEZ_NUM` | Integer from 1 to 19. Change and re-run for each AEZ. |
| `TARGET_YEARS` | List of years to process. Default covers 2016–2022. |
| `MASKED_TILES_ASSET` | Must match `OUTPUT_ASSET` from Script 2. |
| `DRIVE_FOLDER` | Google Drive folder name for CSV output. |

**How to run:**
1. Set `TARGET_AEZ_NUM = 1`.
2. Click **Run**. GEE will queue one export task per tile × year × season combination.
3. In the **Tasks** tab, click **RUN** each task individually.
4. After all tasks complete, increment `TARGET_AEZ_NUM` to 2 and repeat.
5. Continue through AEZ 19.

**Seasons:**

| Season | Months |
|---|---|
| Season 1 | March – June |
| Season 2 | July – October |
| Season 3 | November – February |

**Expected output:** Approximately 2,709 CSV files (129 tiles × 7 years × 3 seasons) in the specified Google Drive folder, each named following the pattern `PanIndia-AEZ{n}-{Year}-Tile{id}-aez{n}_tile{id}_{year}_{season}.csv`.

---

### Script 4 — Data Preprocessing

**File:** `4_Data_Preprocessing.ipynb`  
**Platform:** Google Colab  
**Purpose:** Validates file counts, reorganizes flat CSV exports into a hierarchical directory tree, computes per-AEZ sample statistics, and merges all tile-level CSVs into per-AEZ training and validation datasets.

**Configuration (Cell 2):**

```python
RAW_DATA_FOLDER        = '/content/drive/My Drive/Pan_India_Raw_Downloads'
PROCESSED_OUTPUT_FOLDER = '/content/drive/My Drive/Pan_India_Processed'
train_years            = ['2016', '2017', '2018', '2019', '2020', '2021']
test_year              = '2022'
target_file_count      = 2709  # Update if tile/year count differs
```

**What to change:**

| Variable | Description |
|---|---|
| `RAW_DATA_FOLDER` | Full path to the Google Drive folder containing the flat CSVs exported by Script 3. |
| `PROCESSED_OUTPUT_FOLDER` | Path where processed outputs will be written. Will be created if absent. |
| `train_years` | List of years (as strings) used for training. |
| `test_year` | Single year (as string) held out for validation. |
| `target_file_count` | Expected number of CSV files. Recompute as `tiles × years × 3` if your setup differs. |

**How to run:**
1. Open in Google Colab.
2. Mount Drive when prompted.
3. Update the four path/year variables in Cell 2.
4. Run all cells sequentially (**Runtime > Run all**).

**Outputs:**

| File / Folder | Description |
|---|---|
| `PanIndia/` | Hierarchical tile data (intermediate) |
| `Pan_India_Model_Data/AEZ{n}/train_data.csv` | Merged training samples for each AEZ |
| `Pan_India_Model_Data/AEZ{n}/val_data.csv` | Merged validation samples for each AEZ |
| `Pan_India_Dataset_Master_Statistics.csv` | Per-AEZ sample counts and file tallies |

---

### Script 5 — Model Training and GEE Export

**File:** `5_Model_Training_and_Exporting.ipynb`  
**Platform:** Google Colab  
**Purpose:** Trains one Random Forest regressor per AEZ using 26 input features, evaluates each model on the 2022 validation set, saves `.pkl` files to Drive, and serializes the decision tree strings as GEE FeatureCollection assets for cloud-based inference.

**Configuration (Cell 2):**

```python
PROCESSED_OUTPUT_FOLDER = '/content/drive/My Drive/Pan_India_Processed'
MODEL_SAVE_FOLDER       = '/content/drive/My Drive/Pan_India_Processed/Trained_Models'
GEE_PROJECT             = 'your-gee-project-id'   # Without 'projects/' prefix, eg:- shuvamdownscalinget
TARGET_AEZS             = [1, 2, 3, ..., 19]      # Subset if needed
rf_params               = {
    'n_estimators': 10,
    'max_depth': 10,
    'random_state': 42,
    'n_jobs': -1
}
```

**What to change:**

| Variable | Description |
|---|---|
| `PROCESSED_OUTPUT_FOLDER` | Same path used in Script 4. |
| `MODEL_SAVE_FOLDER` | Destination for `.pkl` model files. |
| `GEE_PROJECT` | Your GEE project ID (e.g., `my-project-name`). |
| `TARGET_AEZS` | List of AEZ numbers to train. Remove entries to skip specific zones. |
| `rf_params` | Random Forest hyperparameters. Adjust `n_estimators` and `max_depth` as appropriate for your computational budget. |

**How to run:**
1. Ensure Script 4 has completed and `Pan_India_Model_Data/` is populated.
2. Open in Colab and update all configuration variables.
3. Mount Drive and authenticate GEE when prompted.
4. Run all cells. Training will proceed sequentially across all AEZs.
5. After training, run the GEE export cell. Monitor export progress in the GEE Tasks tab.

**Input features (26 bands):**

| Category | Features |
|---|---|
| Landsat spectral indices | MSAVI, NDMI, NDVI, NDWI, SAVI, NDBI, NDIIB7, Albedo, LST |
| GLDAS climate | Rainf\_tavg, RootMoist\_inst, SoilMoi0\_10cm\_inst, CanopInt\_inst, AvgSurfT\_inst, Qair\_f\_inst, Wind\_f\_inst, Psurf\_f\_inst, SoilTMP0\_10cm\_inst, Qsb\_acc, Swnet\_tavg, Lwnet\_tavg, Qg\_tavg, Qh\_tavg, Qle\_tavg, SWdown\_f\_tavg, Tair\_f\_inst |

**Outputs:**

| Output | Description |
|---|---|
| `Trained_Models/AEZ{n}_model.pkl` | Serialized scikit-learn RandomForestRegressor |
| `Pan_India_AEZ_Model_Performance.csv` | R², RMSE, and NRMSE per AEZ |
| `projects/{GEE_PROJECT}/assets/rf_aez{n}_final` | GEE FeatureCollection containing tree strings for inference |

**To visualize model performance for a specific AEZ after training:**

```python
plot_saved_aez_model(aez_num=4)   # Replace 4 with any AEZ number 1–19
```

---

### Script 6 — Coordinate and AEZ Detection

**File:** `6_Detect_Longitude_&_Latitude_&_AEZ_for_Inferencing.js`  
**Platform:** GEE Code Editor  
**Purpose:** Interactive click-based inspector. Click any location on the map to retrieve its longitude, latitude, and corresponding AEZ label. The output values are used as input in Scripts 7 and 8.

**Configuration:**

```javascript
var AEZ_ASSET = "users/mtpictd/agro_eco_regions";
```

**How to use:**
1. Run the script in GEE.
2. Click any point within India on the map.
3. Read the printed `Longitude`, `Latitude`, and `Detected Label: AEZ_{n}` from the Console panel.
4. Copy these values into Script 7 (`lonLat`) or Script 8 (`lulcPoints`).

---

### Script 7 — Downscaled ET Inference and Time Series

**File:** `7_Downscaled_ET_Inference_&_Time_Series.js`  
**Platform:** GEE Code Editor  
**Purpose:** Performs spatial ET inference at 30 m for a user-defined location and date range, and generates a monthly time series chart comparing predicted ET against MODIS ET for a full year.

**Configuration:**

```javascript
var RF_ASSET   = "projects/<your-gee-project>/assets/rf_aez{n}_final"; // AEZ-specific model asset
var lonLat     = [77.94713, 27.24311];                             // [longitude, latitude]
var dateRange  = ['2022-03-01', '2022-03-31'];                     // Inference window
var year       = 2022;                                             // Time-series year
```

**What to change:**

| Variable | Description |
|---|---|
| `RF_ASSET` | GEE asset path for the RF model corresponding to the AEZ containing your point. Refer to [Section 8](#8-pre-trained-assets-and-public-data) for the asset path table. |
| `lonLat` | `[longitude, latitude]` of the inference site. Use Script 6 to obtain this. |
| `dateRange` | Start and end date for selecting the Landsat scene used in spatial inference. A one-month window is recommended. |
| `year` | Year for which the monthly ET time series is generated. |

**Important:** Ensure `RF_ASSET` corresponds to the correct AEZ for the chosen `lonLat`. Mixing AEZ zones will produce unreliable predictions. Use Script 6 to verify the AEZ label for your coordinate.

**Outputs:**
- GEE Map layers: Landsat RGB, MODIS ET (500 m), Downscaled ET (30 m)
- Console chart: Monthly predicted ET vs. MODIS ET for the specified year

---

### Script 8 — LULC-Stratified ET Comparison

**File:** `8_Comparison_of_Mean_Downscaled_ET_for_different_LULC.js`  
**Platform:** GEE Code Editor  
**Purpose:** Compares monthly mean downscaled ET across multiple land-use / land-cover (LULC) site types within a single AEZ, producing a multi-line time series chart and a dynamic October ET map.

**Configuration:**

```javascript
var RF_ASSET   = "projects/<your-gee-project>/assets/rf_aez{n}_final";
var YEAR       = 2022;
var lulcPoints = [
  {name: 'Forest',   point: ee.Geometry.Point([longitude, latitude])},
  {name: 'Crop',     point: ee.Geometry.Point([longitude, latitude])},
  {name: 'Built-up', point: ee.Geometry.Point([longitude, latitude])},
  {name: 'Shrub',    point: ee.Geometry.Point([longitude, latitude])}
];
```

**What to change:**

| Variable | Description |
|---|---|
| `RF_ASSET` | AEZ-specific model asset. All `lulcPoints` must fall within this AEZ. |
| `YEAR` | Year for the monthly analysis. |
| `lulcPoints` | Array of named site objects. Replace coordinates using Script 6. Add or remove entries as needed. Each name appears as a series label in the output chart. |

---

## 7. Configuration Reference

The following table consolidates all user-configurable variables across all scripts. Items marked **Required** must be updated; items marked **Optional** may be left at their defaults.

| Script | Variable | Type | Required / Optional | Description |
|---|---|---|---|---|
| 1 | `AEZ_ASSET` | String | Required | GEE path to AEZ FeatureCollection |
| 2 | `AEZ_ASSET` | String | Required | GEE path to AEZ FeatureCollection |
| 2 | `OUTPUT_ASSET` | String | Required | GEE asset path for masked tile output |
| 3 | `TARGET_AEZ_NUM` | Integer | Required | AEZ number for current batch (1–19) |
| 3 | `TARGET_YEARS` | Array | Optional | Years to process (default: 2016–2022) |
| 3 | `MASKED_TILES_ASSET` | String | Required | Must match Script 2 `OUTPUT_ASSET` |
| 3 | `DRIVE_FOLDER` | String | Optional | Drive folder name for CSV output |
| 4 | `RAW_DATA_FOLDER` | String | Required | Drive path to flat CSV folder |
| 4 | `PROCESSED_OUTPUT_FOLDER` | String | Required | Drive path for processed output |
| 4 | `train_years` | List | Optional | Training year strings |
| 4 | `test_year` | String | Optional | Validation year string |
| 4 | `target_file_count` | Integer | Optional | Expected file count for sanity check |
| 5 | `PROCESSED_OUTPUT_FOLDER` | String | Required | Same path as Script 4 |
| 5 | `MODEL_SAVE_FOLDER` | String | Required | Drive path for `.pkl` files |
| 5 | `GEE_PROJECT` | String | Required | GEE project ID |
| 5 | `TARGET_AEZS` | List | Optional | AEZ numbers to train |
| 5 | `rf_params` | Dict | Optional | RF hyperparameters |
| 6 | `AEZ_ASSET` | String | Required | GEE path to AEZ FeatureCollection |
| 7 | `RF_ASSET` | String | Required | GEE path to trained AEZ-specific RF model |
| 7 | `lonLat` | Array | Required | `[longitude, latitude]` of inference site |
| 7 | `dateRange` | Array | Required | `[start_date, end_date]` for scene selection |
| 7 | `year` | Integer | Required | Year for monthly time series |
| 8 | `RF_ASSET` | String | Required | GEE path to trained AEZ-specific RF model |
| 8 | `YEAR` | Integer | Required | Year for monthly analysis |
| 8 | `lulcPoints` | Array | Required | Named site coordinates |

---

## 8. Pre-trained Assets and Public Data

The following GEE assets from this study are publicly accessible and can be used directly in Scripts 7 and 8 without retraining.

### Trained Random Forest Model Assets

| AEZ | GEE Asset Path |
|---|---|
| AEZ 1 | `projects/shuvamdownscalinget/assets/rf_aez1_final` |
| AEZ 2 | `projects/shuvamdownscalinget/assets/rf_aez2_final` |
| AEZ 3 | `projects/shuvamdownscalinget/assets/rf_aez3_final` |
| AEZ 4 | `projects/shuvamdownscalinget/assets/rf_aez4_final` |
| AEZ 5 | `projects/shuvamdownscalinget/assets/rf_aez5_final` |
| AEZ 6 | `projects/shuvamdownscalinget/assets/rf_aez6_final` |
| AEZ 7 | `projects/shuvamdownscalinget/assets/rf_aez7_final` |
| AEZ 8 | `projects/shuvamdownscalinget/assets/rf_aez8_final` |
| AEZ 9 | `projects/shuvamdownscalinget/assets/rf_aez9_final` |
| AEZ 10 | `projects/shuvamdownscalinget/assets/rf_aez10_final` |
| AEZ 11 | `projects/shuvamdownscalinget/assets/rf_aez11_final` |
| AEZ 12 | `projects/shuvamdownscalinget/assets/rf_aez12_final` |
| AEZ 13 | `projects/shuvamdownscalinget/assets/rf_aez13_final` |
| AEZ 14 | `projects/shuvamdownscalinget/assets/rf_aez14_final` |
| AEZ 15 | `projects/shuvamdownscalinget/assets/rf_aez15_final` |
| AEZ 16 | `projects/shuvamdownscalinget/assets/rf_aez16_final` |
| AEZ 17 | `projects/shuvamdownscalinget/assets/rf_aez17_final` |
| AEZ 18 | `projects/shuvamdownscalinget/assets/rf_aez18_final` |
| AEZ 19 | `projects/shuvamdownscalinget/assets/rf_aez19_final` |

### Training Tile Asset

| Asset | GEE Path |
|---|---|
| Pan-India AEZ Training Tiles (Masked) | `projects/shuvamdownscalinget/assets/pan_india_aez_training_tiles_masked` |


### Agro Eco Region Asset

| Asset | GEE Path |
|---|---|
| Agro Ecological Regions | `users/mtpictd/agro_eco_regions` |

### Google Drive Archives (Public)

| Dataset | Link |
|---|---|
| Pan\_India\_Raw\_Downloads (flat CSVs) | https://drive.google.com/drive/folders/10iAdD7p1TlLP1SOqqRizewTmiuI9fmCU |
| Pan\_India\_Processed (models, merged CSVs, statistics) | https://drive.google.com/drive/folders/1_R0wlaWnyXj5-znJ197z2kIczDsk4sDn |

---

## 9. Output Files

| File | Location | Description |
|---|---|---|
| `PanIndia-AEZ{n}-{Year}-Tile{id}-*.csv` | Drive: Raw Downloads | Raw sampled feature points per tile-year-season |
| `train_data.csv` | Drive: `Pan_India_Model_Data/AEZ{n}/` | Merged training samples (2016–2021) |
| `val_data.csv` | Drive: `Pan_India_Model_Data/AEZ{n}/` | Merged validation samples (2022) |
| `AEZ{n}_model.pkl` | Drive: `Trained_Models/` | Serialized scikit-learn model |
| `Pan_India_Dataset_Master_Statistics.csv` | Drive: Processed root | Per-AEZ file and sample counts |
| `Pan_India_AEZ_Model_Performance.csv` | Drive: Processed root | R², RMSE, NRMSE per AEZ |
| `rf_aez{n}_final` | GEE Asset | Decision tree strings for cloud inference |
| `pan_india_aez_training_tiles_masked` | GEE Asset | Masked tile geometries with AEZ metadata |

---

## 10. Naming Conventions

### CSV Export Files (Script 3)

```
PanIndia-AEZ{n}-{Year}-Tile{id}-aez{n}_tile{id}_{year}_{season}.csv

Example:
PanIndia-AEZ4-2019-Tile7-aez4_tile7_2019_season2.csv
```

Components:
- `AEZ{n}` — Agro-Ecological Zone number (1–19)
- `{Year}` — Four-digit calendar year
- `Tile{id}` — Tile index within the AEZ
- `{season}` — `season1` (Mar–Jun), `season2` (Jul–Oct), `season3` (Nov–Feb)

### GEE Model Assets (Script 5)

```
projects/{GEE_PROJECT}/assets/rf_aez{n}_final

Example:
projects/shuvamdownscalinget/assets/rf_aez4_final
```
---

*Pipeline developed for research use. All GEE assets and Drive archives are shared under public access for reproducibility purposes.*
