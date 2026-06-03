# Pan-India Evapotranspiration Downscaling (500m → 30m)

A complete pipeline for downscaling MODIS ET (500m) to Landsat resolution (30m) across all 19 Agro-Ecological Zones (AEZs) of India using Random Forest regression. The workflow spans Google Earth Engine (GEE) for data preparation and inference, and Google Colab for model training.

---

## Repository Structure

```
pan_india_et_downscaling/
│
├── 1_Pan_India_Tiles_Selection_and_Visualization.js       ← GEE
├── 2_Pan_India_AEZ_Tiles_Boundary_Extraction.js           ← GEE
├── 3_Pan_India_Training_Tiles_Export.js                   ← GEE
├── 4_Data_Preprocessing.ipynb                             ← Colab
├── 5_Model_Training_and_Exporting.ipynb                   ← Colab
├── 6_Detect_Longitude_Latitude_AEZ_for_Inferencing.js     ← GEE
├── 7_Downscaled_ET_Inference_and_Time_Series.js           ← GEE
└── 8_Comparison_of_Mean_Downscaled_ET_for_different_LULC.js ← GEE
```

Scripts 1–5 form the **training pipeline**. Scripts 6–8 form the **inference pipeline**. Scripts labeled `GEE` are pasted into the [Google Earth Engine Code Editor](https://code.earthengine.google.com/). Scripts labeled `Colab` are opened in [Google Colab](https://colab.research.google.com/).

---

## Prerequisites

- A [Google Earth Engine](https://earthengine.google.com/) account with a cloud project created
- A Google Drive account (Colab notebooks read/write all data here)
- The AEZ FeatureCollection asset uploaded to your GEE account (`agro_eco_regions`)
- Python packages for Colab: `earthengine-api`, `geemap`, `scikit-learn`, `joblib`, `pandas`, `numpy`, `matplotlib`

---

## Step-by-Step Workflow

### STEP 1 — Visualize AEZ Tiles `(GEE)`
**Script:** `1_Pan_India_Tiles_Selection_and_Visualization.js`

Open in GEE Code Editor. This is a **visualization-only** script — nothing is exported. It renders all 19 AEZs and their ~80×80 km training tiles on the map so you can verify coverage before proceeding.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `AEZ_ASSET` | Your GEE path to the `agro_eco_regions` FeatureCollection |

**Output:** Nothing saved. Visual inspection only.

---

### STEP 2 — Extract AEZ-Clipped Tile Boundaries `(GEE)`
**Script:** `2_Pan_India_AEZ_Tiles_Boundary_Extraction.js`

Creates a GEE FeatureCollection where each training tile is clipped to its AEZ boundary. After running, go to the **Tasks tab → click RUN** on the `Pan_India_Masked_Training_Tiles` task.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `AEZ_ASSET` | Same as Step 1 |
| `OUTPUT_ASSET` | Your GEE asset path e.g. `projects/your-project/assets/pan_india_aez_training_tiles_masked` |

**Output (GEE Asset):**
```
projects/your-project/assets/pan_india_aez_training_tiles_masked
```
> ⚠️ Wait for this task to complete before running Step 3.

---

### STEP 3 — Export Training Data CSVs to Drive `(GEE)`
**Script:** `3_Pan_India_Training_Tiles_Export.js`

Samples co-located Landsat 8 indices, GLDAS climate variables, and MODIS ET for each training tile and exports them as CSVs to Google Drive. **Run this once per AEZ** by changing `TARGET_AEZ_NUM` (1 through 19) and submitting all export tasks from the Tasks tab each time.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `TARGET_AEZ_NUM` | AEZ number to process (1–19). Change and re-run for each AEZ |
| `TARGET_YEARS` | Training + test years (default: 2016–2022) |
| `MASKED_TILES_ASSET` | Asset path from Step 2 output |
| `DRIVE_FOLDER` | Google Drive folder name for raw CSV output |

**Output (Google Drive):**
```
My Drive/
└── Pan_India_Raw_Downloads/          ← DRIVE_FOLDER
    ├── PanIndia-AEZ1-2016-Tile1-aez1_tile1_2016_season1.csv
    ├── PanIndia-AEZ1-2016-Tile1-aez1_tile1_2016_season2.csv
    ├── PanIndia-AEZ1-2016-Tile1-aez1_tile1_2016_season3.csv
    └── ... (one CSV per tile × year × season)
```
> ⚠️ All 19 AEZs must be exported before running Step 4. Each AEZ produces multiple export tasks — click RUN on all of them from the Tasks tab.

---

### STEP 4 — Data Preprocessing `(Colab)`
**Script:** `4_Data_Preprocessing.ipynb`

Opens the flat `Pan_India_Raw_Downloads` folder from Drive, validates the file count, reorganizes CSVs into a hierarchical folder structure, generates a dataset statistics report, and merges tiles into per-AEZ `train_data.csv` and `val_data.csv` files.

**Update in USER CONFIGURATION (Cell 2):**
| Variable | What to change |
|---|---|
| `DRIVE_ROOT` | Your Google Drive root folder path |
| `raw_folder` | Must match `DRIVE_FOLDER` from Step 3 |
| `train_years` | List of training years |
| `test_year` | Held-out test year |
| `target_file_count` | Expected total CSVs = Tiles × Years × 3 seasons |

**Output (Google Drive):**
```
My Drive/Pan_India_Downscaled_ET/
├── Pan_India_Raw_Downloads/          ← Input (from Step 3, untouched)
├── PanIndia/                         ← Organized hierarchy
│   ├── AEZ1/
│   │   ├── 2016/
│   │   │   └── Tile1/
│   │   │       ├── aez1_tile1_2016_season1.csv
│   │   │       ├── aez1_tile1_2016_season2.csv
│   │   │       └── aez1_tile1_2016_season3.csv
│   │   └── ...
│   └── AEZ2/ ...
├── Pan_India_Model_Data/             ← Merged AEZ datasets (input for Step 5)
│   ├── AEZ1/
│   │   ├── train_data.csv
│   │   └── val_data.csv
│   └── AEZ2/ ...
└── Pan_India_Dataset_Master_Statistics.csv   ← Summary report
```

---

### STEP 5 — Model Training & GEE Export `(Colab)`
**Script:** `5_Model_Training_and_Exporting.ipynb`

Trains one Random Forest model per AEZ using `train_data.csv`, evaluates on `val_data.csv`, saves models locally as `.pkl` files, and exports each model to GEE as a FeatureCollection asset (decision tree strings).

**Update in USER CONFIGURATION (Cell 2):**
| Variable | What to change |
|---|---|
| `BASE_PATH` | Same as `DRIVE_ROOT` from Step 4 |
| `DATA_ROOT` | Path to `Pan_India_Model_Data` folder from Step 4 |
| `LOCAL_MODEL_DIR` | Where `.pkl` model files are saved |
| `GEE_PROJECT` | Your GEE cloud project ID |
| `TARGET_AEZS` | List of AEZ numbers to train (default: all 19) |
| `rf_params` | Random Forest hyperparameters |

**Output (Google Drive):**
```
My Drive/Pan_India_Downscaled_ET/
├── Trained_Models_Local/
│   ├── AEZ1_model.pkl
│   ├── AEZ2_model.pkl
│   └── ... (one .pkl per AEZ)
└── Pan_India_AEZ_Model_Performance.csv   ← R², RMSE, NRMSE per AEZ
```

**Output (GEE Assets):**
```
projects/your-project/assets/
├── rf_aez1_final
├── rf_aez2_final
└── ... (one asset per AEZ)
```
> ⚠️ GEE export runs as background Tasks. Wait for all `rf_aez{N}_final` assets to appear in your GEE Asset Manager before running Steps 7 or 8.

---

### STEP 6 — Find Coordinates & AEZ Label for Inference Sites `(GEE)`
**Script:** `6_Detect_Longitude_Latitude_AEZ_for_Inferencing.js`

A **utility tool** — run this whenever you need to find the longitude, latitude, and AEZ label for any location in India. Click anywhere on the map; the Console prints the coordinates and AEZ info. Copy these values for use in Steps 7 and 8.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `AEZ_ASSET` | Same asset as Steps 1 & 2 |

**Output:** Nothing saved. Console output only.

---

### STEP 7 — Downscaled ET Inference & Annual Time Series `(GEE)`
**Script:** `7_Downscaled_ET_Inference_and_Time_Series.js`

Runs spatial inference for a single Landsat scene (within `dateRange`) and generates an annual month-by-month chart comparing Predicted ET (30m) vs MODIS ET (500m). Use the coordinates from Step 6.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `RF_ASSET` | GEE asset path of the trained model for your target AEZ (from Step 5) |
| `lonLat` | `[longitude, latitude]` of your inference site (from Step 6) |
| `dateRange` | Date window for picking the Landsat scene for spatial map |
| `year` | Target year for the annual time-series chart |
| `LANDSAT_COL` | Landsat collection ID (default: LC08 C2 T1) |
| `MODIS_COL` | MODIS ET collection ID (default: MOD16A2) |
| `GLDAS_COL` | GLDAS climate collection ID |

**Output:** Interactive map layers + chart in GEE Code Editor. Nothing exported to Drive or Assets.

**Gap filling and NoData note:** Monthly ET gap filling uses neighbouring monthly images within a +/-30 day window. If no valid neighbouring value exists, the pixel is assigned -9999 as NoData. Any reducers, charts, summaries, or visualizations should mask -9999 before computing statistics.

---

### STEP 8 — LULC Comparison of Mean Downscaled ET `(GEE)`
**Script:** `8_Comparison_of_Mean_Downscaled_ET_for_different_LULC.js`

Compares monthly mean downscaled ET across different land-use/land-cover (LULC) classes (e.g., Forest, Crop, Built-up, Shrub) for a full year. Produces a multi-line time-series chart and a spatial October ET map. Use coordinates from Step 6 to define your LULC study sites.

**Update in USER CONFIGURATION:**
| Variable | What to change |
|---|---|
| `RF_ASSET` | Same AEZ model asset as Step 7 |
| `YEAR` | Target year for LULC analysis |
| `lulcPoints` | List of `{name, point}` objects for each LULC class site (from Step 6) |
| `LANDSAT_COL` | Landsat collection ID |
| `GLDAS_COL` | GLDAS collection ID |

**Output:** Interactive chart + map layers in GEE Code Editor. Nothing exported.

---

## Data Flow Summary

```
[GEE]  Script 1 → Visual check of AEZ tile layout
         ↓
[GEE]  Script 2 → GEE Asset: pan_india_aez_training_tiles_masked
         ↓
[GEE]  Script 3 → Google Drive: Pan_India_Raw_Downloads/*.csv
         ↓
[Colab] Script 4 → Google Drive: Pan_India_Model_Data/AEZ{N}/train_data.csv
                                                              val_data.csv
         ↓
[Colab] Script 5 → Google Drive: Trained_Models_Local/AEZ{N}_model.pkl
                   GEE Asset:    projects/.../assets/rf_aez{N}_final
         ↓
[GEE]  Script 6 → (Utility) Find lon/lat/AEZ for inference sites
         ↓
[GEE]  Script 7 → Spatial 30m ET map + annual time-series chart
[GEE]  Script 8 → LULC-wise ET comparison chart + October ET map
```

---

## Input Datasets Used

| Dataset | GEE Collection ID | Resolution | Role |
|---|---|---|---|
| Landsat 8 L2 | `LANDSAT/LC08/C02/T1_L2` | 30m | Feature source (indices + LST) |
| MODIS MOD16A2 | `MODIS/006/MOD16A2` | 500m | Training target (ET) |
| GLDAS NOAH | `NASA/GLDAS/V021/NOAH/G025/T3H` | ~25km | Climate drivers |
| AEZ Boundaries | User asset (`agro_eco_regions`) | Vector | Spatial stratification |

---

## Feature Bands

The model uses 26 input features: NDVI, SAVI, MSAVI, NDBI, NDWI, NDMI, NDIIB7, Albedo, LST (from Landsat) and Rainf_tavg, RootMoist_inst, SoilMoi0_10cm_inst, CanopInt_inst, AvgSurfT_inst, Qair_f_inst, Wind_f_inst, Psurf_f_inst, SoilTMP0_10cm_inst, Qsb_acc, Swnet_tavg, Lwnet_tavg, Qg_tavg, Qh_tavg, Qle_tavg, SWdown_f_tavg, Tair_f_inst (from GLDAS).

---

## Notes

- Script 3 must be run **once per AEZ** (19 times total) by changing `TARGET_AEZ_NUM`. Each run submits multiple Tasks in GEE — ensure all complete before moving to Colab.
- GEE free-tier users may hit compute limits. Use the Tasks tab to monitor and space out submissions.
- All season definitions: Season 1 = Mar–Jun, Season 2 = Jul–Oct, Season 3 = Nov–Feb.
- ET values are in units of **0.1 mm/day** (consistent with MOD16A2 scaling).