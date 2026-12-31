# Prioritization of Fire Hotspot Clusters in Riau, Indonesia

Code and derived results for the article **"Multi-Objective Prioritization of Spatiotemporal Fire Hotspot Clusters in Riau Province Using ST-DBSCAN and NSGA-II"**.

**Authors:** Shellomitha Sulvana Dewi, Aghasi Yanda Wafa Azizah, Ryan Londhut Nathaniel, Yuliani Puji Astuti

## Overview

VIIRS active-fire detections in Riau (January 2021 to October 2026) are grouped into spatiotemporal clusters. A fixed number of clusters is then selected to maximize hotspot, Fire Radiative Power (FRP), and spatiotemporal coverage.

1. Preprocessing: Riau boundary filter and removal of static heat sources
2. Clustering: ST-DBSCAN (1.0 km, 36 h, MinPts = 5)
3. Selection: standard and adaptive NSGA-II, 30 paired seeds, followed by TOPSIS
4. Baselines: top-K, greedy, and integer linear programming
5. External comparison: burned area and peat maps

## Main results

| Item | Value |
|---|---|
| Detections analyzed | 19,386 |
| Clusters | 597 |
| Noise detections | 7,951 (41.0%) |
| Priority clusters | 60 |
| Coverage of clustered hotspots | 46.8% |
| Coverage of FRP | 56.0% |
| Coverage of grid-month units | 33.5% |
| Priority clusters matched with burned area | 54 of 60 |
| Priority clusters mainly on peat-dominated land | 56 of 60 |

## Files

| File | Purpose |
|---|---|
| `ST_DBSCAN_RIAU_ADAPTIVE_NSGAII_FIXED.ipynb` | Main notebook: preprocessing, ST-DBSCAN, NSGA-II, TOPSIS |
| `full.py` | Shared functions taken from the notebook |
| `an.py`, `ex.py` | Baselines, sensitivity analysis, and 500-generation runs |
| `reg.py` | Summary by regency and city |
| `figs.py` | Statistical figures |
| `cek_ulang.py` | Independent recomputation from the raw FIRMS data |
| `validasi_gee.py` | Comparison with burned-area and peat maps (Table 7) |
| `hasil/` | Derived results (cluster tables, hypervolume per seed, comparison output) |

The maps in the article were produced in QGIS.

## Requirements

Python 3.13 with NumPy, Pandas, SciPy, scikit-learn, GeoPandas, Rasterio, pyproj, and Matplotlib.

## How to run

1. Download the VIIRS S-NPP active-fire data for Indonesia from NASA FIRMS.
2. Place the notebook in the data folder and run all cells.
3. Before running the `.py` scripts, change the file paths at the top of each script. `full.py` reads the notebook code from a text file.
4. Run the external comparison with:

```
python validasi_gee.py <raster.tif> <labeled_hotspots.csv> <priority_clusters.csv> <boundary.gpkg> <output_folder>
```

The raster contains the monthly MCD64A1 burn dates, the quality band, and the peat map, exported from Google Earth Engine.

## Data sources

- Active fires: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/), VIIRS S-NPP 375 m
- Burned area: MODIS MCD64A1 v6.1, https://doi.org/10.5067/MODIS/MCD64A1.061
- Peat: Global Peatland Map 2.0, Greifswald Mire Centre (CC BY-NC-SA 4.0)
- Administrative boundaries: GADM 4.1

Please follow the terms of each data provider when reusing the data.
