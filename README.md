# Multi-Temporal SAR Deep Learning for Flood Inundation Mapping, Severity Estimation, and Short-Horizon Forecasting in the Sylhet–Sunamganj Haor Region of Bangladesh

This repository contains the end-to-end 3-cell Jupyter Notebook (`1.ipynb`) and pipeline code for the CSE 4100 thesis project at Varendra University.

## Dataset
The dataset used in this study is publicly archived on Zenodo:

- **Dataset Link:** [https://zenodo.org/records/15522606](https://zenodo.org/records/15522606)

Dataset details:
- Multi-temporal Sentinel-1 SAR (VV/VH) GeoTIFF patches
- Paired binary flood ground-truth masks
- Geo-cropped to the Sunamganj Haor region (`90.80–91.70°E, 24.70–25.30°N`)

## Project Overview
- **Study Area:** Sylhet–Sunamganj Haor Region, Bangladesh (~10,000 km² wetland system)
- **Input Data:** Multi-temporal Sentinel-1 SAR (VV/VH) + Sentinel-2 optical bands
- **Task:** Joint pixel-level flood inundation mapping, region-level severity estimation, and short-horizon flood forecasting
- **Model:** `FloodThesisModel` — a band-adaptive 3-head deep neural network built on a ResNet-34 U-Net backbone with a spatial ConvGRU forecast head

## Repository Structure
- `1.ipynb` — Complete 3-cell pipeline:
  - **Cell 1:** Geo-cropping and image/label separation
  - **Cell 2:** Multi-temporal `.npz` sequence generation (`T=2`) and `dataset_manifest.csv`
  - **Cell 3:** Multi-task training, quantitative held-out evaluation, baselines, and 4-panel figure generation
- `README.md` — This file

## Data Pipeline (3-Cell Workflow)

### Cell 1 — Geo-Crop & Label Separation
- Scans raw GeoTIFF dataset (9,144 TIFs / 4,572 image candidates)
- Filters files to the Sunamganj Haor WGS84 bounding box
- Separates `images/` from `labels/` to prevent data leakage
- Outputs: 120 cropped image+label `.tif` pairs and preview PNGs

### Cell 2 — Multi-Temporal `.npz` & Manifest
- Aligns image and label shapes by snapping to common overlapping windows
- Normalizes SAR bands (z-score per channel)
- Builds `T=2` sequences `(T, H, W, C)` with real binary ground-truth masks `(T, H, W)`
- Outputs: 67 valid Sunamganj `.npz` files + `dataset_manifest.csv` (80/20 train/test split)

### Cell 3 — Training, Evaluation & Visualization
- Loads `.npz` sequences using PyTorch `DataLoader`
- Trains `FloodThesisModel` with `MultiTaskFloodLoss` (BCE + Dice + L1 severity loss)
- Evaluates on held-out test split
- Compares against **Persistence** and **Otsu** baselines
- Generates 4-panel thesis figures: SAR Input | Ground Truth | Blue Flood Prediction + Severity | Short-Horizon Forecast

## Model Architecture (`FloodThesisModel`)
- **Input Projection:** `1×1 Conv2d` maps arbitrary band counts (1, 2, 4+) to 3 channels
- **Backbone:** ResNet-34 U-Net encoder-decoder (`segmentation-models-pytorch`, ImageNet weights)
- **Head 1 — Inundation Mapping:** Pixel-level flood segmentation logits
- **Head 2 — Severity Estimation:** Fully connected regression head → severity score `0–1`
- **Head 3 — Short-Horizon Forecast:** Spatial ConvGRU + Conv2d forecast head predicting next-step flood mask
- **Loss:** Combined `BCEWithLogitsLoss` + `L1Loss`
- **Optimizer:** `AdamW` (lr=1e-4)

## Pilot Quantitative Results (Held-Out Test — 13 Sunamganj Patches)
| Metric | Value |
|---|---|
| Inundation IoU | **0.6098** |
| Inundation F1 | **0.7012** |
| Precision | **0.6913** |
| Recall | **0.7389** |
| Severity MAE / RMSE | **0.2673 / 0.2971** |
| Forecast MAE / RMSE | **0.1793 / 0.2211** |
| Baseline Persistence IoU | 0.5438 |
| Baseline Otsu IoU | 0.5235 |

## Environment Setup
```bash
# Create virtual environment (Python 3.10+)
uv venv --python 3.14

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
uv pip install numpy rasterio torch torchvision segmentation-models-pytorch ipykernel matplotlib
