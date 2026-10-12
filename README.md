# Satellite Ship Segmentation

Detecting and segmenting ships in high-resolution satellite imagery with deep learning — from a U-Net written from scratch to an optimised model served through an API.

> 🚧 **Work in progress.** This README is updated as each phase is completed.

---

## Overview

Maritime monitoring (illegal fishing, smuggling, traffic control, search and rescue) relies on finding small objects in huge amounts of satellite imagery. This project builds an end-to-end system that, given a 768×768 satellite image, returns a pixel-level mask and a bounding box for every ship.

The goal is not only a good score, but an **engineering comparison**:

1. A **U-Net implemented from scratch** in PyTorch
2. A **U-Net with a pretrained encoder** (ResNet / EfficientNet)
3. A modern **YOLO segmentation** model

…and then taking the best one to production: **ONNX export, quantization, latency benchmarks, a FastAPI service in Docker, and a Gradio demo**.

## Why this problem is hard

- **Extreme class imbalance** — most images contain no ships at all, and when they do, ships usually cover well under 1% of the pixels.
- **Tiny objects** — many ships are just a few dozen pixels.
- **Hard negatives** — clouds, waves, wakes, docks and coastline look a lot like ships.
- **Touching instances** — ships moored side by side in ports.

## Dataset

[Airbus Ship Detection Challenge](https://www.kaggle.com/competitions/airbus-ship-detection) (Kaggle).

| Item | Detail |
|---|---|
| Images | ~192k training images, 768×768 RGB (JPEG) |
| Labels | `train_ship_segmentations_v2.csv` — one row per ship, mask encoded as **run-length encoding (RLE)** |
| Empty images | Rows with an empty `EncodedPixels` = image with no ships |
| RLE format | Pairs of `start length`, 1-indexed, pixels numbered **column by column** (top to bottom, then left to right) |

> Dataset statistics will be added here after the exploratory analysis (Phase 1).

## Roadmap

### Phase 1 — Data & exploration
- [ ] Download a small local subset (CSV + a few hundred images)
- [ ] Implement RLE decoding/encoding with a round-trip test
- [ ] Quantify the class imbalance (images with ships, ships per image, ship size)
- [ ] Visualise samples with masks overlaid
- [ ] Build a PyTorch `Dataset` + `DataLoader` with augmentations (Albumentations)
- [ ] Define a balanced train/validation split (stratified by number of ships)

### Phase 2 — U-Net from scratch
- [ ] Implement U-Net (encoder, decoder, skip connections)
- [ ] Training loop with experiment tracking (MLflow or W&B)
- [ ] Compare loss functions: BCE vs Dice vs Focal vs combinations
- [ ] Metrics: IoU, Dice and object-level F2 (competition metric)

### Phase 3 — Pretrained models
- [ ] U-Net with pretrained encoder (`segmentation_models_pytorch`)
- [ ] YOLO segmentation (Ultralytics)
- [ ] "Ship / no ship" classifier to filter empty images
- [ ] Comparison table: accuracy vs model size vs inference speed

### Phase 4 — Optimisation & deployment
- [ ] Export to ONNX and quantize; benchmark CPU latency before/after
- [ ] FastAPI service: image in → masks + boxes out
- [ ] Docker image
- [ ] Gradio demo on Hugging Face Spaces
- [ ] CI with GitHub Actions (tests + image build)

## Results

| Model | Dice | IoU | F2 | Params | CPU latency |
|---|---|---|---|---|---|
| U-Net (from scratch) | – | – | – | – | – |
| U-Net + pretrained encoder | – | – | – | – | – |
| YOLO-seg | – | – | – | – | – |
| Best model, ONNX quantized | – | – | – | – | – |

## Demo

_Coming soon._

## Tech stack

Python · PyTorch · segmentation_models_pytorch · Albumentations · Ultralytics YOLO · MLflow / W&B · ONNX Runtime · FastAPI · Docker · Gradio · GitHub Actions

## Project structure

```
satellite-ship-segmentation/
├── scripts/              # numbered pipeline scripts (01_explore_data.py, ...)
├── data/                 # local data subset (not tracked by git)
├── outputs/              # figures, metrics, checkpoints (not tracked by git)
├── requirements.txt
└── README.md
```

## Getting started

### Local (development and exploration)

Training needs a GPU, so locally this project is used for writing code and exploring a small subset of the data.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

1. Accept the competition rules on Kaggle.
2. Download `train_ship_segmentations_v2.csv` and a few hundred images from `train_v2/`.
3. Place them like this:

```
data/
├── train_ship_segmentations_v2.csv
└── train_v2/
    ├── 00003e153.jpg
    └── ...
```

Then run:

```bash
python scripts/01_explore_data.py --self-test      # checks the RLE functions, no data needed
python scripts/01_explore_data.py                  # full analysis, figures saved to outputs/eda/
```

### Kaggle (full dataset and training)

Create a Kaggle Notebook, add the *Airbus Ship Detection* competition data and enable the GPU. The dataset is mounted at `/kaggle/input/airbus-ship-detection`, so nothing needs to be downloaded:

```bash
!git clone https://github.com/<your-user>/satellite-ship-segmentation.git
%cd satellite-ship-segmentation
!python scripts/01_explore_data.py --data-dir /kaggle/input/airbus-ship-detection --out-dir /kaggle/working/eda
```

## Decisions & lessons learned

_This section documents the key technical decisions, what did not work and why the approach changed._
