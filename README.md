# AN2DL 2026/27 – Galaxy Morphology Classification (Kaggle Challenge)

Image classification of galaxies into 10 morphology classes (named after pasta shapes) for the Polimi
*Artificial Neural Networks and Deep Learning* Kaggle challenge (`an2dl2627`).
The metric is F1; our best submission so far scores about **0.82**.

| ID | Class | ID | Class |
|:-:|:--|:-:|:--|
| 0 | Spaghetti alla rinfusa (disturbed) | 5 | Fusilli con la sbarra (barred spiral) |
| 1 | Gemelli (merging) | 6 | Fusilli stretti (tight spiral) |
| 2 | Gnocchi (round, smooth) | 7 | Riccioli (loose spiral) |
| 3 | Ravioli (round-ish) | 8 | Linguine (edge-on, no bulge) |
| 4 | Penne (cigar-shaped) | 9 | Lasagna (edge-on, bulge) |

## Competition rules we follow

- Only the provided competition data is used. **No external data.**
- General-purpose pretrained backbones (ImageNet, CLIP, DINOv2, EVA-02, ...) are allowed.
  **Models designed for space imagery (e.g. Zoobot) are not used.**

## Repository layout

```
data/            download script (data itself is git-ignored)
notebooks/       all experiments, numbered in the order they were run
requirements.txt Python dependencies
```

## Notebooks

| Notebook | What it does |
|---|---|
| `01_EDA`, `02_dataInspection` | Exploratory analysis and data inspection |
| `03_train_convnext` | ConvNeXt-Base baseline |
| `04`, `06`, `07`, `09`, `10`, `12` | EVA-02 (small/large), BEiT-v2, ConvNeXt-V2-Large and own experiments |
| `14`, `15`, `18` | ConvNeXt / hybrid multi-scale models and fold ensemble |
| `16`, `17` | Spiral and bar specialist models (did not help) |
| `19_..._local_data_audit` | Audit: duplicates, label conflicts, colour/noise statistics, train-vs-test shift |
| `20_..._dataset_cleaning_and_versions` | Cleaning: removes the "Paul the alien" photobombs, a blank frame and duplicate / contradictory-label images; builds Version A (with overexposed images) and Version B (without) with an identical validation split |
| `21_..._hybrid_5fold_384` | 5-fold CV at 384 px with CAFormer-B36, CoAtNet-RMLP2, SwinV2-Base; MixUp, EMA, 8-view D4 TTA |
| `22_..._diversity_5fold` | Same folds with ConvNeXt-V2-Base (384) and EVA-02-Base (448) for ensemble diversity |
| `23_..._giants_5fold_pure` | Large backbones (EVA-02-L, SigLIP, DINOv2-L, ConvNeXt-CLIP) with layer-wise LR decay; no pseudo-labels |
| `24_..._multiscale_tta_a100` | 16-view TTA (8 full-frame + 8 centre-zoom D4 views) without retraining |

## Key findings from the data audit

- About 332 training images (~7.7 %) contain a pasted "alien" photobomb with unreliable labels; none appear in the test set.
- A few exact-duplicate galaxies carry contradictory labels, and ~221 same-label duplicates leak across random splits.
- A bright/noisy "overexposed" subset (~23 % of train) is almost absent from the test set, so it is evaluated separately (Version A vs B).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Put your Kaggle credentials in `.env` or `kaggle.json` (both git-ignored), then download the data:

```bash
python data/importData.py
```

Notebooks `20`-`24` were run on Kaggle (2x T4) / Colab (A100, L4). They expect the cleaned data and
`folds_5fold.csv` produced by notebook `20` and, in `22`-`23`, Google Drive sync. Replace the
`<YOUR_...>` placeholders in those two notebooks with your own Drive folder IDs and token dataset.

## Credits

Notebooks `19`-`24` (data audit, cleaning, 5-fold pipelines, giant backbones, multi-scale TTA) were
developed jointly by our team. Notebooks `01`-`18` are our own earlier experiments.
