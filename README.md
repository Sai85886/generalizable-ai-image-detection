# Generalizable AI-Generated Image Detection

CS 682 (Neural Networks), Fall 2026 — Rayirth Pakala, Sai Teja Boga, Sudheer Bulusu, Sania, Gagan Veerabhadraiah

Which detectors of AI-generated images still work on generators they were never trained on? We train on Stable Diffusion v1.4 vs. real ImageNet images from [GenImage](https://github.com/GenImage-Dataset/GenImage) and test on held-out generators (ADM, BigGAN, Midjourney).

## Research questions

1. Do frozen CLIP features with a linear classifier transfer to unseen generators better than fine-tuned ResNet-18 or ViT-Tiny under a matched compute budget?
2. How much does each model degrade under JPEG compression, Gaussian blur, and resizing?
3. How much in-domain accuracy comes from dataset shortcuts (file format, compression, resolution)?

## Models

- ResNet-18, fully fine-tuned
- ViT-Tiny, fully fine-tuned
- Linear probe on frozen CLIP image features
- Shortcut baseline on file metadata only

## Setup

```bash
pip install -r requirements.txt
```

Data, checkpoints, and cached features are not committed; keep them on the shared Google Drive / Kaggle dataset.

## Data

The splits are frozen. `splits/manifest.csv` lists every image; `docs/data_report.md` has class balance and raw-image statistics.

| Split | Generator | Real | Fake |
|---|---|---|---|
| train | stable_diffusion_v_1_4 | 10,000 | 10,000 |
| val | stable_diffusion_v_1_4 | 1,000 | 1,000 |
| test | ADM, BigGAN, Midjourney | 2,000 each | 2,000 each |

**Getting the data:** download from the shared Drive folder and unzip into `data/` at the repo root:

- `genimage_processed.zip` (~800 MB): what every model trains and tests on. 224x224, all re-encoded as JPEG quality 95.
- `genimage_raw.zip` (~9 GB): the original files, only needed for the shortcut baseline.
- `genimage_sample.zip` (~110 MB): 360 images with their own `manifest.csv`, for quick code tests.

Paths in the manifest are relative to `data/`, e.g. `data/` + `processed/train/...jpg`.

**Manifest columns:**

| Column | Meaning |
|---|---|
| `image_id` | Unique id; use it in prediction files |
| `path` | Preprocessed image (use this for all models) |
| `label` | 0 = real, 1 = fake |
| `generator` | `stable_diffusion_v_1_4`, `ADM`, `BigGAN`, `Midjourney` |
| `split` | `train`, `val`, `test` |
| `raw_path`, `raw_format`, `raw_width`, `raw_height`, `raw_bytes` | Original file and its metadata, for the shortcut baseline |
| `source_path` | Path in the original GenImage release |

**Rebuilding from scratch** (about 30 minutes, ~27 GB of disk):

```bash
python -m src.data.download        # ~17 GB from Hugging Face (nebula/GenImage-arrow)
python -m src.data.build_dataset   # deterministic: seed 682
```

Set `DATA_ROOT` to keep data outside the repo.

## Layout

```
docs/        proposal and reports
data/        local data (git-ignored)
splits/      frozen manifest (which image is in which split)
src/         shared code: preprocessing, datasets, models, evaluation
notebooks/   Colab/Kaggle notebooks that import from src/
results/     metrics and figures
```

## Deadlines

- Nov 3: milestone
- Dec 15: final report
