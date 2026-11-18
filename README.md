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

## CLIP feature extraction and probe

The CLIP baseline uses OpenCLIP's OpenAI-pretrained `ViT-L-14-quickgelu` image encoder, matching the activation used by those weights. Features are L2-normalized and cached locally; a logistic-regression probe is fit on the training features, with its decision threshold selected on validation data. The default manifest is `splits/manifest.csv`; the data root is detected from `data/processed` or `data/genimage_processed/processed` (or set `DATA_ROOT` explicitly).

```bash
# Extract/cache clean features (model weights are downloaded on the first run).
python -m src.extract_clip_features --out features/clip_vitl14_clean.npz

# Fit the seed-0 probe and write predictions in the shared results/preds format.
python -m src.train_clip_probe --features features/clip_vitl14_clean.npz

# Measure single-image CLIP-plus-probe latency (preprocessing and inference;
# model loading and disk I/O excluded).
python -m src.measure_clip_latency --model checkpoints/clip_linear_probe_seed0.joblib
```

To evaluate a corruption without materializing another image dataset, apply the transform during feature loading. `--split test` keeps these runs on the held-out generators; supported settings are `jpeg_q95`, `jpeg_q75`, `jpeg_q50`, `jpeg_q30`, `blur_sigma1`, `blur_sigma2`, `blur_sigma3`, `resize_0p5`, and `resize_0p25`.

```bash
python -m src.extract_clip_features --split test --apply-corruption jpeg_q75 \
  --out features/clip_vitl14_jpeg_q75.npz
python -m src.train_clip_probe \
  --features features/clip_vitl14_jpeg_q75.npz \
  --model checkpoints/clip_linear_probe_seed0.joblib --setting jpeg_q75
```

To train the augmented probe, extract the augmented training images into a separate cache, then pass that cache using `--train-features`. The clean cache remains the source for validation and clean predictions:

```bash
python -m src.extract_clip_features \
  --manifest /path/to/augmented_train_manifest.csv --root /path/to/augmented_images \
  --corruption augmented \
  --out features/clip_vitl14_augmented_train.npz
python -m src.train_clip_probe \
  --features features/clip_vitl14_clean.npz \
  --train-features features/clip_vitl14_augmented_train.npz \
  --save-model checkpoints/clip_linear_probe_augmented_seed0.joblib \
  --setting augmented
```

Caches and checkpoints are excluded from git. Prediction and latency outputs are saved under `results/` for the report. A first full extraction may take a long time; keep the computer awake during the run.

Seed-0 clean results and the ROC figure are in [`results/clip_baseline.md`](results/clip_baseline.md) and [`results/clip_roc_seed0.png`](results/clip_roc_seed0.png); the prediction file is [`results/preds/clip_clean_seed0.csv`](results/preds/clip_clean_seed0.csv), and latency measurements are appended to [`results/clip_latency.csv`](results/clip_latency.csv).

## Data

The splits are frozen. `splits/manifest.csv` lists every image; `docs/data_report.md` has class balance and raw-image statistics.

| Split | Generator | Real | Fake |
|---|---|---|---|
| train | stable_diffusion_v_1_4 | 10,000 | 10,000 |
| val | stable_diffusion_v_1_4 | 1,000 | 1,000 |
| test | ADM, BigGAN, Midjourney | 2,000 each | 2,000 each |

**Getting the data:** download from the shared Drive folder and unzip into `data/` at the repo root:

- `genimage_processed.zip` (~800 MB): what every model trains and tests on. 224x224, all re-encoded as JPEG quality 95.
- The raw original files (~9 GB) are not on Drive. Only the shortcut baseline uses them, and they stay on Sai Teja's machine; ask Sai Teja if you need any.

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
