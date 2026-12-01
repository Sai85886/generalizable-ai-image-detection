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
python -m src.clip.extract_clip_features --out features/clip_vitl14_clean.npz

# Fit the seed-0 probe and write predictions in the shared results/preds format.
python -m src.clip.train_clip_probe --features features/clip_vitl14_clean.npz

# Measure single-image CLIP-plus-probe latency (preprocessing and inference;
# model loading and disk I/O excluded).
python -m src.clip.measure_clip_latency --model checkpoints/clip_linear_probe_seed0.joblib
```

The plan's Section 7 defines the shared test conditions: JPEG quality 95, 75, 50, and 30; Gaussian blur sigma 1, 2, and 3; and downsampling by 0.5 and 0.25 followed by upsampling to 224x224. Their identifiers are `jpeg_95`, `jpeg_75`, `jpeg_50`, `jpeg_30`, `blur_1`, `blur_2`, `blur_3`, `resize_0.5`, and `resize_0.25`. The merged `make prepare-corruptions` workflow and CLIP feature extractor both call `apply_corruption` in `src/clip/corruption_config.py`, so they use the same transform definitions and backend. That backend is still marked temporary (`temporary_pil`); confirm with the team that these PIL parameters are final before reporting cross-model robustness results.

```bash
# Required 100-image stratified smoke test; all temporary outputs stay in results/tmp/.
python -m src.clip.smoke_test_clip_robustness --device auto --limit 100

# Full temporary runs are guarded by explicit parameter confirmation.
CONFIRM_CORRUPTION_PARAMETERS=yes RUN_FULL_CLIP_ROBUSTNESS=yes ./scripts/run_clip.sh
```

The augmented probe combines clean training features with one seeded random view per training image. Each random view is clean with probability 0.5; otherwise it uses one of the configured JPEG or blur transforms, as specified by the plan's augmentation ablation. Seeds 0, 1, and 2 control transform choices and training shuffle. The clean probe is fit once: logistic regression on fixed features is deterministic for this setup, so repeating it across seeds would not provide independent runs. Temporary features, checkpoints, predictions, metrics, and plots are kept under the ignored `results/tmp/` directory, separate from final report tables.

Run `bash scripts/run_clip.sh` for the smoke test. It runs the full temporary experiment only when both confirmation environment variables are explicitly set. Do not copy temporary robustness numbers into the final results section.

Seed-0 clean results and the ROC figure are in [`results/clip_baseline.md`](results/clip_baseline.md) and [`results/clip_roc_seed0.png`](results/clip_roc_seed0.png); the prediction file is [`results/preds/clip_clean_seed0.csv`](results/preds/clip_clean_seed0.csv), latency measurements are in [`results/clip_latency.csv`](results/clip_latency.csv), and the combined draft section is [`results/clip_results.md`](results/clip_results.md).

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

**Loading the data in PyTorch** (`src/data/dataset.py`): each batch is a dict with `image`, `label`, `image_id`, and `generator`. Take normalization from the timm model, since ResNet-18 and ViT-Tiny were pretrained with different mean/std.

```python
from src.data.dataset import make_loader, norm_stats, eval_sets
mean, std = norm_stats(model)
train_loader = make_loader("train", mean, std, train=True, seed=0)   # augment=True for the blur/JPEG ablation
for name, (split, generator) in eval_sets().items():                 # val, ADM, BigGAN, Midjourney
    loader = make_loader(split, mean, std, generator=generator)       # corruption=fn for robustness tests
```

`python -m src.data.dataset` checks that every image is in place and times the loader.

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
