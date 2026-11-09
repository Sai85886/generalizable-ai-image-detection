# Project Plan (Nov 9 – Dec 15)

Five weeks to the final report. Data is the critical path: nothing can be trained until the splits are frozen, so week 1 is about getting data and shared code in place by **Fri Nov 13**. Until then, everyone writes and tests their code against a small sample (~200 images).

Roles below are a starting point; swap if someone prefers a different part.

## Roles

| Person | Owns | Report sections |
|---|---|---|
| **Sai Teja** | Data pipeline: download, preprocessing, splits, dedup, shared data storage. Later: shortcut-vs-model disagreement analysis, report integration | Data, Shortcut analysis |
| **Rayirth** | Shared training script (config, mixed precision, checkpointing, W&B) + ResNet-18 runs + ResNet augmentation ablation | Method, ResNet results |
| **Sudheer** | ViT-Tiny runs (on the shared training script) + ViT augmentation ablation + attention maps | ViT results |
| **Sania** | Shortcut baseline (metadata features on raw images) + CLIP feature caching + linear probe + inference latency | CLIP results, Shortcut baseline |
| **Gagan** | Evaluation module (metrics), corruption pipeline, full evaluation matrix, result tables and plots, Grad-CAM for ResNet | Robustness, Figures |

## Data subset

| Split | Source | Real | Fake |
|---|---|---|---|
| Train | Stable Diffusion v1.4 | 10k | 10k |
| Validation | Stable Diffusion v1.4 (held out) | 1k | 1k |
| Test | ADM, BigGAN, Midjourney (each) | 2k | 2k |

About 34k images total. Every image is resized/center-cropped to 224x224 and re-encoded as JPEG at a single fixed quality. Keep a copy of the **raw** test images for the shortcut baseline.

## Shared interfaces (agree on day 1)

These keep the five pieces of work pluggable:

- **Manifest CSV** (`data/manifest.csv`): `image_id, path, label, generator, split` (label: 0 = real, 1 = fake).
- **Prediction CSV**: every model writes `image_id, generator, corruption, seed, score, label` to `results/preds/<model>_<setting>_seed<k>.csv`. The evaluation module only reads these files, so it never needs to know which model produced them.
- **Config**: one `configs/*.yaml` per run; the training budget (epochs, batch size, image size) is shared across ResNet and ViT.
- **Seeds**: 0, 1, 2.

## Week by week

### Week 1 — Nov 9–15: Data and infrastructure
- **Sai Teja**: download the four generators; preprocessing script; build the manifest and freeze splits by **Fri Nov 13**; near-duplicate check; upload to a shared Kaggle dataset / Drive.
- **Rayirth**: `src/train.py` with timm models, mixed precision, checkpoint/resume (Colab sessions die), W&B logging; test it on the sample.
- **Sudheer**: dataset class and transforms; get ViT-Tiny running through the training script on the sample.
- **Sania**: extract metadata features (file size, JPEG quality, dimensions, format) from raw images; shortcut classifier; CLIP feature extraction script.
- **Gagan**: `src/evaluate.py` (AUROC, accuracy, F1, FPR at 95% TPR) reading prediction CSVs; corruption transforms (JPEG quality levels, Gaussian blur, downsizing).
- **Sun Nov 15 checkpoint**: shortcut baseline result and a first ResNet-18 run on real data.

### Week 2 — Nov 16–22: All three models, seed 0
- Train ResNet-18 (Rayirth) and ViT-Tiny (Sudheer) under the same budget; CLIP linear probe (Sania).
- Each model writes predictions for validation and all held-out generators.
- Gagan runs the evaluation matrix and produces the first cross-generator table (answers research question 1, preliminary).
- Sai Teja: verify that real images match in distribution across generators; start the analysis notebook.

### Week 3 — Nov 23–29: Robustness and ablation (Thanksgiving week)
- Gagan generates corrupted test sets; Sania caches CLIP features for them.
- Every model is evaluated on every corruption (research question 2).
- Rayirth and Sudheer retrain with random JPEG + blur augmentation.
- Start seeds 1 and 2 for all models. Queue runs before the holiday so the GPUs keep working.

### Week 4 — Nov 30–Dec 6: Seeds and analysis
- Finish all seeds; report mean ± std.
- Grad-CAM (Gagan) and attention maps (Sudheer) on correct and incorrect predictions.
- Sai Teja: where the shortcut baseline and the models disagree, plus failure cases by generator (research question 3).
- Sania: inference latency.
- **Freeze all results by Sat Dec 6.** No new experiments after this.

### Week 5 — Dec 7–15: Report
- Each person drafts their sections by **Wed Dec 9**.
- Gagan finalizes figures; Sai Teja integrates and edits.
- Full read-through by **Sat Dec 12**; buffer until the **Tue Dec 15** submission.

## Working rules

- Standups Mon and Thu, 15 minutes: what's done, what's blocked.
- Code goes in `src/`; notebooks in `notebooks/` only import from `src/` and don't contain logic.
- Branch per task, open a PR, and get one teammate to look at it before merging to `main`.
- Never commit data, checkpoints, or features (the `.gitignore` already blocks these).
- The test set is used only for evaluation, never for tuning.

## Fallback

If we're behind schedule on **Nov 22**, drop ViT-Tiny and put Sudheer on the seeds and robustness runs. ResNet-18 plus CLIP still answers all three research questions.
