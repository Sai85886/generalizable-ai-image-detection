---
title: "Generalizable AI-Generated Image Detection — Project Plan"
subtitle: "CS 682, Fall 2026 · Final report due Tuesday, December 15"
author: "Rayirth Pakala · Sai Teja Boga · Sudheer Bulusu · Sania · Gagan Veerabhadraiah"
date: "Plan as of November 11, 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
---

# 1. What we are doing

We are building detectors that look at an image and decide whether it is a **real photograph** or **AI-generated**. The real test is not how well they work on the generator they were trained on, but whether they still work on **generators they have never seen**, and on images that have been compressed, blurred, or resized.

We train every model on one generator, **Stable Diffusion v1.4**, against real ImageNet photos from the **GenImage** benchmark. We then test on three held-out generators: **ADM**, **BigGAN**, and **Midjourney**.

We compare three approaches, all trained on identical data splits and the same training budget:

1. **ResNet-18**, ImageNet-pretrained and fully fine-tuned.
2. **ViT-Tiny**, ImageNet-pretrained and fully fine-tuned.
3. **Frozen CLIP image features with a linear classifier.** The features are extracted once and cached.

We also run a **shortcut baseline**: a classifier that sees only file size, JPEG quality, and image dimensions, never the pixels. If it scores well, the dataset has shortcuts, and our preprocessing must remove them.

The project answers three research questions from the proposal:

- **Q1.** Do frozen CLIP features transfer to unseen generators better than fine-tuned ResNet-18 or ViT-Tiny?
- **Q2.** How much does each model degrade under JPEG compression, Gaussian blur, and resizing, and does training with augmentation close the gap?
- **Q3.** How much of the in-domain accuracy comes from dataset shortcuts rather than real generation artifacts?

The deliverable is a **research-style report** (abstract, introduction, related work, method, experiments, results, analysis, conclusion), uploaded by **Tuesday, December 15**.

# 2. Key dates

| Date | What must be done |
|------|------------------|
| **Wed Nov 11** | **Done:** full dataset built, checked, and frozen, and shared on Google Drive. |
| **Thu Nov 12** | Everyone has downloaded the data, and the two file formats in Section 5 are agreed. |
| **Sun Nov 15** | Shortcut baseline result and a first ResNet-18 run on the real data. |
| **Sun Nov 22** | All three models trained (seed 0) and evaluated on all held-out generators. Go/no-go decision on ViT-Tiny. |
| **Sun Nov 29** | Robustness results for all models, augmentation retraining done, seeds 1 and 2 underway. |
| **Sun Dec 6** | All seeds done and all analysis figures made. **Results are frozen; no new experiments after this.** |
| **Wed Dec 9** | Every report section drafted. |
| **Sat Dec 12** | Full report read-through by the whole team. |
| **Tue Dec 15** | **Final report uploaded.** |

# 3. Who does what

Each person owns one part of the pipeline and the matching report sections. Swap roles if someone prefers a different part, but keep exactly one owner per task.

| Person | Owns | Writes in the report |
|---|--------|-----|
| **Sai Teja** | Data pipeline (done). Shortcut baseline on the raw files. The shortcut-versus-model analysis, data questions from the team, and assembling the report. | Abstract, Introduction, Dataset, Shortcut baseline, Q3 analysis |
| **Rayirth** | Shared training script. ResNet-18 runs, ResNet augmentation retraining, and Grad-CAM for ResNet. | Method (training setup), ResNet results |
| **Sudheer** | Dataset loader and transforms. ViT-Tiny runs, ViT augmentation retraining, and attention maps. | ViT results, Limitations |
| **Sania** | CLIP feature extraction and caching (clean, corrupted, and augmented images), the linear probe, and inference latency. Helps Gagan with results plots. | Related Work, CLIP results |
| **Gagan** | Evaluation code (all metrics), corruption pipeline, full evaluation of every model, results tables and plots. | Experimental setup, Q1 and Q2 results, all figures |

# 4. What can run in parallel

**Everything runs in parallel.** The data is ready, so nothing blocks anyone: everyone works on the full dataset from day one. The only dependency is that evaluation needs each model's predictions, and Gagan evaluates each model as soon as its predictions arrive.

| Task | Owner | Can start now? | Waits on |
|---|---|---|---|
| Training script (ResNet/ViT) | Rayirth | Yes | Nothing |
| Dataset loader, ViT-Tiny setup | Sudheer | Yes | Nothing |
| Shortcut baseline | Sai Teja | Yes | Nothing |
| CLIP feature extraction and probe | Sania | Yes | Nothing |
| Metrics code, corruption transforms | Gagan | Yes, with made-up prediction files | Real predictions (week 2) |
| ResNet-18 / ViT-Tiny training | Rayirth, Sudheer | Yes, once the training script works | The shared training script; both run at the same time |
| Robustness evaluation | Gagan + all model owners | After each model's seed 0 | That model's checkpoint |
| Augmentation retraining | Rayirth, Sudheer | After seed 0 | Nothing else; runs alongside robustness tests |
| Seeds 1 and 2 | All model owners | After seed 0 works | Nothing else |
| Grad-CAM, attention maps | Rayirth, Sudheer | After seed 0 | That model's checkpoint |
| Shortcut-vs-model disagreement | Sai Teja | After seed 0 predictions | Shortcut baseline + model predictions |
| Report writing | Everyone | Related Work and Dataset can start now | Results for the results sections |

**Writing can also start early.** Related Work (Sania), Dataset (Sai Teja), and Method (Rayirth) don't depend on results and can be drafted during weeks 1 and 2.

# 5. Shared rules that make parallel work possible

We agree on two file formats on day one. As long as everyone reads and writes these formats, the five pieces of work fit together without anyone waiting on anyone else.

**Data manifest**, `splits/manifest.csv` in the repo (also included in the Drive zips). This one is already done. One row per image:

`image_id, path, label, generator, split`, where label is 0 for real and 1 for fake, and split is train, val, or test. Extra columns (`raw_path`, `raw_format`, `raw_width`, `raw_height`, `raw_bytes`) describe the original file, for the shortcut baseline. The README's Data section explains every column.

**Prediction files**, written by every model. One file per model, setting, and seed, saved as `results/preds/<model>_<setting>_seed<k>.csv`, with one row per image:

`image_id, generator, corruption, seed, score, label`, where score is the model's probability that the image is fake.

Gagan's evaluation code reads only these prediction files, so it never needs to know which model produced them.

Other shared rules:

- **One shared config** for ResNet-18 and ViT-Tiny: the same epochs, batch size, image size (224x224), optimizer, and training data. This is how we keep the training budget matched, as promised in the proposal.
- **Seeds 0, 1, 2** for every model and setting. We report mean and standard deviation.
- **Validation data for tuning, test data only for final evaluation.** No choices are made by looking at test results.
- **Code lives in `src/`**, and notebooks only import from it. Each task gets its own branch, and one teammate looks at the pull request before it merges into `main`.
- **Never commit data, checkpoints, or features to git.** The `.gitignore` already blocks them; they go on the shared Google Drive.

# 6. Data

From GenImage, we use the folders for Stable Diffusion v1.4, ADM, BigGAN, and Midjourney. Each generator comes with its own real ImageNet photos.

| Split | Generator | Real | Fake |
|---|---|---|---|
| Train | Stable Diffusion v1.4 | 10,000 | 10,000 |
| Validation | Stable Diffusion v1.4 (held out) | 1,000 | 1,000 |
| Test | ADM | 2,000 | 2,000 |
| Test | BigGAN | 2,000 | 2,000 |
| Test | Midjourney | 2,000 | 2,000 |

That is 34,000 images in total, within the proposal's 20k–50k range. **The dataset is built and frozen**, using a fixed random seed so anyone can rebuild exactly the same splits.

**Getting the data.** Download from the shared Google Drive folder and unzip into `data/` at the repo root:

- `genimage_processed.zip` (about 800 MB): what every model trains and tests on. **Everyone needs this.**

The raw, unprocessed originals (about 9 GB) stay on Sai Teja's machine, since only the shortcut baseline uses them. Ask Sai Teja if you need any raw files.

**Preprocessing**, as in the proposal:

- Every image is resized (shorter side) and center-cropped to 224x224.
- Every image, real and fake, is re-encoded as **JPEG at quality 95**, so that file format and compression are no longer clues to the label.
- The **raw, unprocessed** originals are kept separately for the shortcut baseline.

**Data checks (all passed):**

- Every split is exactly balanced between real and fake.
- No corrupt images. One near-duplicate across splits was found by perceptual hashing and removed.
- Real images look the same across all generators (JPEG, about 500x375 pixels, about 105–125 KB), so the proposal's risk of mismatched real images did not materialize.

**What the raw data shows.** Every real image is a JPEG and every fake image is a PNG, and their sizes differ a lot (for example, Midjourney fakes are 1024x1024 and about 1.2 MB). This is exactly the shortcut the proposal worries about, so the shortcut baseline should score very high on raw files.

**Leftover clues after preprocessing**, to mention in the report's limitations:

- BigGAN fakes start at only 128x128, so after upscaling they look blurrier than the real images.
- Real images were JPEGs before we re-encoded them, so they carry traces of double compression that fakes don't.

The full statistics are in `docs/data_report.md`.

# 7. Experiments

**Models.** These are the three compared methods from Section 1, plus the shortcut baseline.

**Training.** ResNet-18 and ViT-Tiny share one training script, one config, and one budget. Learning rate is picked with a small search on the validation set. The CLIP linear probe is a logistic regression on cached features.

**Robustness study (Q2).** Every trained model is tested on held-out generators under each of these corruptions:

- **JPEG compression** at quality 95, 75, 50, and 30.
- **Gaussian blur** with sigma 1, 2, and 3.
- **Downsizing** by a factor of 0.5 and 0.25, then resizing back to 224x224.

**Augmentation ablation.** ResNet-18 and ViT-Tiny are retrained with random JPEG compression and blur applied during training, to see whether this closes the robustness gap (following Wang et al., 2020). The CLIP probe gets the same treatment by training on features of augmented images.

**Metrics.** All of these come from the proposal:

- **Cross-generator AUROC**, the primary metric.
- Accuracy and F1, with the decision threshold chosen on validation data.
- False-positive rate at a fixed 95% true-positive rate.
- Performance drop for each corruption, relative to clean images.
- Inference latency, measured on the same Mac for every model.
- Mean and standard deviation over 3 seeds.

**Qualitative analysis.**

- **Grad-CAM** (ResNet) and **attention maps** (ViT) on correct and incorrect predictions.
- Example failure cases for each generator.
- Images where the shortcut baseline and the main models disagree.

# 8. Week-by-week plan

## Week 1 — Wed Nov 11 to Sun Nov 15: Data and shared code

- **Everyone:** download `genimage_processed.zip` from Google Drive by **Thu Nov 12**.
- **Sai Teja:** data pipeline **done on Nov 11**. Build the shortcut baseline on the raw files (file format, file size, dimensions, JPEG quality). Answer data questions and start drafting the Dataset section.
- **Rayirth:** write `src/train.py`. It uses timm models, picks the Mac GPU automatically, uses mixed precision, saves checkpoints so runs can resume, and logs to W&B.
- **Sudheer:** write the dataset loader and transforms (reading `splits/manifest.csv`). Get ViT-Tiny training.
- **Sania:** write the CLIP feature extraction script and extract features for the clean images.
- **Gagan:** write `src/evaluate.py` for all the metrics, reading the prediction files. Write the corruption transforms.
- **Writing:** Sania starts Related Work.
- **By Sun Nov 15:** a shortcut baseline result and a first ResNet-18 run on the real data.

## Week 2 — Nov 16 to Nov 22: All three models, seed 0

- Rayirth trains ResNet-18, Sudheer trains ViT-Tiny, and Sania extracts CLIP features and trains the probe, **all at the same time**.
- Each model writes its predictions for validation and all three held-out generators.
- Gagan evaluates every model and produces the first cross-generator results table, an early answer to Q1.
- Sai Teja finalizes the shortcut baseline results on all held-out generators and starts the Q3 analysis.
- **Writing:** Sai Teja drafts Dataset, and Rayirth drafts Method.
- **Sun Nov 22, go/no-go:** if we are behind schedule, we drop ViT-Tiny (see Section 10).

## Week 3 — Nov 23 to Nov 29: Robustness and augmentation (Thanksgiving week)

- Gagan builds the corrupted test sets. Every model owner runs their model on them, and Sania extracts CLIP features for them.
- Rayirth and Sudheer retrain with JPEG and blur augmentation.
- Every model owner starts seeds 1 and 2.
- **Queue long runs before the holiday** and leave Macs plugged in overnight, so the machines keep working while people are away.

## Week 4 — Nov 30 to Dec 6: Seeds and analysis

- Finish all seeds. Gagan builds the final tables with mean and standard deviation.
- Rayirth makes Grad-CAM figures and Sudheer makes attention maps, on both correct and incorrect predictions.
- Sai Teja analyzes shortcut-versus-model disagreements and failure cases by generator (Q3).
- Sania measures inference latency for all models.
- Gagan finalizes all plots, with Sania's help.
- **Sun Dec 6: results are frozen.**

## Week 5 — Dec 7 to Dec 15: Research report

- Everyone drafts their sections (listed in Section 3) by **Wed Dec 9**.
- Sai Teja assembles the full report and writes the Abstract, Introduction, and Conclusion.
- Full team read-through on **Sat Dec 12**, then fix comments.
- **Upload by Tue Dec 15.**

We write in **LaTeX on Overleaf**, using the course's template if one is required, or the CVPR template otherwise, with one shared project.

# 9. Working on Macs

All of us use Macs, and everything in this project runs on them. PyTorch uses the Mac's built-in GPU through the **MPS** backend, and the training script selects it automatically.

- **ResNet-18 and ViT-Tiny** train comfortably in 16 GB of memory. A full run on 20,000 images should take under an hour.
- **CLIP feature extraction** with the large model is the slowest job, because it runs over the clean test set and every corrupted version. Run it **overnight**. Kaggle's free GPUs are a backup if it is too slow.
- **Keep the Mac awake during long runs:** plug it in and start the job with `caffeinate -i python ...`, so the Mac doesn't sleep partway through.
- **Run all seeds of one model on the same Mac**, and write down which Mac it was. Results can differ slightly between machines, and keeping each model on one machine keeps the comparison fair.
- **Measure latency on one Mac for every model**, so the numbers are comparable.

# 10. Risks and fallback

| Risk | What we do |
|-----|-------|
| Leftover clues after preprocessing (BigGAN upscaling, double JPEG on real images) | Report them as limitations, and check with Grad-CAM and the shortcut analysis whether the models rely on them. |
| Models learn shortcuts instead of real artifacts | Uniform resizing and JPEG re-encoding, with the shortcut baseline as a check. |
| Real images differ across generators | Sai Teja checks this in week 1. |
| Not enough time | **On Nov 22, if we are behind, drop ViT-Tiny**, as the proposal says, and move Sudheer to seeds and robustness runs. ResNet-18 plus CLIP still answers all three research questions. |
| A Mac is too slow for a job | Move that job to Kaggle's free GPU. |

# 11. Check-ins

- **15-minute standups every Monday and Thursday:** what's done, what's next, what's blocked.
- **Post blockers in the group chat immediately** rather than waiting for the next standup.
- **All results go in one place,** W&B plus the `results/` folder in the repo, so anyone can find any number for the report.
