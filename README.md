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

## Layout

```
docs/        proposal and reports
data/        local data (git-ignored)
src/         shared code: preprocessing, datasets, models, evaluation
notebooks/   Colab/Kaggle notebooks that import from src/
results/     metrics and figures
```

## Deadlines

- Nov 3: milestone
- Dec 15: final report
