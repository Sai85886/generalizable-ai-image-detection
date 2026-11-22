# CLIP Results

## Method

We use OpenAI-pretrained OpenCLIP `ViT-L-14-quickgelu` as a frozen image encoder and L2-normalize its image features. A logistic-regression probe is fit on the frozen Stable Diffusion v1.4 training split; its decision threshold is selected on the Stable Diffusion v1.4 validation split by maximizing validation accuracy. The frozen manifest contains 10,000 real and 10,000 generated training images, 1,000 per class for validation, and 2,000 per class for each held-out test generator. The clean probe is fit once on the fixed cached features. Logistic regression is deterministic for this setup, so rerunning it with different seeds does not produce independent clean-baseline variation.

## Clean results

| Evaluation generator | AUROC | Accuracy at validation threshold |
|---|---:|---:|
| Stable Diffusion v1.4 (validation) | 0.9880 | 0.9460 |
| ADM | 0.7469 | 0.6218 |
| BigGAN | 0.6482 | 0.5040 |
| Midjourney | 0.9215 | 0.8253 |

These are the measured seed-0 clean results. They are not a mean over seeds.

## Robustness

The plan specifies JPEG quality 95/75/50/30, Gaussian blur sigma 1/2/3, and downsampling by 0.5/0.25 followed by upsampling. Corrupted-test AUROC, accuracy, and change from the clean baseline: **[pending integration with the shared corruption implementation and final runs]**.

## Augmentation effect

Augmented-probe results on clean and corrupted test images: **[pending confirmed augmentation protocol and final runs]**.

## Seed variance

Augmented-probe mean ± standard deviation over seeds 0, 1, and 2: **[pending final runs]**. The clean baseline remains seed 0 and is not represented as varying by seed.

## Inference latency

On MPS, single-image CLIP-plus-probe latency over 100 measured runs after 10 warmups was **182.50 ms median**, **178.22 ms mean**, and **236.33 ms at the 95th percentile**. Model loading and disk I/O were excluded.
