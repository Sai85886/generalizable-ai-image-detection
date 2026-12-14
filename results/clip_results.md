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

We evaluated the confirmed PIL corruption settings on all 12,000 held-out test images: JPEG quality 95/75/50/30, Gaussian blur sigma 1/2/3, and downsampling by 0.5/0.25 followed by bicubic upsampling to 224x224. The clean-trained probe is seed 0. Augmented-probe values are mean ± sample standard deviation over seeds 0–2. The augmented training condition uses a seeded random JPEG/blur view with clean probability 0.5, combined with clean training features.

| Test condition | ADM clean / augmented | BigGAN clean / augmented | Midjourney clean / augmented |
|---|---:|---:|---:|
| Clean | 0.7469 / 0.7594 ± 0.0043 | 0.6482 / 0.7426 ± 0.0044 | 0.9215 / 0.9264 ± 0.0008 |
| JPEG 95 | 0.7406 / 0.7526 ± 0.0044 | 0.6431 / 0.7376 ± 0.0044 | 0.9205 / 0.9257 ± 0.0008 |
| JPEG 75 | 0.6351 / 0.5945 ± 0.0044 | 0.5890 / 0.6164 ± 0.0017 | 0.8991 / 0.9048 ± 0.0011 |
| JPEG 50 | 0.5402 / 0.5150 ± 0.0025 | 0.6285 / 0.6179 ± 0.0018 | 0.8683 / 0.8856 ± 0.0011 |
| JPEG 30 | 0.5648 / 0.5303 ± 0.0018 | 0.6523 / 0.6569 ± 0.0006 | 0.8402 / 0.8603 ± 0.0015 |
| Blur σ=1 | 0.5702 / 0.5905 ± 0.0047 | 0.5593 / 0.6309 ± 0.0043 | 0.8805 / 0.8932 ± 0.0009 |
| Blur σ=2 | 0.6122 / 0.6017 ± 0.0004 | 0.6078 / 0.6300 ± 0.0013 | 0.8217 / 0.8379 ± 0.0013 |
| Blur σ=3 | 0.5674 / 0.5503 ± 0.0023 | 0.5679 / 0.5749 ± 0.0010 | 0.7609 / 0.7822 ± 0.0029 |
| Resize 0.5× | 0.6323 / 0.6128 ± 0.0040 | 0.5574 / 0.5836 ± 0.0052 | 0.8931 / 0.8981 ± 0.0009 |
| Resize 0.25× | 0.6097 / 0.5967 ± 0.0033 | 0.5559 / 0.5674 ± 0.0012 | 0.8326 / 0.8429 ± 0.0014 |

The largest observed AUROC drops for the clean-trained probe were on ADM under JPEG 50 (0.2067), BigGAN under resize 0.25× (0.0923), and Midjourney under resize 0.25× (0.0888), each relative to its clean result. Augmentation did not improve every setting: for example, on ADM under JPEG 50, the augmented mean was 0.5150, below the clean-trained probe's 0.5402. Full per-run prediction CSVs are in `results/preds/`; per-run metrics and the intermediate summary are kept in the ignored `results/tmp/` directory. Report-ready figures: [AUROC](./clip_robustness_auroc.png) and [accuracy](./clip_robustness_accuracy.png).

## Augmentation effect

In the shared robustness summary and plot, CLIP augmentation gain uses only the matched seed-0 pair because seed 0 is the only clean-trained run.

The augmentation effect is generator- and corruption-dependent. On clean test images, augmented training raised mean AUROC over its three seeds relative to the seed-0 clean probe by 0.0126 on ADM, 0.0944 on BigGAN, and 0.0049 on Midjourney. Under test corruptions it helped some settings (e.g., BigGAN blur σ=1: 0.6309 vs. 0.5593) and hurt others (e.g., ADM JPEG 50: 0.5150 vs. 0.5402). The clean-trained result is a single deterministic probe, so these differences are descriptive and not a matched multi-seed significance test.

## Seed variance

Augmented-probe seed variation is reported as mean ± sample standard deviation in the table above for every generator and corruption. The clean baseline remains seed 0: logistic regression on fixed features is deterministic for this setup, so repeating it across seeds would not provide independent runs.

## Inference latency

On MPS, single-image CLIP-plus-probe latency over 100 measured runs after 10 warmups was **182.50 ms median**, **178.22 ms mean**, and **236.33 ms at the 95th percentile**. Model loading and disk I/O were excluded.
