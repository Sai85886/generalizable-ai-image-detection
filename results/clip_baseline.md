# CLIP baseline results

OpenAI-pretrained OpenCLIP `ViT-L-14-quickgelu`; frozen normalized image embeddings; logistic-regression probe trained on the frozen Stable Diffusion v1.4 train split (seed 0). The decision threshold was selected on Stable Diffusion v1.4 validation data by maximizing validation accuracy.

Validation-selected threshold: `0.482955`.

| generator              |    n |   auroc |   accuracy_at_val_threshold |   f1_at_val_threshold |   fpr_at_95tpr |   threshold |
|:-----------------------|-----:|--------:|----------------------------:|----------------------:|---------------:|------------:|
| stable_diffusion_v_1_4 | 2000 |  0.9880 |                      0.9460 |                0.9467 |         0.0620 |      0.4830 |
| ADM                    | 4000 |  0.7469 |                      0.6218 |                0.4686 |         0.7235 |      0.4830 |
| BigGAN                 | 4000 |  0.6482 |                      0.5040 |                0.1550 |         0.7710 |      0.4830 |
| Midjourney             | 4000 |  0.9215 |                      0.8253 |                0.8102 |         0.3720 |      0.4830 |

ROC curves: [clip_roc_seed0.png](./clip_roc_seed0.png).

These are single-seed results; do not report them as a mean or standard deviation across seeds.
