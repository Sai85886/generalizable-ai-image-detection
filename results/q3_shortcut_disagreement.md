# Q3 · Shortcut vs pixel-model disagreement

Processed-file metadata shortcut (logreg) vs CLIP / ViT-Tiny / ResNet-18 on clean images.
Thresholds maximize clean SD validation accuracy (shared project rule).

## Summary rates (fraction of images)

| Model | Generator | Agree | Both correct | Model only | Shortcut only | Both wrong | Model acc | Shortcut acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP | stable_diffusion_v_1_4 | 0.547 | 0.529 | 0.417 | 0.035 | 0.018 | 0.947 | 0.564 |
| CLIP | ADM | 0.477 | 0.234 | 0.388 | 0.135 | 0.243 | 0.622 | 0.369 |
| CLIP | BigGAN | 0.636 | 0.211 | 0.293 | 0.070 | 0.426 | 0.504 | 0.281 |
| CLIP | Midjourney | 0.363 | 0.261 | 0.565 | 0.072 | 0.103 | 0.825 | 0.333 |
| ViT-Tiny | stable_diffusion_v_1_4 | 0.559 | 0.545 | 0.422 | 0.018 | 0.013 | 0.968 | 0.564 |
| ViT-Tiny | ADM | 0.574 | 0.218 | 0.275 | 0.151 | 0.356 | 0.492 | 0.369 |
| ViT-Tiny | BigGAN | 0.671 | 0.225 | 0.273 | 0.056 | 0.447 | 0.497 | 0.281 |
| ViT-Tiny | Midjourney | 0.585 | 0.252 | 0.334 | 0.081 | 0.334 | 0.586 | 0.333 |
| ResNet-18 | stable_diffusion_v_1_4 | 0.561 | 0.541 | 0.416 | 0.023 | 0.020 | 0.957 | 0.564 |
| ResNet-18 | ADM | 0.578 | 0.223 | 0.276 | 0.146 | 0.355 | 0.499 | 0.369 |
| ResNet-18 | BigGAN | 0.684 | 0.224 | 0.259 | 0.057 | 0.460 | 0.482 | 0.281 |
| ResNet-18 | Midjourney | 0.591 | 0.263 | 0.339 | 0.070 | 0.328 | 0.602 | 0.333 |

## Takeaways

- Mean held-out agreement with the processed shortcut: **0.573** (models often disagree with metadata).
- Mean held-out fraction where the **pixel model is right and the shortcut is wrong**: **0.333** — the useful signal beyond metadata.
- Mean held-out fraction where the **shortcut is right and the pixel model is wrong**: **0.093** — residual size cues the pixel model misses or ignores.
- CLIP’s held-out model-only-correct rate (0.415) is higher than ViT (0.294) and ResNet (0.291), consistent with better transfer after preprocessing removed the raw-file oracle.

Tables: `results/q3_shortcut_disagreement.csv`, example cases: `results/q3_shortcut_disagreement_cases.csv`.

