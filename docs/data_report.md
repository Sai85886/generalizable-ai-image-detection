# Data report

Seed 682; images resized (shorter side) and center-cropped to 224x224, re-encoded as JPEG quality 95. Near-duplicates: perceptual hash within 4 bits, or identical bytes, of an image already in an earlier split.

## Class balance

|                                     |   real |   fake |
|:------------------------------------|-------:|-------:|
| ('test', 'ADM')                     |   2000 |   2000 |
| ('test', 'BigGAN')                  |   2000 |   2000 |
| ('test', 'Midjourney')              |   2000 |   2000 |
| ('train', 'stable_diffusion_v_1_4') |  10000 |  10000 |
| ('val', 'stable_diffusion_v_1_4')   |   1000 |   1000 |

## Raw images by split, generator and class

Real images should look alike across generators; differences between real and fake here are the shortcuts that preprocessing removes.

|                                             |     n | formats   |   median_width |   median_height |   median_kb |
|:--------------------------------------------|------:|:----------|---------------:|----------------:|------------:|
| ('test', 'ADM', 'fake')                     |  2000 | PNG 100%  |            256 |             256 |       118   |
| ('test', 'ADM', 'real')                     |  2000 | JPEG 100% |            500 |             375 |       125   |
| ('test', 'BigGAN', 'fake')                  |  2000 | PNG 100%  |            128 |             128 |        29.1 |
| ('test', 'BigGAN', 'real')                  |  2000 | JPEG 100% |            500 |             375 |       124   |
| ('test', 'Midjourney', 'fake')              |  2000 | PNG 100%  |           1024 |            1024 |      1210.9 |
| ('test', 'Midjourney', 'real')              |  2000 | JPEG 100% |            500 |             376 |       125.5 |
| ('train', 'stable_diffusion_v_1_4', 'fake') | 10000 | PNG 100%  |            512 |             512 |       450.8 |
| ('train', 'stable_diffusion_v_1_4', 'real') | 10000 | JPEG 100% |            500 |             375 |       104.6 |
| ('val', 'stable_diffusion_v_1_4', 'fake')   |  1000 | PNG 100%  |            512 |             512 |       454.3 |
| ('val', 'stable_diffusion_v_1_4', 'real')   |  1000 | JPEG 100% |            500 |             375 |       107   |

## Cleaning

- decode errors: 0
- near dups dropped test: 1
