# Shortcut baseline

Classifiers that see only file metadata (format, JPEG quality, dimensions, file size), never pixels. Trained on SD v1.4 train, threshold chosen on val, single deterministic run (seed 0).

- **raw_all**: original files, all metadata.
- **raw_no_format**: original files, dimensions and file size only (format and JPEG quality hidden).
- **processed**: our preprocessed files (224x224, JPEG quality 95), all metadata.

## AUROC

|                             |   val (SD v1.4) |   ADM |   BigGAN |   Midjourney |
|:----------------------------|----------------:|------:|---------:|-------------:|
| ('processed', 'logreg')     |           0.565 | 0.318 |    0.174 |        0.27  |
| ('processed', 'tree')       |           0.566 | 0.339 |    0.2   |        0.295 |
| ('raw_all', 'logreg')       |           1     | 1     |    1     |        1     |
| ('raw_all', 'tree')         |           1     | 1     |    1     |        1     |
| ('raw_no_format', 'logreg') |           0.999 | 0.947 |    0.716 |        0.994 |
| ('raw_no_format', 'tree')   |           0.998 | 0.504 |    0.504 |        0.014 |

## Accuracy

|                             |   val (SD v1.4) |   ADM |   BigGAN |   Midjourney |
|:----------------------------|----------------:|------:|---------:|-------------:|
| ('processed', 'logreg')     |           0.564 | 0.369 |    0.281 |        0.332 |
| ('processed', 'tree')       |           0.56  | 0.37  |    0.283 |        0.332 |
| ('raw_all', 'logreg')       |           1     | 0.836 |    0.501 |        0.998 |
| ('raw_all', 'tree')         |           1     | 1     |    1     |        1     |
| ('raw_no_format', 'logreg') |           0.988 | 0.806 |    0.493 |        0.966 |
| ('raw_no_format', 'tree')   |           0.996 | 0.499 |    0.498 |        0.5   |

## Fpr@95tpr

|                             |   val (SD v1.4) |   ADM |   BigGAN |   Midjourney |
|:----------------------------|----------------:|------:|---------:|-------------:|
| ('processed', 'logreg')     |           0.896 | 0.986 |    0.994 |        0.996 |
| ('processed', 'tree')       |           0.917 | 0.994 |    0.994 |        0.993 |
| ('raw_all', 'logreg')       |           0     | 0     |    0     |        0     |
| ('raw_all', 'tree')         |           0     | 0     |    0     |        0     |
| ('raw_no_format', 'logreg') |           0.001 | 0.32  |    0.702 |        0.017 |
| ('raw_no_format', 'tree')   |           0     | 0.98  |    0.972 |        1     |

## Processed-file metadata by class

Only file size varies after preprocessing; any remaining signal comes from it.

|                                     |   fake |   real |
|:------------------------------------|-------:|-------:|
| ('test', 'ADM')                     |  3.188 |  3.989 |
| ('test', 'BigGAN')                  |  2.698 |  3.927 |
| ('test', 'Midjourney')              |  3.112 |  3.957 |
| ('train', 'stable_diffusion_v_1_4') |  4.145 |  3.863 |
| ('val', 'stable_diffusion_v_1_4')   |  4.157 |  3.85  |

## Decision tree: raw_all

```
|--- raw_is_jpeg <= 0.50
|   |--- class: 1
|--- raw_is_jpeg >  0.50
|   |--- class: 0
```

## Decision tree: raw_no_format

```
|--- raw_log_bytes <= 12.52
|   |--- raw_log_bytes <= 12.44
|   |   |--- raw_log_bytes <= 12.37
|   |   |   |--- class: 0
|   |   |--- raw_log_bytes >  12.37
|   |   |   |--- class: 0
|   |--- raw_log_bytes >  12.44
|   |   |--- raw_aspect <= 1.00
|   |   |   |--- class: 1
|   |   |--- raw_aspect >  1.00
|   |   |   |--- class: 0
|--- raw_log_bytes >  12.52
|   |--- raw_log_width <= 6.25
|   |   |--- raw_log_width <= 6.23
|   |   |   |--- class: 0
|   |   |--- raw_log_width >  6.23
|   |   |   |--- class: 1
|   |--- raw_log_width >  6.25
|   |   |--- class: 0
```

## Decision tree: processed

```
|--- proc_log_bytes <= 10.09
|   |--- proc_bits_per_pixel <= 2.30
|   |   |--- proc_bits_per_pixel <= 2.26
|   |   |   |--- class: 0
|   |   |--- proc_bits_per_pixel >  2.26
|   |   |   |--- class: 0
|   |--- proc_bits_per_pixel >  2.30
|   |   |--- proc_log_bytes <= 9.89
|   |   |   |--- class: 0
|   |   |--- proc_log_bytes >  9.89
|   |   |   |--- class: 0
|--- proc_log_bytes >  10.09
|   |--- proc_log_bytes <= 10.64
|   |   |--- proc_log_bytes <= 10.63
|   |   |   |--- class: 1
|   |   |--- proc_log_bytes >  10.63
|   |   |   |--- class: 0
|   |--- proc_log_bytes >  10.64
|   |   |--- proc_bits_per_pixel <= 7.13
|   |   |   |--- class: 1
|   |   |--- proc_bits_per_pixel >  7.13
|   |   |   |--- class: 1
```
