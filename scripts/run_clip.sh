#!/usr/bin/env bash
set -euo pipefail

python -m src.clip.smoke_test_clip_robustness --device auto --limit 100

if [[ "${RUN_FULL_CLIP_ROBUSTNESS:-no}" != "yes" ]]; then
  echo "Smoke test complete. Set RUN_FULL_CLIP_ROBUSTNESS=yes to request full temporary runs."
  exit 0
fi

if [[ "${CONFIRM_CORRUPTION_PARAMETERS:-no}" != "yes" ]]; then
  echo "Full runs are disabled until the group confirms the temporary corruption parameters."
  exit 2
fi

mkdir -p results/tmp/features results/tmp/checkpoints results/tmp/preds results/tmp/metrics

corruptions=(jpeg_95 jpeg_75 jpeg_50 jpeg_30 blur_1 blur_2 blur_3 resize_0.5 resize_0.25)
for corruption in "${corruptions[@]}"; do
  slug="${corruption//./p}"
  python -m src.clip.extract_clip_features \
    --split test --corrupt "$corruption" --seed 0 \
    --batch-size 16 \
    --out "results/tmp/features/clip_test_${slug}_seed0.npz" --overwrite
done

python -m src.clip.evaluate_clip_robustness \
  --clean-features features/clip_vitl14_clean.npz \
  --model checkpoints/clip_linear_probe_seed0.joblib \
  --model-name clean --seed 0 --corrupt none --output-dir results/tmp --overwrite
for corruption in "${corruptions[@]}"; do
  slug="${corruption//./p}"
  python -m src.clip.evaluate_clip_robustness \
    --clean-features features/clip_vitl14_clean.npz \
    --features "results/tmp/features/clip_test_${slug}_seed0.npz" \
    --model checkpoints/clip_linear_probe_seed0.joblib \
    --model-name clean --seed 0 --corrupt "$corruption" \
    --output-dir results/tmp --overwrite
done

for seed in 0 1 2; do
  python -m src.clip.extract_clip_features \
    --split train --corrupt random --clean-prob 0.5 --shuffle --seed "$seed" \
    --batch-size 16 \
    --out "results/tmp/features/clip_train_random_seed${seed}.npz" --overwrite
  python -m src.clip.train_augmented_clip_probe \
    --clean-features features/clip_vitl14_clean.npz \
    --augmented-features "results/tmp/features/clip_train_random_seed${seed}.npz" \
    --combine-clean --seed "$seed" \
    --out "results/tmp/checkpoints/clip_aug_probe_seed${seed}.joblib" --overwrite

  python -m src.clip.evaluate_clip_robustness \
    --clean-features features/clip_vitl14_clean.npz \
    --model "results/tmp/checkpoints/clip_aug_probe_seed${seed}.joblib" \
    --model-name augmented --seed "$seed" --corrupt none \
    --output-dir results/tmp --overwrite
  for corruption in "${corruptions[@]}"; do
    slug="${corruption//./p}"
    python -m src.clip.evaluate_clip_robustness \
      --clean-features features/clip_vitl14_clean.npz \
      --features "results/tmp/features/clip_test_${slug}_seed0.npz" \
      --model "results/tmp/checkpoints/clip_aug_probe_seed${seed}.joblib" \
      --model-name augmented --seed "$seed" --corrupt "$corruption" \
      --output-dir results/tmp --overwrite
  done
done

python -m src.clip.summarize_clip_robustness
python -m src.clip.plot_clip_robustness --metric auroc
python -m src.clip.plot_clip_robustness --metric accuracy
