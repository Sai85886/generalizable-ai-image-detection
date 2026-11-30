#!/usr/bin/env bash
# Evaluate every trained checkpoint of a model on each corruption (val + held-out generators).
# Skips (setting, seed, corruption) combinations whose prediction file already exists.
# Usage:
#   MODEL=vit_tiny caffeinate -i bash scripts/run_robustness.sh
#   MODEL=resnet18 CORRUPTIONS="jpeg_75 blur_2" bash scripts/run_robustness.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MODEL="${MODEL:-resnet18}"
CORRUPTIONS="${CORRUPTIONS:-jpeg_95 jpeg_75 jpeg_50 jpeg_30 blur_1 blur_2 blur_3 resize_0.5 resize_0.25}"

mkdir -p logs results/preds
shopt -s nullglob
ckpts=(checkpoints/"${MODEL}"_*_seed*_best.pt)
if (( ${#ckpts[@]} == 0 )); then
  echo "No checkpoints/${MODEL}_*_best.pt found" >&2
  exit 1
fi

for ckpt in "${ckpts[@]}"; do
  stem="$(basename "$ckpt" _best.pt)"          # e.g. vit_tiny_aug_seed1
  seed="${stem##*_seed}"
  setting="${stem#"${MODEL}"_}"; setting="${setting%_seed*}"
  for corruption in $CORRUPTIONS; do
    out="results/preds/${MODEL}_${setting}_${corruption//./p}_seed${seed}.csv"
    if [[ -f "$out" ]]; then
      echo "skip $out"
      continue
    fi
    echo "===== $(date)  $stem  corruption=$corruption ====="
    "$PYTHON" -m src.train --model "$MODEL" --setting "$setting" --seed "$seed" \
      --eval-only --checkpoint "$ckpt" --corruption "$corruption" --no-wandb \
      2>&1 | tee "logs/${stem}_${corruption}.log"
  done
done
echo "===== $(date)  robustness evals finished ====="
