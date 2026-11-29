#!/usr/bin/env bash
# Queue training seeds (clean and/or aug) overnight on Mac. Defaults to ResNet-18.
# Usage:
#   caffeinate -i bash scripts/run_resnet_seeds.sh
#   SEEDS="0 1 2" SETTINGS="clean aug" bash scripts/run_resnet_seeds.sh
#   MODEL=vit_tiny SEEDS="1 2" bash scripts/run_resnet_seeds.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MODEL="${MODEL:-resnet18}"
SEEDS="${SEEDS:-0 1 2}"
SETTINGS="${SETTINGS:-clean}"
EXTRA_ARGS="${EXTRA_ARGS:---no-wandb}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing venv python at $PYTHON" >&2
  exit 1
fi
if [[ ! -d data/processed ]]; then
  echo "Missing data/processed — unzip genimage_processed.zip into data/" >&2
  exit 1
fi

mkdir -p logs checkpoints results/preds
for setting in $SETTINGS; do
  for seed in $SEEDS; do
    echo "===== $(date)  model=$MODEL setting=$setting seed=$seed ====="
    "$PYTHON" -m src.train \
      --model "$MODEL" \
      --setting "$setting" \
      --seed "$seed" \
      --resume-auto \
      $EXTRA_ARGS \
      2>&1 | tee "logs/${MODEL}_${setting}_seed${seed}.log"
  done
done
echo "===== $(date)  all runs finished ====="
