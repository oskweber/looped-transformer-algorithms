#!/usr/bin/env bash
# Small single-device training run. Run with: bash scripts/train_local.sh [training options]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-datasets/local_small}"
OUT_DIR="${OUT_DIR:-checkpoints/local_$(date +%Y%m%d_%H%M%S)}"
DEVICE="${DEVICE:-cuda}"

# Reuse existing data, but never silently replace an incomplete dataset.
dataset_started=$SECONDS
if [[ ! -e "$DATA_DIR" ]]; then
    "$PYTHON" -u scripts/make_dataset.py --num 512 --num-eval 64 \
        --n-min 8 --n-max 16 --ood-n-min 20 --ood-n-max 24 \
        --seed 0 --out "$DATA_DIR"
fi
for split in train val test test_ood; do
    if [[ ! -f "$DATA_DIR/$split.pt" ]]; then
        echo "Missing $DATA_DIR/$split.pt. Choose a complete dataset or a new DATA_DIR." >&2
        exit 1
    fi
done
echo "dataset_ready_seconds=$((SECONDS - dataset_started)) data=$DATA_DIR"
echo "watch live: $PYTHON scripts/dashboard.py $(dirname "$OUT_DIR")  ->  http://127.0.0.1:8050"

exec "$PYTHON" -u scripts/train_fprm.py \
    --data "$DATA_DIR" --out "$OUT_DIR" --device "$DEVICE" \
    --epochs 5 --batch-size 8 --dim 32 --pair-dim 8 --num-heads 4 \
    --num-layers 1 --max-iter 8 --n-backwards 2 --seed 0 "$@"
