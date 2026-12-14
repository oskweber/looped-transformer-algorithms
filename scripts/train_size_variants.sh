#!/usr/bin/env bash
# Train model-size variants with the improved recipe (see docs/training.md#model-size-variants).
#
#   bash scripts/train_size_variants.sh [VARIANT ...] [-- extra train_fprm.py options]
#
# Variants (node width / pair width / RT layers / heads):
#   base       32 / 8 / 1 / 4   (the published model's architecture)
#   wide       64 / 8 / 1 / 4
#   deep       32 / 8 / 2 / 4
#   wide-deep  64 / 8 / 2 / 4
#   deep-1h    32 / 8 / 2 / 1   (deep with a single attention head)
#   wide-1h    64 / 8 / 1 / 1   (wide with a single attention head)
# With no variant names, the four 4-head variants run one after another. Every run uses the recipe of
# the improved recipe (models/size_variants/base/seed2): 20 epochs, cosine LR with warmup, EMA 0.999, fresh 8-24 vertex
# graphs each epoch, 16 loop iterations with jitter 6 (10-22 per batch).
# Environment: DATA_DIR, OUT_ROOT (runs go to $OUT_ROOT/<variant>/seed<SEED>), SEED,
# DEVICE, PYTHON. The dataset must exist (scripts/cluster.sbatch or make_dataset.py).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-datasets/er_5000_eval1000_8-16_seed0}"
OUT_ROOT="${OUT_ROOT:-checkpoints/size_variants}"
SEED="${SEED:-2}"
DEVICE="${DEVICE:-cuda}"

variant_flags() {
    case "$1" in
        base)      echo "--dim 32 --pair-dim 8 --num-layers 1 --num-heads 4" ;;
        wide)      echo "--dim 64 --pair-dim 8 --num-layers 1 --num-heads 4" ;;
        deep)      echo "--dim 32 --pair-dim 8 --num-layers 2 --num-heads 4" ;;
        wide-deep) echo "--dim 64 --pair-dim 8 --num-layers 2 --num-heads 4" ;;
        deep-1h)   echo "--dim 32 --pair-dim 8 --num-layers 2 --num-heads 1" ;;
        wide-1h)   echo "--dim 64 --pair-dim 8 --num-layers 1 --num-heads 1" ;;
        *) echo "unknown variant '$1' (base, wide, deep, wide-deep, deep-1h, wide-1h)" >&2; return 1 ;;
    esac
}

variants=()
while [[ $# -gt 0 && "$1" != "--" ]]; do variants+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
[[ ${#variants[@]} -eq 0 ]] && variants=(base wide deep wide-deep)
for variant in "${variants[@]}"; do variant_flags "$variant" > /dev/null; done

for variant in "${variants[@]}"; do
    # shellcheck disable=SC2046  # the flags are meant to split into words
    "$PYTHON" -u scripts/train_fprm.py --data "$DATA_DIR" --out "$OUT_ROOT/$variant/seed$SEED" \
        --device "$DEVICE" --seed "$SEED" $(variant_flags "$variant") \
        --epochs 20 --batch-size 8 --max-iter 16 --eval-max-iter 16 --n-backwards 2 \
        --lr 0.001 --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-max 24 --iter-jitter 6 \
        "$@"
done
