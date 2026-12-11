#!/usr/bin/env bash
# One Deep seed-2 SwiGLU run; only node_ff/pair_ff differ from the ReLU recipe.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:---dry-run}"
if [[ $# -gt 1 ]]; then echo "Usage: bash scripts/submit_swiglu.sh [--dry-run|--submit]" >&2; exit 2; fi
case "$mode" in
    --dry-run|--submit) ;;
    -h|--help)
        echo 'Usage: bash scripts/submit_swiglu.sh [--dry-run|--submit]'
        echo 'One 4-head / 2-layer run, seed 2, with SwiGLU in node_ff and pair_ff.'
        echo 'Same hidden widths; 29,041 parameters instead of 24,529.'
        echo 'Overrides: TEAM_DIR, DATA_DIR, OUT_DIR, SLURM_ACCOUNT, TRAIN_TIME.'
        exit 0 ;;
    *) echo "Expected --dry-run, --submit or --help." >&2; exit 2 ;;
esac
export TEAM_DIR="${TEAM_DIR:-/work/courses/dl/team-24}"
export DATA_DIR="${DATA_DIR:-$TEAM_DIR/datasets/er_5000_eval1000_8-16_seed0}"
export OUT_DIR="${OUT_DIR:-$TEAM_DIR/runs/$USER/deep_swiglu_seed2_$(date +%Y%m%d_%H%M%S)}"
export TRAIN_GRAPHS=5000 EVAL_GRAPHS=1000 DATA_SEED=0
command_args=(sbatch --parsable --export=ALL
    "--account=${SLURM_ACCOUNT:-dl_jobs}" "--time=${TRAIN_TIME:-03:00:00}"
    --job-name=deep-swiglu scripts/cluster.sbatch train
    --dim 32 --pair-dim 8 --num-layers 2 --num-heads 4 --seed 2
    --ff-activation swiglu
    --epochs 20 --batch-size 8 --max-iter 16 --eval-max-iter 16 --n-backwards 2
    --lr 0.001 --min-lr 1e-5 --lr-scheduler cosine --warmup-frac 0.1
    --ema 0.999 --fresh-train --graphs-per-epoch 5000
    --train-n-min 8 --train-n-max 24 --iter-jitter 6 --loss stablemax)
printf 'OUT_DIR=%q ' "$OUT_DIR"
printf '%q ' "${command_args[@]}"
printf '\n'
if [[ "$mode" == --submit ]]; then
    command -v sbatch >/dev/null || { echo "sbatch unavailable; submit on the cluster." >&2; exit 1; }
    if [[ -e "$OUT_DIR" ]]; then echo "OUT_DIR already exists; select a new directory." >&2; exit 1; fi
    mkdir -p logs "$(dirname "$OUT_DIR")"
    mkdir "$OUT_DIR"
    submitted=$("${command_args[@]}")
    echo "Submitted job $submitted; results: $OUT_DIR"
else
    echo 'Preview only. Use --submit on the cluster to start this run.'
fi
