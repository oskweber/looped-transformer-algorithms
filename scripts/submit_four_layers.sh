#!/usr/bin/env bash
# Four-head / four-layer ReLU runs; only seed varies between submitted jobs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:---dry-run}"
case "$mode" in
    --dry-run|--submit) if [[ $# -gt 0 ]]; then shift; fi ;;
    -h|--help)
        echo 'Usage: bash scripts/submit_four_layers.sh [--dry-run|--submit] [SEED ...]'
        echo 'Default: seed 2. Use --submit 0 1 for two serial runs.'
        echo '4 heads, 4 layers, ReLU, widths 32/8; original Deep training recipe.'
        echo 'Overrides: TEAM_DIR, DATA_DIR, OUT_DIR (single seed only), SLURM_ACCOUNT, TRAIN_TIME.'
        exit 0 ;;
    *) echo "Expected --dry-run, --submit or --help." >&2; exit 2 ;;
esac
seeds=("$@")
if [[ ${#seeds[@]} -eq 0 ]]; then seeds=(2); fi
seen=":"
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
    case "$seen" in *":$seed:"*) echo "Duplicate seed: $seed" >&2; exit 2 ;; esac
    seen="${seen}${seed}:"
done
requested_out_dir="${OUT_DIR:-}"
if [[ ${#seeds[@]} -gt 1 && -n "$requested_out_dir" ]]; then
    echo 'OUT_DIR is for single-seed submission only; unset it for multiple runs.' >&2
    exit 2
fi
export TEAM_DIR="${TEAM_DIR:-/work/courses/dl/team-24}"
export DATA_DIR="${DATA_DIR:-$TEAM_DIR/datasets/er_5000_eval1000_8-16_seed0}"
export TRAIN_GRAPHS=5000 EVAL_GRAPHS=1000 DATA_SEED=0
stamp=$(date +%Y%m%d_%H%M%S)
previous_job=""
if [[ "$mode" == --submit ]]; then
    command -v sbatch >/dev/null || { echo "sbatch unavailable; submit on the cluster." >&2; exit 1; }
    mkdir -p logs
fi
for seed in "${seeds[@]}"; do
    export OUT_DIR="${requested_out_dir:-$TEAM_DIR/runs/$USER/deep_4layers_relu_seed${seed}_${stamp}}"
    command_args=(sbatch --parsable --export=ALL
        "--account=${SLURM_ACCOUNT:-dl_jobs}" "--time=${TRAIN_TIME:-05:00:00}"
        "--job-name=deep-4layers-s${seed}")
    if [[ -n "$previous_job" ]]; then command_args+=("--dependency=afterany:$previous_job"); fi
    command_args+=(scripts/cluster.sbatch train
        --dim 32 --pair-dim 8 --num-layers 4 --num-heads 4 --seed "$seed"
        --ff-activation relu
        --epochs 20 --batch-size 8 --max-iter 16 --eval-max-iter 16 --n-backwards 2
        --lr 0.001 --min-lr 1e-5 --lr-scheduler cosine --warmup-frac 0.1
        --ema 0.999 --fresh-train --graphs-per-epoch 5000
        --train-n-min 8 --train-n-max 24 --iter-jitter 6 --loss stablemax)
    printf 'OUT_DIR=%q ' "$OUT_DIR"
    printf '%q ' "${command_args[@]}"
    printf '\n'
    if [[ "$mode" == --submit ]]; then
        if [[ -e "$OUT_DIR" ]]; then echo "OUT_DIR already exists; select a new directory." >&2; exit 1; fi
        mkdir -p "$(dirname "$OUT_DIR")"
        mkdir "$OUT_DIR"
        submitted=$("${command_args[@]}")
        previous_job="${submitted%%;*}"
        echo "Submitted job $submitted; seed=$seed; results: $OUT_DIR"
    else
        previous_job=PREVIOUS_JOB_ID
    fi
done
if [[ "$mode" == --dry-run ]]; then echo 'Preview only. Use --submit on the cluster to start these runs.'; fi
