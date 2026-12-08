#!/usr/bin/env bash
# Submit the fixed-depth attention-head comparison through cluster.sbatch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mode="${1:---dry-run}"
case "$mode" in
    --dry-run|--submit) shift "$(( $# > 0 ? 1 : 0 ))" ;;
    -h|--help)
        cat <<'HELP'
Usage: bash scripts/submit_head_sweep.sh [--dry-run|--submit] [SEED ...]

Default: print commands for heads 1/2/8, each with seeds 0/1/2 (nine jobs).
Use --submit on the ETH cluster to submit them serially, one GPU per job.
Pass e.g. --submit 2 for just the three seed-2 runs.
Overrides: TEAM_DIR, DATA_DIR, SWEEP_DIR (new experiment directory),
           SLURM_ACCOUNT (dl_jobs), TRAIN_TIME (03:00:00).
Run from an unchanged checkout shared with the compute nodes.
HELP
        exit 0 ;;
    *) echo "Expected --dry-run, --submit or --help." >&2; exit 2 ;;
esac
seeds=("$@")
if [[ ${#seeds[@]} -eq 0 ]]; then seeds=(0 1 2); fi
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done

TEAM_DIR="${TEAM_DIR:-/work/courses/dl/team-24}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/datasets/er_5000_eval1000_8-16_seed0}"
SWEEP_DIR="${SWEEP_DIR:-$TEAM_DIR/runs/$USER/head_sweep_$(date +%Y%m%d_%H%M%S)}"
export DATA_DIR TRAIN_GRAPHS=5000 EVAL_GRAPHS=1000 DATA_SEED=0
export TEAM_DIR
previous_job=""
if [[ "$mode" == --submit ]]; then
    command -v sbatch >/dev/null || { echo "sbatch unavailable; submit on the cluster." >&2; exit 1; }
    mkdir -p logs
    # Reserve a fresh root to avoid mixing or overwriting experiments.
    mkdir -p "$(dirname "$SWEEP_DIR")"
    mkdir "$SWEEP_DIR"
fi
printf 'Sweep: %s\nDataset: %s\n' "$SWEEP_DIR" "$DATA_DIR"
for heads in 1 2 8; do
    for seed in "${seeds[@]}"; do
        export OUT_DIR="$SWEEP_DIR/heads${heads}_seed${seed}"
        command_args=(sbatch --parsable --export=ALL
            "--account=${SLURM_ACCOUNT:-dl_jobs}" "--time=${TRAIN_TIME:-03:00:00}"
            "--job-name=heads${heads}_s${seed}")
        # Serial execution also prevents simultaneous first-time dataset creation.
        if [[ -n "$previous_job" ]]; then
            command_args+=("--dependency=afterany:$previous_job")
        fi
        command_args+=(scripts/cluster.sbatch train
            --dim 32 --pair-dim 8 --num-layers 2 --num-heads "$heads" --seed "$seed"
            --epochs 20 --batch-size 8 --max-iter 16 --eval-max-iter 16 --n-backwards 2
            --lr 0.001 --min-lr 1e-5 --lr-scheduler cosine --warmup-frac 0.1
            --ema 0.999 --fresh-train --graphs-per-epoch 5000
            --train-n-min 8 --train-n-max 24 --iter-jitter 6 --loss stablemax)
        printf 'OUT_DIR=%q ' "$OUT_DIR"
        printf '%q ' "${command_args[@]}"
        printf '\n'
        if [[ "$mode" == --submit ]]; then
            submitted=$("${command_args[@]}")
            previous_job="${submitted%%;*}"
            printf '%s\t%s\t%s\n' "$previous_job" "$heads" "$seed" >> "$SWEEP_DIR/jobs.tsv"
            printf 'Submitted job %s\n' "$previous_job"
        else
            previous_job=PREVIOUS_JOB_ID
        fi
    done
done
if [[ "$mode" == --dry-run ]]; then
    echo "Preview only. Use --submit on the cluster to start these jobs."
fi
