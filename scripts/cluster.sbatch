#!/bin/bash
# One cluster entry point: sbatch --account=dl_jobs scripts/cluster.sbatch train|evaluate|analyze [options]
#SBATCH --job-name=sssp
#SBATCH --time=01:30:00
#SBATCH --gpus=5060ti:1
#SBATCH --cpus-per-task=3
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
task="${1:-train}"
if [[ $# -gt 0 ]]; then shift; fi
case "$task" in
    -h|--help|help)
        cat <<'HELP'
From the repository root, after mkdir -p logs:
  sbatch --account=dl_jobs scripts/cluster.sbatch train [train_fprm.py options]
  sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch evaluate [evaluate_fprm.py options]
  sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch analyze [analyze_errors.py options]

Defaults: 5,000 training graphs; 1,000 per evaluation split; 16 steps; plateau LR.
Evaluation/analysis use models/fprm_sssp/best.pt and the validation split.
Override TEAM_DIR, DATA_DIR, OUT_DIR, CHECKPOINT, TRAIN_GRAPHS, EVAL_GRAPHS,
DATA_SEED, CUDA_MODULE or PYTHON through environment variables.
HELP
        exit 0 ;;
    train|evaluate|analyze) ;;
    *) echo "Unknown task: $task. Use train, evaluate, analyze or --help." >&2; exit 2 ;;
esac

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
: "${SLURM_JOB_ID:?This script must run inside a Slurm job}"
job_started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
job_started_seconds=$SECONDS
job_name="${SLURM_JOB_NAME:-sssp}"
report_timing() {
    job_exit_code=$?
    printf 'job_id=%s task=%s start_utc=%s end_utc=%s elapsed_seconds=%s exit_code=%s\n' \
        "$SLURM_JOB_ID" "$task" "$job_started_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$((SECONDS - job_started_seconds))" "$job_exit_code" \
        | tee "logs/${job_name}-${SLURM_JOB_ID}.timing"
    exit "$job_exit_code"
}
trap report_timing EXIT

. "${MODULE_INIT:-/etc/profile.d/modules.sh}"
module add "${CUDA_MODULE:-cuda/13.0}"
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
TEAM_DIR="${TEAM_DIR:-/work/courses/dl/team-24}"
TRAIN_GRAPHS="${TRAIN_GRAPHS:-5000}"
EVAL_GRAPHS="${EVAL_GRAPHS:-1000}"
DATA_SEED="${DATA_SEED:-0}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/datasets/er_${TRAIN_GRAPHS}_eval${EVAL_GRAPHS}_8-16_seed${DATA_SEED}}"
OUT_DIR="${OUT_DIR:-$TEAM_DIR/runs/$USER/${task}_${SLURM_JOB_ID}}"
CHECKPOINT="${CHECKPOINT:-$PWD/models/fprm_sssp/best.pt}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "job_id=$SLURM_JOB_ID task=$task data=$DATA_DIR out=$OUT_DIR"
nvidia-smi
"$PYTHON" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'

case "$task" in
    train)
        for count in "$TRAIN_GRAPHS" "$EVAL_GRAPHS"; do
            if [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then
                echo "TRAIN_GRAPHS and EVAL_GRAPHS must be positive integers." >&2
                exit 1
            fi
        done
        if [[ ! -e "$DATA_DIR" ]]; then
            "$PYTHON" -u scripts/make_dataset.py --num "$TRAIN_GRAPHS" --num-eval "$EVAL_GRAPHS" \
                --n-min 8 --n-max 16 --ood-n-min 20 --ood-n-max 24 --seed "$DATA_SEED" --out "$DATA_DIR"
        fi
        # Refuse incomplete or mismatched data; shared datasets are never overwritten.
        "$PYTHON" - "$DATA_DIR" "$TRAIN_GRAPHS" "$EVAL_GRAPHS" "$DATA_SEED" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
expected = dict(num=int(sys.argv[2]), num_eval=int(sys.argv[3]), seed=int(sys.argv[4]),
                n_min=8, n_max=16, ood_n_min=20, ood_n_max=24,
                family="er", undirected=False, p=[0.1, 0.2, 0.3])
for name in ("config.json", "train.pt", "val.pt", "test.pt", "test_ood.pt"):
    if not (directory / name).is_file():
        sys.exit(f"Missing {directory / name}; select a complete dataset or a new DATA_DIR.")
config = json.loads((directory / "config.json").read_text())
for key, value in expected.items():
    if config.get(key) != value:
        sys.exit(f"Dataset mismatch: {key}={config.get(key)!r}, expected {value!r}. Select a new DATA_DIR.")
print(f"dataset verified: train={expected['num']} eval={expected['num_eval']} per split", flush=True)
PY
        "$PYTHON" -u scripts/train_fprm.py --data "$DATA_DIR" --out "$OUT_DIR" --device cuda \
            --epochs 10 --batch-size 8 --dim 32 --pair-dim 8 --num-heads 4 --num-layers 1 \
            --max-iter 16 --eval-max-iter 16 --n-backwards 2 --seed 0 --lr 0.001 \
            --lr-scheduler plateau --lr-factor 0.5 --lr-patience 1 --min-lr 1e-5 "$@"
        ;;
    evaluate)
        "$PYTHON" -u scripts/evaluate_fprm.py --device cuda --data "$DATA_DIR" \
            --checkpoint "$CHECKPOINT" --out "$OUT_DIR/evaluation.json" \
            --split val --max-iters 16 32 64 --batch-size 8 "$@"
        ;;
    analyze)
        "$PYTHON" -u scripts/analyze_errors.py --device cuda --data "$DATA_DIR" \
            --checkpoint "$CHECKPOINT" --out "$OUT_DIR" --split val --max-iter 16 --batch-size 8 "$@"
        ;;
esac
