#!/bin/bash
# Submit from the repository root with --account=YOUR_COURSE_TAG.
#SBATCH --job-name=sssp
#SBATCH --time=01:00:00
#SBATCH --gpus=5060ti:1
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
. /etc/profile.d/modules.sh
module add "${CUDA_MODULE:-cuda/13.0}"
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"

export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
export DATA_DIR="${DATA_DIR:-$PWD/datasets/local_small}"
export OUT_DIR="${OUT_DIR:-$PWD/checkpoints/$USER/job_${SLURM_JOB_ID}}"
export DEVICE=cuda
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

nvidia-smi
"$PYTHON" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
exec bash scripts/train_local.sh "$@"
