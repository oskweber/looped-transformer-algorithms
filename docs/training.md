# Training quickstart

Run all commands from the repository root. The existing entry points are
`scripts/make_dataset.py` and `scripts/train_fprm.py`; `scripts/train_local.sh`
combines them into a small single-GPU run. For ETH, see
[Student Cluster](#eth-student-cluster-group-of-four) below.

## 1. Install and check the device

Use Python 3.10+ and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")'
```

For an NVIDIA GPU, `CUDA` must print `True`. If it does not, install the appropriate
CUDA-enabled PyTorch build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
and check your NVIDIA driver. The launcher defaults to `cuda` and fails if CUDA is
unavailable. CUDA requires an NVIDIA GPU; on a Mac, use `DEVICE=cpu` for a pipeline check.
The Bash launcher works on Linux/macOS and through WSL on Windows.

## 2. Start a small run

```bash
bash scripts/train_local.sh
```

The launcher creates `datasets/local_small` on its first run and reuses it later:
512 training graphs with 8–16 vertices, 64 graphs per validation/test split,
and 64 OOD test graphs with 20–24 vertices. Graphs are directed, with edge
probabilities sampled from `{0.1, 0.2, 0.3}` and dataset seed 0.

It trains for 5 epochs, batch size 8, node dimension 32, pair dimension 8,
4 attention heads, 1 RT layer, at most 8 loop iterations, and 2 iterations per
gradient update. This is a pipeline/learning sanity check, not a tuned baseline;
runtime and GPU memory requirements depend on hardware.

Each run gets a timestamped folder under `checkpoints/`. Customize paths, device,
and training parameters like this (trailing flags override the small defaults):

```bash
OUT_DIR=checkpoints/local_trial bash scripts/train_local.sh --epochs 10 --lr 0.0005
DEVICE=cpu OUT_DIR=checkpoints/cpu_check bash scripts/train_local.sh --epochs 1
```

Use `PYTHON=.venv/bin/python` if the virtual environment is not activated.
Use a fresh output directory for each new run. To change the dataset, generate
it explicitly, then select it with `DATA_DIR`:

```bash
python scripts/make_dataset.py --num 2000 --num-eval 200 \
    --n-min 8 --n-max 24 --ood-n-min 32 --ood-n-max 40 \
    --seed 1 --out datasets/local_medium
DATA_DIR=datasets/local_medium OUT_DIR=checkpoints/medium bash scripts/train_local.sh
```

The generator overwrites files in its output directory; choose a new dataset
directory when changing generation parameters. Keep the same dataset across
training comparisons. The launcher rejects incomplete existing datasets.

## 3. Monitor and resume

Progress prints after every epoch, followed by test and OOD test metrics after
training. For a persistent console log in Bash:

```bash
set -o pipefail
OUT_DIR=checkpoints/logged bash scripts/train_local.sh 2>&1 | tee local_training.log
```

Run artifacts:

- `last.pt`: model, optimizer, configuration, completed epoch, arguments and RNG state;
  saved after each epoch via an atomic file replacement.
- `run.json`: effective arguments, model configuration and PyTorch version.
- `metrics.jsonl`: appended epoch losses, validation metrics, and final test metrics.

### Where the model weights are stored

Weights are saved automatically **after every completed epoch**, inside
`last.pt` under the `model` key. There is no separate weights file to manage.

| Launch method | Default checkpoint location (relative to the repository) |
|---|---|
| Local launcher | `checkpoints/local_TIMESTAMP/last.pt` |
| Cluster batch script | `checkpoints/ETH_USERNAME/job_JOB_ID/last.pt` |
| Direct Python command | `checkpoints/fprm/last.pt` |

Set `OUT_DIR` for the launchers or `--out` for the Python command to choose a
different folder. `last.pt` is replaced after each epoch, so it contains the
latest completed epoch, rather than a history or the best validation epoch.
The folder is printed when training starts. `checkpoints/` is excluded from Git.

For the group, use a team storage location available to all four members and
a separate run subdirectory per experiment, as shown in the cluster examples.
Cluster storage is not a permanent archive. To keep a local copy, run this on
your laptop, replacing the username and absolute remote run path:

```bash
mkdir -p checkpoints/cluster_backup
scp -r YOUR_ETH_USERNAME@student-cluster.inf.ethz.ch:/absolute/path/to/run \
    checkpoints/cluster_backup/
```

Copy after the job finishes, or coordinate with its owner so the checkpoint is
not being replaced during transfer. To load the saved weights for inference:

```python
import torch
from sssp_model import FPRMConfig, GraphFPRM

checkpoint = torch.load("checkpoints/local_trial/last.pt", map_location="cpu", weights_only=False)
model = GraphFPRM(FPRMConfig(**checkpoint["config"]))
model.load_state_dict(checkpoint["model"])
model.eval()
```

### Metrics and resume

`pred_acc` measures predecessor accuracy over reachable vertices; `graph_acc`
requires every evaluated predecessor in a graph to be correct. `converged` is
latent-state convergence, not solution accuracy; `mean_steps` counts loop iterations.
Loss is averaged over training chunk updates.

Resume from the last completed epoch; an interrupted partial epoch is repeated:

```bash
python -u scripts/train_fprm.py --data datasets/local_small \
    --out checkpoints/local_trial --resume checkpoints/local_trial/last.pt \
    --epochs 15 --device cuda
```

`--epochs 15` means **15 total epochs**, not 15 additional epochs. Resume restores
saved architecture, batch size, learning rate, loss, seed, optimizer and RNG state;
new values for these training flags are ignored. Runtime flags `--data`, `--out`,
`--epochs`, `--device`, and `--eval-max-iter` remain configurable. Reuse the same
dataset. You may resume into a new empty output folder or the checkpoint's own run
folder. Exact numerical reproducibility across devices is not guaranteed. Older
checkpoints without RNG state can resume, but cannot restore the original RNG sequence.
Only load trusted `.pt` files (datasets and checkpoints use pickle-based loading).

## ETH Student Cluster (group of four)

### Access and team setup

Each member uses their own ETH login. Register/check your team in the
[Course Manager](https://student-cluster-courses.inf.ethz.ch), then connect:

```bash
ssh YOUR_ETH_USERNAME@student-cluster.inf.ethz.ch
courses  # course/project tag, remaining budget and job limits
space    # writable storage locations
```

Agree on the course/project tag and, if provided, a shared team directory from
`space`. Four members do not imply four simultaneous GPU jobs: check your team's
allocation and coordinate submissions. Keep checkpoints on network storage;
job-local `$TMPDIR` disappears after the job. See the
[cluster overview](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentCluster)
for access, team limits and storage policies.

### Prepare each member's environment

Use a personal checkout of the same Git revision on the cluster. From its root,
create a Linux environment (do not copy a laptop's `.venv`):

```bash
. /etc/profile.d/modules.sh
module add cuda/13.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

This example pairs CUDA 13.0 with a `cu130` PyTorch build, following
[ETH's CUDA/PyTorch instructions](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterCuda).
The batch script loads the same module. If your course supplies an environment,
adapt `PYTHON` and `CUDA_MODULE` instead. Run training and dataset generation in
scheduled jobs; login nodes are for setup and submission.

### Submit, monitor and resume

From the repository root on the login node, replace the tag below:

```bash
mkdir -p logs
sbatch --account=YOUR_COURSE_TAG --time=01:00:00 scripts/train_cluster.sbatch
```

This requests one RTX 5060 Ti and runs the same small configuration as the local
launcher. The first job creates the dataset; subsequent jobs reuse it. GPU types
and availability can change; check [ETH's job instructions](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterRunningJobs).
The one-hour limit is an initial budget, not a runtime estimate. A submitted
batch job continues after you disconnect.

```bash
squeue -u "$USER"                   # your queued/running jobs
tail -f logs/sssp-JOB_ID.out         # replace JOB_ID with the submitted number
scancel JOB_ID                      # cancel your job if needed
```

Outputs default to `checkpoints/$USER/job_JOB_ID`; the log prints the checkpoint
path. Override paths via environment variables and training flags after the script:

```bash
DATA_DIR=/absolute/team/path/datasets/local_small \
OUT_DIR=/absolute/team/path/runs/member1_seed1 \
sbatch --account=YOUR_COURSE_TAG --time=01:00:00 \
    scripts/train_cluster.sbatch --seed 1 --epochs 10
```

Resume a completed epoch in another allocation using the same dataset and run path:

```bash
OUT_DIR=checkpoints/YOUR_ETH_USERNAME/job_PREVIOUS_JOB_ID \
sbatch --account=YOUR_COURSE_TAG --time=01:00:00 \
    scripts/train_cluster.sbatch \
    --resume checkpoints/YOUR_ETH_USERNAME/job_PREVIOUS_JOB_ID/last.pt --epochs 15
```

If you used a custom `DATA_DIR`, set it again for resume. A time limit can stop a
job mid-epoch; resume repeats that epoch. A checkpoint exists only after the first
epoch completes. See the local resume section for which parameters are restored.

### Coordinate the four members

- One member creates the shared dataset in a first job; wait for it to finish
  before other members use that `DATA_DIR`. Keep its splits and `config.json`
  unchanged for comparisons. If shared storage is unavailable, copy the complete
  dataset into each member's storage.
- Use separate checkouts/environments and a unique `OUT_DIR` per experiment.
  Never have two jobs write to or resume the same run simultaneously.
- Record owner, Git revision (`git rev-parse HEAD`), dataset path, changed flags,
  seed, job ID and result path in your experiment notes. Coordinate the run list
  and budget; for example, compare seeds 0–3 under one agreed configuration.
- Compare validation metrics first; reserve test/OOD results for final reporting.
  Copy important checkpoints and logs off the cluster before access expires.

The batch script has been checked locally; execution on ETH requires your account,
course allocation and cluster environment.

## Parameters

These are the training script defaults; the launcher overrides some for the small run above.

| Flag | Script default | Purpose |
|---|---|---|
| `--data` | required | Dataset folder containing `train.pt` and `val.pt`; optional `test.pt`, `test_ood.pt`. |
| `--out` | `checkpoints/fprm` | Run output folder. |
| `--epochs` | 10 | Total number of training epochs. |
| `--batch-size` | 16 | Graphs per training/evaluation batch. Reduce first if GPU memory runs out. |
| `--lr` | 0.001 | AdamW learning rate. Weight decay is 0.01, except learned residual scales (0). |
| `--dim` / `--pair-dim` | 64 / 16 | Node/pair dimensions. Pair memory grows quadratically with graph size. |
| `--num-heads` / `--num-layers` | 4 / 2 | Attention heads (`dim` must be divisible by heads) / layers in shared RT block. |
| `--max-iter` | 32 | Maximum loop iterations during training and default evaluation. |
| `--n-backwards` | 4 | Loop iterations per truncated backpropagation chunk/optimizer update. |
| `--fp-thresh` | 0.001 | Relative residual threshold for early stopping. |
| `--eval-max-iter` | same as `--max-iter` | Override evaluation iteration budget. |
| `--loss` | `stablemax` | `stablemax` or `softmax`. |
| `--degree-normalize` | off | Weight vertex losses by inverse incoming degree. |
| `--seed` | 0 | PyTorch training seed; independent of dataset generation seed. |
| `--device` | CUDA if available, else CPU | Device, e.g. `cuda`, `cuda:0`, or `cpu`. |
| `--resume` | none | Epoch checkpoint to continue. |

Use `python scripts/train_fprm.py --help` and
`python scripts/make_dataset.py --help` for all flags. Dataset flags include
`--num`, `--num-eval`, `--n-min`, `--n-max`, `--ood-n-min`, `--ood-n-max`,
`--p`, `--undirected`, `--family` (currently `er`), `--seed`, and `--out`.

For a minimal CPU smoke test and model details, see the main [README](../README.md#train-and-evaluate)
and [FPRM notes](fprm.md).
