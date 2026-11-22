# Train, evaluate and analyze

Run commands from the repository root. Use `scripts/train_local.sh` locally and
**one batch file, `scripts/cluster.sbatch`, on the ETH Student Cluster**.

## Local setup

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/train_local.sh                          # NVIDIA GPU / CUDA
# DEVICE=cpu bash scripts/train_local.sh --epochs 1   # CPU / Mac pipeline check
```

The local launcher generates/reuses 512 training graphs and 64 per evaluation
split. Its small defaults are 5 epochs, batch size 8, dimensions 32/8, 4 heads,
1 RT layer, 8 loop iterations and 2 iterations per optimizer update. Override
training flags after the script; `DATA_DIR`, `OUT_DIR`, `DEVICE` and `PYTHON`
select paths/device/interpreter. For NVIDIA GPUs, install a CUDA-enabled PyTorch
build if `torch.cuda.is_available()` is false.

## Cluster setup (once per person)

Use your own ETH login, checkout and Linux virtual environment. Do not copy a
laptop `.venv`. Team 24 uses account **`dl_jobs`** and shared storage
**`/work/courses/dl/team-24`**. Check access, limits and remaining budget with
`courses` and storage locations with `space` after SSH login:

```bash
ssh YOUR_ETH_USERNAME@student-cluster.inf.ethz.ch
cd ~/DeepLearningProject  # first clone/copy the repository here
. /etc/profile.d/modules.sh
module add cuda/13.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
mkdir -p logs
```

Each member should pull the same agreed Git revision **before** submitting a job
and leave that checkout unchanged while it runs. Coordinate the team budget and
first dataset generation; keep a unique output folder per experiment. Team setup
is managed in the [Course Manager](https://student-cluster-courses.inf.ethz.ch).

## Three cluster commands

```bash
# Train a fresh model with our successful scheduler configuration
sbatch --account=dl_jobs scripts/cluster.sbatch train

# Compare 16 / 32 / 64 inference iterations on validation
sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch evaluate

# Explain failures by graph properties and reconstructed paths
sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch analyze
```

`evaluate` and `analyze` default to the published `models/fprm_sssp/best.pt`.
To use another checkpoint or dataset, set `CHECKPOINT` / `DATA_DIR` or pass the
corresponding Python CLI flags. Data for these two commands must already exist.
`train` generates data on its first run and verifies existing generation settings
and all four split files before reuse. It never overwrites an existing dataset.

The default cluster training reproduces run 4591's settings:

| Setting | Value |
|---|---|
| Graphs | 5,000 train; 1,000 each validation, test and OOD |
| Nodes | 8–16 for train/validation/test; 20–24 for OOD |
| Generator | Directed ER, positive weights, `p` in `{0.1, 0.2, 0.3}`, seed 0 |
| Model | 13,537 parameters; node/pair widths 32/8; 4 heads; 1 shared RT layer |
| Training | 10 epochs; batch size 8; up to 16 loop iterations; chunk length 2 |
| Optimizer | AdamW, LR 0.001; decay 0.01 except learned residual scales (0) |
| Scheduler | Plateau on validation graph accuracy; factor 0.5; patience 1; min LR 0.00001 |
| Loss / stability | StableMax predecessor loss; gradient clipping at 1.0 |
| Resources | One RTX 5060 Ti, 3 CPUs; training time limit 90 minutes |

The scheduler reduces LR after two consecutive epochs without a strictly higher
validation graph accuracy. `lr` is the rate used; `next_lr` is for the next epoch.
To reproduce the constant-LR control, pass `--lr-scheduler none`.

## Improved training recipe

Short CPU comparisons (3 seeds, about half the default budget) found the default
plateau schedule unstable: validation accuracy swings between epochs and
`best.pt` keeps whichever epoch was lucky. These options, all off by default,
gave steadier training and better size generalisation:

| Flag | Effect |
|---|---|
| `--lr-scheduler cosine` | Linear warmup (`--warmup-frac`, default 0.1) then cosine decay to `--min-lr`, stepped once per batch. The horizon is `--schedule-epochs` (default `--epochs`) and is kept on resume. |
| `--ema 0.999` | Keeps an exponential moving average of the weights. Validation, `best.pt` (`model`) and final test use the EMA weights; `last.pt` stores both (`model`, `ema`). |
| `--fresh-train` | Generates new, reproducible directed ER graphs every epoch instead of reusing `train.pt`. `--graphs-per-epoch`, `--train-n-min`, `--train-n-max` default to the dataset's size and `config.json`. |
| `--iter-jitter 6` | Trains each batch with a loop length drawn from `max-iter ± 6`; evaluation keeps `--eval-max-iter`. |

On the CPU runs, cosine LR alone raised mean graph accuracy on 20–24 vertex
graphs from 65% to 78%; all four together (sizes 8–24) reached 81%, and 28–32
vertex graphs went from 39% to 57%. Confirm on the cluster with several seeds:

```bash
for seed in 0 1 2; do
  sbatch --account=dl_jobs --time=02:30:00 scripts/cluster.sbatch train --seed "$seed" \
      --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-max 24 --iter-jitter 6
done
```

With `--train-n-max 24`, the default 20–24 OOD split overlaps the training
sizes; evaluate a larger split (for example 28–32) for size generalisation.
Larger graphs cost about 1.6× the training time.

## Change an experiment

Trailing options override defaults. The underlying Python scripts list all flags
with `--help`; `bash scripts/cluster.sbatch --help` summarizes the wrapper.

```bash
# Another training seed or more epochs
sbatch --account=dl_jobs --time=02:00:00 scripts/cluster.sbatch train --seed 1 --epochs 20

# More data; the default dataset path changes with its counts/seed
TRAIN_GRAPHS=10000 sbatch --account=dl_jobs --time=02:00:00 scripts/cluster.sbatch train

# A specific checkpoint, fixed iteration budget and chosen output folder
CHECKPOINT=/absolute/path/best.pt OUT_DIR=/absolute/path/my_eval \
sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch evaluate --max-iters 16
```

Important training flags: `--dim`, `--pair-dim`, `--num-heads`, `--num-layers`,
`--max-iter`, `--eval-max-iter`, `--n-backwards`, `--epochs`, `--batch-size`,
`--lr`, `--lr-scheduler`, `--lr-factor`, `--lr-patience`, `--min-lr`, `--seed`,
`--fp-thresh`, `--loss`, `--degree-normalize`, and the improved-recipe flags
`--warmup-frac`, `--schedule-epochs`, `--ema`, `--fresh-train`, `--graphs-per-epoch`,
`--train-n-min`, `--train-n-max` and `--iter-jitter`. `dim` must be divisible by heads.
Increasing loop depth with the same chunk length also increases optimizer updates.

Environment overrides: `TEAM_DIR` (other teams), `DATA_DIR`, `OUT_DIR`,
`CHECKPOINT`, `TRAIN_GRAPHS`, `EVAL_GRAPHS`, `DATA_SEED`, `CUDA_MODULE`, `PYTHON`.
The wrapper's automatic generation uses the graph sizes above. For other graph
families/sizes, use `make_dataset.py` and the Python entry points directly.
Request a longer Slurm `--time` for longer training. Defaults are starting points.

## Logs, results and resume

All three tasks use **`logs/sssp-JOB_ID.out`** plus
`logs/sssp-JOB_ID.timing` for start/end UTC, script seconds and exit code.
Create `logs/` before submission. If you override `--job-name`, that name replaces
`sssp` in both filenames. Queue wait is outside the recorded runtime.

```bash
tail -f logs/sssp-JOB_ID.out              # Ctrl+C only stops reading
squeue -u "$USER"                       # queued/running jobs
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
scancel JOB_ID                          # cancel your job
```

Default dataset: `$TEAM_DIR/datasets/er_5000_eval1000_8-16_seed0`.
Default results: `$TEAM_DIR/runs/$USER/TASK_JOB_ID`. Training saves:

- `last.pt`: latest completed epoch; full state for resume, including scheduler/RNG.
- `best.pt`: highest validation `graph_acc`, then `pred_acc`; exact ties keep the
  earlier epoch. Final test/OOD evaluation loads this checkpoint.
- `run.json`, `metrics.jsonl`, `timing.jsonl`: settings, metrics, learning rates
  and Python training/validation/total seconds.

Evaluation saves `evaluation.json`. Analysis saves `summary.json`, `graphs.jsonl`
and `failed_examples.json` in its output folder. These are in shared network
storage, not job-local `$TMPDIR`. Copy important results off the cluster before
access expires. For a forced kill, the final timing line may be absent; use `sacct`.

Resume a **full training checkpoint**, reusing its data:

```bash
DATA_DIR=/absolute/path/to/dataset OUT_DIR=/absolute/path/to/original_run \
sbatch --account=dl_jobs scripts/cluster.sbatch train \
    --resume /absolute/path/to/original_run/last.pt --epochs 20
```

`--epochs` is the total target, not additional epochs. Architecture and training
options, optimizer, scheduler and RNG are restored; a partial epoch repeats.
Runtime data/output/device/evaluation-budget options remain configurable. A changed
evaluation budget resets scheduler metric history. Do not resume the compact
published inference export; retain the original full checkpoint for this purpose.
The [model README](../models/README.md) explains loading/exporting published weights.

## Reading the metrics

| Metric | Meaning |
|---|---|
| `pred_acc` | Exact predecessor accuracy over reachable real nodes, including source |
| `graph_acc` | Fraction of graphs with every evaluated predecessor correct |
| `converged` | Latent relative residual below 0.001; independent of solution accuracy |
| `mean_steps` | Actual shared-block iterations per graph |
| `mean_residual` / `max_residual` | Final latent-state residual statistics |
| `valid_path_rate` | Fraction of reachable non-source targets with valid reconstructed paths |
| `optimal_path_rate` | Fraction with valid optimal paths; invalid paths count as failures |
| `mean_path_excess` | Mean predicted weighted cost minus optimal cost, over valid paths |
| `mean_relative_path_excess` | Mean relative excess; `0.05` means 5% extra cost |
| `mean_path_excess_nonoptimal` | Mean excess among only valid nonoptimal paths |

Path-cost metrics exclude source and unreachable targets. Invalid paths/cycles
are counted separately and excluded from cost means; read means with validity
coverage. Relative costs also require positive reference distance. JSON includes
p95, maximum, conditional relative means and counts; undefined values are `null`
(`n/a` in logs). Cost equality uses absolute/relative tolerance 1e-5 for float32
references. Loss is averaged over training chunk updates, not a path-distance loss.

Analysis groups errors by graph size, density, ER probability, reachability,
weak connectivity and shortest-path depth, and by target hop count/in-degree.
Categories overlap; small groups and correlated properties need cautious reading.
Use validation to choose settings; reserve test/OOD for final reporting and compare
several training seeds. More steps or latent convergence need not improve accuracy.

Advanced tools remain separate Python entry points: `train_fprm.py`,
`evaluate_fprm.py`, `analyze_errors.py`, `make_dataset.py`, `export_weights.py`.
Checkpoints are loaded with pickle-based PyTorch loading; use trusted files.

Official references: [ETH cluster overview](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentCluster),
[job submission](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterRunningJobs),
[CUDA/PyTorch](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterCuda).
