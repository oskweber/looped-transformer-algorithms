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

## Model-size variants

`scripts/train_size_variants.sh` trains wider and deeper models with exactly the
recipe of the published model (20 epochs, cosine LR with warmup, EMA 0.999, fresh
8-24 vertex graphs each epoch, 16 loop iterations with jitter 6, seed 2):

| Variant | Node / pair width | RT layers / heads | Parameters |
|---|---|---|---:|
| `base` | 32 / 8 | 1 / 4 | 13,537 |
| `wide` | 64 / 8 | 1 / 4 | 46,817 |
| `deep` | 32 / 8 | 2 / 4 | 24,529 |
| `wide-deep` | 64 / 8 | 2 / 4 | 84,497 |
| `deep-1h` | 32 / 8 | 2 / 1 | 24,529 |
| `wide-1h` | 64 / 8 | 1 / 1 | 46,817 |

The single-head variants `deep-1h` and `wide-1h` have exactly as many parameters as
`deep` and `wide`, because the heads only split the node width.

```bash
bash scripts/train_size_variants.sh                    # all four, one after another, on CUDA
bash scripts/train_size_variants.sh wide deep -- --save-every 1
SEED=0 bash scripts/train_size_variants.sh wide-deep   # another seed
```

Runs go to `checkpoints/size_variants/<variant>/seed<SEED>`. Compare them with
`scripts/ood_sweep.py` (size generalisation) and repeat the sweep with other
`--max-iter` values and `--out` files for loop-count robustness.

### Results

All runs used an RTX 2060. `base` takes about 250 s per epoch (train + validation),
`wide` 242 s, `deep` 380 s, `wide-deep` 457 s, `deep-1h` 377 s and `wide-1h` 253 s. `base` seed 2 reproduces
`models/fprm_sssp` exactly. The sweep JSONs are in `results/size_variants/`
(`ood_sweep_it16.json`, `loop_sweep_it{8,12,16,24,32,48}.json`).

Graph accuracy (%) of `best.pt` at 16 loop iterations, 2,000 ER graphs per size.
`ood_mean` averages the seven sizes from 25-32 to 81-100:

| Run | Best val graph_acc (epoch) | Test 8-16 | 25-32 | 41-48 | 65-80 | 81-100 | `ood_mean` | pred_acc 81-100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` seed 0 | 0.986 (15) | 98.5 | 81.3 | 42.8 | 3.9 | 0.6 | 33.2 | 87.3 |
| `base` seed 1 | 0.981 (12) | 97.8 | 80.6 | 52.9 | 17.6 | 5.3 | 42.1 | 95.5 |
| `base` seed 2 | 0.989 (18) | 99.0 | 87.0 | 64.5 | 24.9 | 10.2 | 51.6 | 95.9 |
| **`base` mean ± sd** | | 98.4 ± 0.6 | 83.0 ± 3.5 | 53.4 ± 10.8 | 15.4 ± 10.7 | 5.4 ± 4.8 | **42.3 ± 9.2** | 92.9 ± 4.9 |
| `deep` seed 0 | 0.990 (19) | 98.9 | 87.9 | 62.3 | 24.4 | 10.4 | 50.1 | 96.6 |
| `deep` seed 1 | 0.993 (18) | 99.5 | 92.0 | 79.0 | 43.9 | 21.8 | 65.1 | 97.4 |
| `deep` seed 2 | 0.994 (19) | 99.5 | 92.4 | 77.8 | 52.3 | 32.0 | 68.2 | 98.5 |
| **`deep` mean ± sd** | | 99.3 ± 0.3 | 90.8 ± 2.5 | 73.0 ± 9.3 | 40.2 ± 14.3 | 21.4 ± 10.8 | **61.1 ± 9.7** | 97.5 ± 0.9 |
| `wide` seed 2 | 0.988 (20) | 98.7 | 90.4 | 71.8 | 32.1 | 17.9 | 56.9 | 95.6 |
| `wide-deep` seed 2 | 0.993 (16) | 99.0 | 90.5 | 72.8 | 32.4 | 16.4 | 57.5 | 94.1 |
| `deep-1h` seed 2 | 0.994 (16) | 99.0 | 88.6 | 64.8 | 7.2 | 0.4 | 44.8 | 84.6 |
| `wide-1h` seed 2 | 0.987 (19) | 97.2 | 82.3 | 56.8 | 13.9 | 3.2 | 42.7 | 94.8 |

With `last.pt` (epoch 20) instead, `ood_mean` is 43.9 ± 4.5 for `base` and
59.4 ± 10.4 for `deep`, 45.8 for `deep-1h` and 43.4 for `wide-1h`.

Loop-count robustness: graph accuracy (%) of `best.pt` on 25-32 / 65-80 vertex
graphs (1,000 graphs per size), averaged over seeds 0-2:

| Variant | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|
| `base` | 77.7 / 5.7 | 84.0 / 14.1 | 84.1 / 15.7 | 81.8 / 12.8 | 80.3 / 11.6 | 79.1 / 12.0 |
| `deep` | 90.3 / 30.8 | 91.3 / 39.0 | 91.2 / 39.7 | 90.9 / 38.5 | 90.6 / 37.1 | 90.4 / 36.8 |

The same on seed 2 only, to compare one head with four:

| Variant (seed 2) | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|
| `deep` | 91.1 / 36.4 | 93.3 / 49.4 | 93.4 / 52.1 | 93.4 / 51.2 | 93.2 / 50.5 | 93.1 / 52.8 |
| `deep-1h` | 90.5 / 17.7 | 91.0 / 14.9 | 89.3 / 7.4 | 88.2 / 1.9 | 86.8 / 2.6 | 88.0 / 6.4 |
| `wide` | 81.6 / 7.1 | 89.5 / 25.6 | 91.0 / 33.7 | 88.2 / 36.2 | 87.3 / 35.5 | 86.3 / 36.3 |
| `wide-1h` | 74.6 / 5.4 | 83.0 / 10.8 | 82.7 / 14.0 | 81.6 / 19.4 | 39.6 / 2.9 | 13.7 / 0.0 |

On every seed, `deep` beats `base`: +16.9, +23.0 and +16.6 points of `ood_mean`
for seeds 0, 1 and 2. It also has higher validation and in-distribution accuracy,
and loses much less accuracy at short loop budgets. Seeds still vary a lot. `deep`
seed 0 only matches the published model, and on 65-80 vertex graphs its accuracy
decays from 27.5% at 12 iterations to 13.0% at 48, like `base` does. The published
model is the best of the three `base` seeds. `wide` and `wide-deep` have only
seed 2; on that seed both fall between `base` and `deep`.

A single attention head generalises much worse, although it fits the training
sizes as well as four heads (validation graph_acc 0.994 and 0.987). Only seed 2 was
run, because the gap is large: `ood_mean` drops by 23.4 points for `deep-1h` and
14.2 for `wide-1h`, and both end below the 4-head `base`. `deep-1h` is also below
all three 4-head `deep` seeds (50.1-68.2). `deep-1h` still does well on 25-32
vertices, but on 65-100 vertices it is almost never correct, and more loop
iterations make it worse. `wide-1h` does not stay stable past its training loop
budget: on 25-32 vertices its accuracy falls from 83% at 16 iterations to 14% at 48,
which no 4-head variant does.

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

## Watch training live

Training writes two extra logs into its run folder, and `scripts/dashboard.py`
shows them in the browser while the run is going. The dashboard uses only the
Python standard library, so nothing else needs installing:

```bash
# terminal 1: train as usual (local runs go to checkpoints/local_<timestamp>)
bash scripts/train_local.sh
# terminal 2: serve every run below checkpoints/, then open http://127.0.0.1:8050
python scripts/dashboard.py checkpoints/
```

The page refreshes every 5 seconds. Tick several runs to overlay their loss,
learning rate, gradient norm and validation curves. The size and iteration panels
show the first ticked run.

| Panel | Source |
|---|---|
| Status tiles: epoch, batch, ETA, best validation, throughput, peak GPU memory | `steps.jsonl`, `metrics.jsonl` |
| Training loss, learning rate, gradient norm before clipping | `steps.jsonl`, one row per `--log-every` updates (default 20) |
| Loss vs. loop iteration: mean loss of each truncated-backprop chunk, for a few epochs | `steps.jsonl` |
| Validation graph/predecessor accuracy, optimal-path rate, residual (ring = `best.pt`) | `metrics.jsonl` |
| Graph accuracy by graph size, at the training loop length and at the probe length | `probe.jsonl` |
| Accuracy, changed predecessors, residual and converged share vs. loop iteration, with an epoch slider | `probe.jsonl` |
| Held-out test/OOD table and configuration | `metrics.jsonl`, `run.json` |

The **probe** runs after every `--probe-every` epochs (default 1; 0 turns it off).
It uses fixed graphs generated from its own seed, never the dataset splits, and it
never selects checkpoints. It runs on the EMA weights when `--ema` is set, without
early stopping, for `--probe-max-iter` iterations (default twice the evaluation
budget). `--probe-sizes` sets the node ranges (default: the validation range plus
`20-24,28-32,40-48`) and `--probe-graphs` the graphs per range (default 64). With the
small local model it adds about 4 seconds per epoch on a 4-core CPU, less on a GPU.
It runs under a separate RNG stream, so training results are identical with and
without it. Logging and probe options can
be changed when resuming.

For a cluster job, start the dashboard on the login node with the run folder
(for example `python scripts/dashboard.py $TEAM_DIR/runs/$USER`) and forward the
port from your laptop with `ssh -L 8050:127.0.0.1:8050 YOUR_ETH_USERNAME@student-cluster.inf.ethz.ch`.
Use `--port` if 8050 is taken. The server listens only on localhost unless you
pass `--host 0.0.0.0`.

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
- `epoch_NNN.pt` (only with `--save-every N`): a snapshot every N epochs in
  `best.pt` format (evaluated/EMA weights under `model`), for comparing epochs
  afterwards, e.g. on larger graphs. About 200 KB each; resume from `last.pt`.
- `run.json`, `metrics.jsonl`, `timing.jsonl`: settings, metrics, learning rates
  and Python training/validation/total seconds.
- `steps.jsonl`, `probe.jsonl`: live-monitoring logs for `scripts/dashboard.py`.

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

To continue a finished cosine run with a **warm restart** (a new warmup and cosine
decay instead of staying at `--min-lr`), add `--restart-lr PEAK`. It decays to
`--min-lr` by `--schedule-epochs` (default `--epochs`) and is kept on later resumes.
The published model continues this way, for example:

```bash
python scripts/train_fprm.py --data datasets/er_5000_eval1000_8-16_seed0 \
    --out checkpoints/improved_40ep_restart/seed2 --device cuda \
    --resume checkpoints/improved_20ep/seed2/last.pt --epochs 40 --restart-lr 3e-4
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

Advanced tools remain separate Python entry points: `train_fprm.py`, `dashboard.py`,
`evaluate_fprm.py`, `analyze_errors.py`, `make_dataset.py`, `export_weights.py`.
Checkpoints are loaded with pickle-based PyTorch loading; use trusted files.

Official references: [ETH cluster overview](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentCluster),
[job submission](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterRunningJobs),
[CUDA/PyTorch](https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentClusterCuda).
