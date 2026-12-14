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

`evaluate` and `analyze` default to `models/size_variants/base/seed2/best.pt` (the improved
8–24 model, formerly `models/fprm_sssp`).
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
the improved-recipe model exactly (it is that model). The sweep JSONs are in `results/size_variants/`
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

### Attention heads at fixed depth (ETH cluster)

`scripts/submit_head_sweep.sh` compares **1, 2 and 8 heads**, keeping the Deep
architecture fixed at node/pair widths **32/8 and 2 RT layers**. Each model has
24,529 parameters; the 4-head Deep runs are the existing baseline. These are
fresh training runs, not checkpoint resumes.

The launcher uses the improved recipe from the model comparison: 20 epochs,
5,000 fresh graphs per epoch with 8–24 nodes, batch size 8, cosine LR from
1e-3 to 1e-5 with 10% warmup, EMA 0.999, training iterations 16 ± 6,
16 evaluation iterations and chunk length 2. Validation/test use the shared
seed-0 dataset with 8–16 nodes. The default 20–24 split overlaps training;
use `scripts/ood_sweep.py` on the resulting `best.pt` files for the comparison
on unseen sizes 25–100, with the same settings as the baseline.

On the cluster, after updating your checkout and setting up `.venv` as above:

```bash
# Preview only: 3 head counts × seeds 0/1/2 = 9 jobs; no submission or training
bash scripts/submit_head_sweep.sh

# Submit all nine runs, serially, with one GPU and a 3-hour limit per job
bash scripts/submit_head_sweep.sh --submit

# Alternatively, submit only the three seed-2 runs for an initial comparison
bash scripts/submit_head_sweep.sh --submit 2
```

Choose one submission command. Each invocation reserves a new directory below
`$TEAM_DIR/runs/$USER/head_sweep_<timestamp>/`, with `heads1_seed0/` etc.
`jobs.tsv` records job ID, head count and seed. `SWEEP_DIR` selects a custom,
previously nonexistent directory; `TRAIN_TIME` overrides the per-job time limit.
Nine jobs request at most 27 GPU hours in total; this is a time-limit budget,
not a runtime estimate. Confirm the available course budget with `courses`.
Each job depends on completion of the previous one (`afterany`), so a failed
run does not prevent the other configurations from starting. Leave the checkout
unchanged until the jobs finish. Logs are `logs/heads<HEADS>_s<SEED>-<JOB_ID>.out`.

### Compare the head sweep

The `compare-heads` cluster task evaluates the seed-2 runs with the original
4-head Deep baseline. It checks that all three runs completed 20 epochs and
that every model configuration matches except for `num_heads`. It evaluates
the selected `best.pt` checkpoints, using the original held-out 8–16 test split
and 2,000 identical fresh graphs per size range from 20–24 through 81–100
(generator seed 2026). Step limits are 8, 16, 24, 32 and 48, with the existing
early stopping rule. Accuracy and latent convergence are reported separately.

The baseline is Deep seed 2, `models/size_variants/deep/seed2/best.pt` (two layers),
not the one-layer `size_variants/base/seed2`. Copy it where the cluster job expects it:

```bash
mkdir -p checkpoints/head_comparison_baseline
cp models/size_variants/deep/seed2/best.pt checkpoints/head_comparison_baseline/best.pt
```

Transfer that baseline and the updated scripts to the cluster, then run:

```bash
sbatch --account=dl_jobs --time=03:00:00 --job-name=head-compare \
    scripts/cluster.sbatch compare-heads \
    --sweep-dir /work/courses/dl/team-24/runs/rawald/head_sweep_20261208_095319 \
    --baseline checkpoints/head_comparison_baseline/best.pt
```

Results are saved incrementally in `comparison.json` and `summary.csv` under
the job's output directory (printed in its log). Use `--graphs 100` for a small
initial check; keep 2,000 for the comparison with the published size sweep.
The export may omit original training arguments; configuration validation alone
does not establish complete training-recipe equivalence. Checkpoint paths,
hashes and available training arguments are recorded for review. Test/OOD results
do not change weights or select another epoch.

### Deep seed 2: SwiGLU feedforward comparison

`scripts/submit_swiglu.sh` prepares one fresh training run with 4 heads and 2 RT
layers. Only `node_ff` and `pair_ff` change from `Linear → ReLU → Linear` to
`out(SiLU(gate(x)) * value(x))`. Hidden widths remain 64 (nodes) and 16 (pairs),
and all linear projections retain biases. The additional gate projections raise
the total from **24,529 to 29,041 parameters** (+18.4%); this is a fixed-width
comparison, not an equal-parameter comparison. Pair-message MLPs and the decoder
remain ReLU. Attention, encoders, RMS pre-norm, learned residual scaling and
solver behavior are unchanged. Existing checkpoints default to ReLU when the new
`ff_activation` field is absent.

The run uses the same improved Deep seed-2 recipe as the head sweep: node/pair
widths 32/8; seed 2; 20 epochs; batch size 8; AdamW at 1e-3, min LR 1e-5;
cosine schedule and 10% warmup; EMA 0.999; 5,000 fresh ER graphs per epoch,
8–24 nodes, p in {0.1, 0.2, 0.3}; 16 ± 6 training iterations; 16 evaluation
iterations; truncation length 2; StableMax loss; gradient clipping 1.0;
weight decay 0.01 (0 for residual scales). Validation/test use the original
seed-0 dataset, 8–16 nodes. Seed 2 fixes the seed setting, but the added
projections consume additional random numbers during initialization; identical
initial weights or batch/jitter sequences are not guaranteed. The original
baseline was trained on an RTX 2060; the new run uses the ETH cluster GPU.

After copying `sssp_model/fprm.py`, `scripts/train_fprm.py` and
`scripts/submit_swiglu.sh` into the cluster checkout:

```bash
bash scripts/submit_swiglu.sh             # preview only
bash scripts/submit_swiglu.sh --submit    # one GPU job, up to 3 hours
```

The launcher prints the new run directory and job ID. Follow the training with
`tail -f logs/deep-swiglu-JOB_ID.out`. Keep the cluster checkout unchanged while
jobs run. SwiGLU is explicitly recorded in training arguments and checkpoint
configuration, so evaluation/export automatically reconstruct the right MLPs.
Evaluate `best.pt` with the same test graphs and loop budget as the ReLU baseline;
do not resume the ReLU checkpoint into the new architecture.

### FP32 versus FP64: paired inference precision test

`scripts/compare_precision.py` runs the **same checkpoint on identical graph
batches** in FP32 and FP64, without training. The cluster task defaults to
`checkpoints/head_comparison_baseline/best.pt`, the original 4-head / 2-layer
Deep seed-2 export. It does not use the one-layer published model or the new
SwiGLU run. All model parameters are verified to be exact FP64 widenings of
the FP32 weights. Mixed precision/autocast and TF32 are disabled. The model,
input weight features, latent states and floating-point solver control tensors
use the selected dtype; masks and indices retain their integer/bool types.

Default evaluation uses exactly 16 iterations, **without early stopping**, to
avoid introducing different stopping times into the arithmetic comparison.
The solver's existing adaptive damping remains active in both precisions.
Use `--early-stop` only for a separate comparison with the original stopping
rule. The original 8–16 held-out test split plus 2,000 fresh ER graphs per size
range (20–24 through 81–100) match the head comparison's inputs and graph seed
2026. Both precisions use the same already-generated records and labels.

On the laptop, transfer the script, cluster entry point and original baseline:

```bash
rsync -avR scripts/compare_precision.py scripts/cluster.sbatch \
    checkpoints/head_comparison_baseline/ \
    rawald@student-cluster.inf.ethz.ch:~/DeepLearningProject/
```

Then on the cluster, with no jobs using this checkout during code updates:

```bash
cd ~/DeepLearningProject
mkdir -p logs
sbatch --account=dl_jobs --time=03:00:00 --job-name=precision \
    scripts/cluster.sbatch compare-precision
```

FP64 may be much slower on the student GPU. For a short initial run, append
`--graphs 100`; `TRAIN_TIME` is not used here, so change the `sbatch --time`
argument when needed. Results are written incrementally per completed size
range to the printed output directory (`comparison.json`, `summary.csv`).
The log is `logs/precision-JOB_ID.out`. `--checkpoint`, `--max-iter`, `--sizes`,
`--graphs`, `--batch-size`, `--out` and `--test` can override task defaults.

The report includes accuracy/path metrics and paired counts of changed
predecessors, FP64 corrections, FP64 regressions, whole-graph corrections and
regressions, and examples of changed predictions. It also records checkpoint
SHA256, hardware, PyTorch version, TF32 settings and inference timing.
The OOD mean equally weights ranges starting above 24 nodes.

This isolates sensitivity of inference to arithmetic precision. It cannot undo
quantization already present in the stored FP32 inputs or trained weights,
or rule out precision effects during training. Little FP64 improvement would
argue against inference rounding as the main explanation on these test graphs;
it would not by itself establish why the learned model makes mistakes.

### Compare SwiGLU against ReLU on unseen graph sizes

The training run's `test_ood` split is 20–24 nodes, which overlaps training.
It cannot establish generalization to 25–100 nodes. Run both validation-selected
checkpoints through the same OOD sweep instead:

```bash
sbatch --account=dl_jobs --time=03:00:00 --job-name=activation-ood \
    scripts/cluster.sbatch ood-sweep \
    checkpoints/head_comparison_baseline/best.pt \
    /work/courses/dl/team-24/runs/rawald/deep_swiglu_seed2_20261209_090859/best.pt \
    --max-iter 16 --graphs 2000 --seed 2026
```

The task runs on one GPU with the same test split and fresh graphs as the head
sweep. `ood_sweep.json` includes graph/predecessor accuracy, optimal/valid path
rates and convergence metrics. The output directory is printed in the job log,
`logs/activation-ood-JOB_ID.out`. Copy the updated `scripts/cluster.sbatch` and
`scripts/ood_sweep.py` before submission. The script's cache retains older rows
as written, so select a fresh output for the expanded metrics.

### Four heads, four ReLU layers (seed 2)

`scripts/submit_four_layers.sh` trains a fresh model with the best Deep model's
recipe, changing **only `num_layers` from 2 to 4**. It explicitly selects ReLU,
not SwiGLU. Node/pair widths remain 32/8, heads 4, seed 2, 20 epochs, batch 8,
5,000 fresh 8–24-node ER graphs per epoch, cosine LR 1e-3 to 1e-5 with 10%
warmup, EMA 0.999, training iterations 16 ± 6, evaluation iterations 16,
truncation length 2 and StableMax loss. Pre-norm, learned residual scaling,
solver and optimizer settings use the same implementation. The existing
residual-scaling formula automatically accounts for the number of layers.

Parameters increase from **24,529 to 46,513**. Each iteration now applies four
RT layers rather than two, so computation per iteration increases. The default
Slurm time limit is 5 hours to accommodate the deeper model; it is not a runtime
estimate or a change to the training budget. Same seed and recipe do not imply
identical initial weights or random draws after changing the architecture.

Copy the new launcher into the existing cluster checkout, then run:

```bash
bash scripts/submit_four_layers.sh             # preview
bash scripts/submit_four_layers.sh --submit    # submit one GPU job
# Additional seeds; serial GPU jobs, without repeating seed 2
bash scripts/submit_four_layers.sh --dry-run 0 1
bash scripts/submit_four_layers.sh --submit 0 1
```

The launcher prints a fresh `deep_4layers_relu_seed2_<timestamp>` output folder
and the job ID. Use `tail -f logs/deep-4layers-sSEED-JOB_ID.out` for progress.
With multiple seeds, each job waits for the previous job to finish (`afterany`);
each uses a distinct run folder. The training seed is the only training option
that varies. `OUT_DIR` can only be overridden when submitting a single seed.
`TRAIN_TIME` overrides the time limit; `OUT_DIR` selects a new run directory.
Evaluate the selected `best.pt` with the same OOD graph seed and 16-step budget
as the original two-layer model; keep the cluster checkout unchanged during jobs.

### Train the original two-layer model on 8–48 nodes

`scripts/submit_large_graphs.sh` submits one fresh run using the original Deep
architecture: 4 heads, 2 layers, ReLU, node/pair widths 32/8, 24,529 parameters,
seed 2. The training-size maximum changes from 24 to 48, and the nominal training
iteration budget increases from 16 to 24. Keep 20 epochs,
5,000 fresh graphs per epoch, batch 8, the same ER densities and weights, AdamW,
cosine schedule with 10% warmup, EMA 0.999, StableMax loss, 24 ± 6 training
iterations, 16 evaluation iterations and truncation length 2.
Thus training uses 18–30 iterations per batch. This also increases optimizer
updates per batch at fixed truncation length, so the experiment changes both
training graph sizes and computation/update budget. Evaluate the resulting
checkpoint at 16, 24, 32 and 48 steps separately to inspect inference scaling.

Validation, checkpoint selection and the held-out test remain the original
8–16-node seed-0 dataset. Its on-disk `train.pt` is not used for training with
`--fresh-train`; its configuration still supplies the original generator
settings. The training range override is explicit. This retains the original
checkpoint-selection rule even though training now includes larger graphs.
The stored `test_ood` split (20–24 nodes) overlaps training. For a later sweep,
pass `--train-n-max 48` so only ranges starting above 48 count toward the OOD
mean. The 25–48 ranges remain useful comparisons but are now within training
sizes. The old OOD mean over 25–100 is no longer a strictly size-OOD metric
for this model.

Copy the launcher to the existing cluster checkout and run:

```bash
bash scripts/submit_large_graphs.sh             # preview only
bash scripts/submit_large_graphs.sh --submit    # one fresh seed-2 run
```

The default Slurm time limit is 11 hours (`TRAIN_TIME` overrides it). This is a
resource ceiling, not a measured runtime; larger pair states increase compute
and memory requirements. The number of training examples/epochs is unchanged.
The launcher prints the unique `deep_train8-48_seed2_<timestamp>` run directory
and job ID. Follow `logs/train8-48-JOB_ID.out` for progress. Keep the checkout
unchanged until the job finishes. Training from the original seed-2 setting
does not guarantee identical sampled graph topologies when the size range changes.

### Evaluate the 8–48 training run against the original model

The `compare-training-sizes` cluster task evaluates two checkpoints at maximum
inference budgets 16, 24, 32, 48, 64, 80 and 96. Each budget uses identical test data and
2,000 ER graphs per size range (seed 2026). The original 8–16 test split is
included. Ranges 20–48 test sizes seen by the new model; the common OOD mean
for both models equally weights only 49–56, 57–64, 65–80 and 81–100 nodes.

Transfer updated `scripts/cluster.sbatch` and `scripts/ood_sweep.py`, then run:

```bash
sbatch --account=dl_jobs --time=03:00:00 --job-name=train-size-ood \
    scripts/cluster.sbatch compare-training-sizes \
    checkpoints/head_comparison_baseline/best.pt \
    /work/courses/dl/team-24/runs/rawald/deep_train8-48_seed2_20261210_234320/best.pt
```

Results are `ood_it16.json`, `ood_it24.json`, `ood_it32.json`, `ood_it48.json`,
`ood_it64.json`, `ood_it80.json`, `ood_it96.json`
under the printed job output directory. Metrics include graph/predecessor
accuracy, valid/optimal path rates and convergence. Existing inference early
stopping is retained. The recorded `train_n_max=48` prevents confusion about
which ranges count toward the OOD mean. Older cached sweeps without this field
must use a new output file. The original 68.2% OOD figure averaged 25–100 nodes
and is not the common 49–100 baseline for this comparison.

The new run changed both training sizes (8–24 to 8–48) and training iterations
(16 ± 6 to 24 ± 6, with more optimizer updates). Equal inference budgets make
the evaluations comparable, but do not isolate the effect of training sizes
from the increased training computation. Checkpoints stay validation-selected.

### Individual options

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
