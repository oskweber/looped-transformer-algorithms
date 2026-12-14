# The `integrate/unify` merge: what changed and how to use it

Until December 2026 the work lived on two lines that split on 22 November (`694eb52`)
and never met again:

- **training**: `oskar-branch` → `claude/project-thread-qmy2qg` and
  `experiment/attention-heads`: improved recipe, size variants, 2-layer models,
  OOD sweeps, cluster scripts.
- **interpretability**: `main` → `interpretability-analysis-ferdi`: hooked model,
  linear probes, patching, steering, attention ablations, near ties.

`integrate/unify` brings them together. Everything that worked before still works and
gives the same numbers. A regression test checks this (see the last section).

## What was merged

| Commit | What |
|---|---|
| `759cca3` | Regression test with reference outputs recorded on all branches before merging |
| `8ee94af` | Merge `experiment/attention-heads` (591f402): training recipe, SwiGLU option, 2-layer models, OOD sweeps, dashboard |
| `642e8b7` | Keep run 4591, which the merge had overwritten |
| `2bc35af` | Merge `claude/project-thread-qmy2qg`: model size variants and their sweeps |
| `61e05d4` | Merge `interpretability-analysis-ferdi` (abdc5d5): attention analysis, halting option, near ties |
| `eda51aa` | Explicit model names and one loader |
| `037d42f` | Shared evaluation helpers moved from `scripts/` into `sssp_model/evaluation.py` |
| `39ed1e1` | `--model` and both halting modes for the interpretability and probe scripts |
| `3ca0ae4`, `93c1ce0`, this commit | `--halting` for the evaluation scripts; fixed budget as the default for now |

Not merged: `claude/project-thread-ojxxz6`. Its `--close-call-weight` and `--train-p`
options are experimental, and no published model uses them.

## Models: old path → new name

Before, `models/fprm_sssp/best.pt` meant "the published model". It held different
weights on different branches: run 4591 on `main`, the improved model on the training
branches. Now every model has an explicit name, the folder path under `models/`, and
there is no generic path any more.

| Old path | New name | What it is |
|---|---|---|
| `models/fprm_sssp/` on `main` and `interpretability-analysis-ferdi` | `run4591` | First published model: 1 layer, trained on 8–16 nodes. All interpretability findings so far use it. |
| `models/fprm_sssp/` on the training branches | `size_variants/base/seed2` | Improved recipe: 1 layer, 8–24 nodes. The two folders held identical weights; the copy was removed. |
| `models/fprm_sssp_train8-48_seed2/` | `experiments/train8-48_20epochs_seed2` | 2 layers, 8–48 nodes, 20 epochs |
| `models/experiments/…`, `models/size_variants/…` | unchanged | |

`python -c "from sssp_model import available_models; print(available_models())"`
lists all 15 models. `models/README.md` has a table of them.

## Loading a model

Old: three different ways, one of them copied into several scripts.

```python
# plain model
package = torch.load("models/fprm_sssp/best.pt", map_location="cpu", weights_only=True)
model = GraphFPRM(FPRMConfig(**package["config"]))
model.load_state_dict(package["model"]); model.eval()

# hooked model, for interpretability
model = HookedGraphFPRM.from_checkpoint("models/fprm_sssp/best.pt")
from interpretability.plots import load_model; model = load_model()
```

New: one function. It takes a name, a folder or a file path, and works for every model.

```python
from sssp_model import load_model

model  = load_model("experiments/train8-48_20epochs_seed2")    # GraphFPRM, eval mode
hooked = load_model("run4591", hooked=True)                    # HookedGraphFPRM, same weights
model  = load_model("checkpoints/my_run/best.pt", full_checkpoint=True)   # raw training checkpoint
```

- `hooked=True` loads the **same weights** into the class with hook points. You don't
  need to retrain anything to use the interpretability tools on a model. Hooked and plain
  models give identical outputs; `tests/test_registry.py` checks this.
- The old calls still work. `HookedGraphFPRM.from_checkpoint(...)` and
  `interpretability.plots.load_model(...)` now call `load_model` and also accept names.
  Their default is still `run4591`.
- `scripts/export_weights.py` now requires `--out`. Its path under `models/` becomes the
  model's name, e.g. `--out models/experiments/train8-48_50epochs_seed2`.
- Defaults that used `models/fprm_sssp`: `scripts/cluster.sbatch` (`CHECKPOINT`) and
  `tests/test_ood_sweep.py` now use `size_variants/base/seed2`. That's the same weights
  and epoch, so the results are the same.

## New on this branch, by origin

From the **training** line (unchanged code, now next to the interpretability tools):
`scripts/train_fprm.py` options `--lr-scheduler cosine`, `--ema`, `--fresh-train`,
`--iter-jitter`, `--restart-lr`, `--save-every` and `--ff-activation swiglu`; the
live-training dashboard (`scripts/dashboard.py`, `sssp_model/monitor.py`); OOD and
precision sweeps (`scripts/ood_sweep.py`, `compare_heads.py`, `compare_precision.py`);
and the cluster scripts. See `docs/training.md`.

From the **interpretability** line: `sssp_model/hooked.py`, `probes/`,
`interpretability/patching.py`, `edge_sweep.py` and `inspect_attention.py` (main); and
`interpretability/analysis.py`, `ablate_attention.py`, `attention_groups.py`,
`attention_maps.py`, `near_ties.py` and `FINDINGS.md` (attention branch). See
`docs/interpretability.md` and `interpretability/FINDINGS.md`.

Two files had real merge conflicts, both resolved by keeping both sides:

- `sssp_data/probe_graphs.py` has main's `two_paths`, `cost_gap_graph` and `costly_path`
  and the attention branch's line, parallel and near-tie graphs and margin transforms.
- `interpretability/plots.py`: `draw_prediction` uses main's arc helpers and labels, plus
  the attention branch's `annotate=False` switch for large graphs.

`model(batch, fp_thresh=...)` (from the attention branch) sets the halting threshold for
a single run. Without it, the model uses the threshold it was trained with, as before.

## Shared helpers moved out of `scripts/`

Several scripts used to import helpers from `scripts/train_fprm.py`. They now live in
the package. The old imports still work.

| Old | New |
|---|---|
| `from scripts.train_fprm import evaluate, format_metrics, to_device, default_device, iteration_cap, NO_CAP, PAPER_FP_THRESH` | `from sssp_model.evaluation import ...` (same names) |
| `synchronize` in `scripts/evaluate_fprm.py` | `sssp_model.evaluation.synchronize` |
| `interpretability.analysis.NO_CAP`, `EVAL_FP_THRESH` (own copies) | the same values from `sssp_model.evaluation` (`EVAL_FP_THRESH` = `PAPER_FP_THRESH`) |
| `interpretability.plots.stablemax` | `sssp_model.loss.stablemax` (next to the loss that uses it) |
| loading code copied into `evaluate_fprm.py` and `analyze_errors.py` | `sssp_model.registry.load_checkpoint`, which returns `(model, package)` |

`scripts/evaluate_fprm.py` and `scripts/analyze_errors.py` now also accept a model name
for `--checkpoint`, e.g. `--checkpoint experiments/train8-48_20epochs_seed2`.

Both take `--halting budget|threshold`. The default for now, `budget`, is the behaviour
before the merge and matches how the models were trained: exactly the given iterations
(evaluate_fprm: 8 16 32 64 by default, analyze_errors: 16) with the checkpoint's own
threshold; it reproduces the old outputs exactly. `threshold` follows the FPRM paper:
run until residual < 0.1, with `--max-iters` / `--max-iter` only as caps. See "Halting"
below for why the budget is the default for now.

## Running the analyses on another model

Every script in `interpretability/` and `probes/` takes `--model NAME` (default
`run4591`, so the commands from before still do the same thing):

```bash
python -m interpretability.attention_maps --model experiments/train8-48_20epochs_seed2
python -m probes.collect --model size_variants/base/seed0     # then probes.linear --model ... the same
```

- **Outputs** of run4591 go where they always went. For other models they go into a
  subfolder named after the model, e.g. `outputs/attention_maps/experiments_train8-48_20epochs_seed2/`.
- **Probe data:** `probes.collect` writes `probes/data/activations.pt` for run4591 and
  `activations_<model>.pt` for other models, and records the model in the file.
  `probes.linear`, `costly_path` and `steering` load the file of their `--model` and
  stop if it holds another model's activations.
- **Halting:** the attention scripts (`attention_maps`, `attention_groups`,
  `ablate_attention`, `near_ties`) now run the model's training budget by default
  (`config.max_iter`: 16 for run4591, 24 for the 8–48 models). `--halting threshold`
  (residual < 0.1, no cap) gives their old output exactly (checked on run4591: identical
  tables and CSVs); `--halting both` reports both, one subfolder or printed section
  each (`budget<T>/`, `threshold/`); `--budget T` and `--hard-cut T` still work.
  `probes/` and `patching.py` keep a fixed budget (`--iterations`); `probes.collect`
  defaults to the model's training budget.
- **Predecessor heads:** `ablate_attention` and `near_ties` study the head that points at
  the predecessor. They now find every head with at least 0.5 attention on the true
  predecessor and report each one (`near_ties`: one table and CSV per head;
  `ablate_attention`: knock-out, oracle and patching per head and for the group). If a
  head lies between 0.3 and 0.7 the call is unclear and they print a warning with the
  per-head table: check the outputs, or choose with `--head`. These cut-offs are rough
  choices; which heads become pointers looks like an accident of the random
  initialisation. Run4591 has one predecessor head (h3, 0.97; h1 ~0.3 gives the
  warning); base/seed0 has two (h3, h1), wide/seed2 three.
- **One layer only:** those two scripts stop on multi-layer models and print the
  attention table per layer and head. The other scripts work on any model and show the
  last layer's attention.

## Halting: read this before comparing numbers

Branches stop the loop in different ways, so their numbers are not directly comparable:

| Where | Stops after |
|---|---|
| Training, model selection, OOD sweeps, `probes/`, patching | a fixed number of iterations (16, or 24 ± 6 in training). `fp_thresh` 1e-3 almost never triggers. |
| Attention scripts, `evaluate_fprm.py`, `analyze_errors.py` (default for now) | the same fixed budget as in training |
| The same scripts with `--halting threshold` | residual < 0.1 (FPRM paper), no cap (the attention scripts' behaviour before the merge) |

Decided for now: the fixed training budget is the default everywhere, because the
models were trained with it and are not contractions yet. This is not optimal:
threshold halting is how FPRM is meant to work and why we chose it, so it stays
available as `--halting threshold` (and `--halting both` in the attention scripts).
Threshold halting is a problem for some models. The 8–48 models
(`experiments/train8-48_*`) never reach residual 0.1 because their latent state ends
up in a 2-cycle. With threshold halting they run about 1,100 iterations and lose most
of their large-graph accuracy. The other 2-layer models (`train8-100`, `train25-42`) and
all 1-layer models converge. See the open points below.

## Regression test

`tests/regression/` holds outputs recorded on every branch before the merge: predictions,
step counts and residuals of all 15 models, at 16 iterations and with threshold halting;
the `evaluate` metrics; the losses of a short training run; main's probes and patching;
and the attention metrics. `test_regression.py` recomputes them with the current code.
Predictions and step counts must match exactly, other numbers within about 1e-5. Models
are recognised by their weights, so renaming a folder doesn't break the test.

```bash
python -m pytest tests/                      # everything, about 6 minutes on a laptop CPU
python -m pytest tests/regression -q         # only the reference comparison
python tests/regression/capture.py out.json  # re-record (only for an intended change; say so in the commit)
```

## Open points

- `ablate_attention` and `near_ties` do not support multi-layer models (decided: not
  needed for now).
- `scripts/ood_sweep.py`, `compare_heads.py` and `compare_precision.py` keep their own
  loading code: they load EMA weights or several checkpoints with extra checks.
- `HookedGraphFPRM` ignores `--ff-activation swiglu`, so a SwiGLU model would not load
  hooked. No published model uses SwiGLU.
- "Accuracy" includes the source vertex in `sssp_model.evaluation.evaluate` but not in
  `interpretability.analysis.vertex_metrics`, so their numbers differ slightly.
- Halting: decide whether to retrain with threshold halting and/or a residual penalty,
  so that the models actually converge (see "Halting").
