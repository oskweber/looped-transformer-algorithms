# Integrate the branches into one code base (`integrate/unify` → `main`)

## Why

The work had split into separate lines. The same path `models/fprm_sssp` held different
weights on different branches, and the training, attention and probe code each had their
own loaders, halting rules and helper copies. This PR merges the branches, gives every model
an explicit name and moves shared code into `sssp_model/`. A regression test checks that the
numbers stay the same: every model's outputs were recorded on its branch before the merge,
and the test recomputes them with the merged code.

Full write-up for users (old → new paths, how to load models, halting):
[`docs/integration.md`](integration.md).

## What's in it

| Commit | What |
|---|---|
| `5973210` | Near-tie analysis and findings log (already on the branch) |
| `759cca3` | Regression test: outputs of all 15 models recorded on each branch before the merge |
| `8ee94af` | Merge `experiment/attention-heads`: training recipe (cosine, EMA, fresh graphs, iteration jitter), SwiGLU option, 2-layer models, OOD sweeps, dashboard |
| `642e8b7` | Keep run 4591, which the merge had overwritten |
| `2bc35af` | Merge `claude/project-thread-qmy2qg`: model size variants and their sweeps |
| `61e05d4` | Merge `interpretability-analysis-ferdi`: attention analysis, halting option, near ties |
| `75fec3b` | Findings log update |
| `eda51aa` | Every model has an explicit name; one loader (`sssp_model.load_model`) |
| `321792a` | `docs/integration.md` |
| `037d42f` | Shared evaluation helpers moved from `scripts/` into `sssp_model/evaluation.py`; `stablemax` into `sssp_model/loss.py` |
| `39ed1e1` | All interpretability / probe scripts take `--model`; attention scripts report both halting modes; several predecessor heads supported |
| (this PR) | Review fixes; `--halting threshold\|budget` for `evaluate_fprm.py` / `analyze_errors.py`; this description |

Not merged: `claude/project-thread-ojxxz6` (experimental options, no published model uses them).
The `deep_chain` graph family is on its own branch, `deep-chain-families`, for a separate PR.

## User-visible changes

- **Model names.** `models/fprm_sssp/` is gone; its weights are identical to
  `size_variants/base/seed2`. `fprm_sssp_run4591` → `run4591`, `fprm_sssp_train8-48_seed2` →
  `experiments/train8-48_20epochs_seed2`. Load any model with `load_model("<name>")`, or
  `load_model(name, hooked=True)` for interpretability; `available_models()` lists them.
- **Scripts accept names:** `evaluate_fprm.py --checkpoint run4591`, and `--model NAME` on every
  script in `interpretability/` and `probes/`. The default is still `run4591`, and its outputs
  go where they went before. Other models write to a subfolder named after the model.
- **Halting.** The attention scripts now report two modes side by side: threshold halting
  (residual < 0.1, no cap, as in the FPRM paper) and the model's fixed training budget. This is
  a temporary choice; see the open points. `--halting threshold` reproduces the old output.
- **Predecessor heads.** `ablate_attention` and `near_ties` detect every head with ≥ 0.5 attention
  on the true predecessor and report each one. They warn if a head sits between 0.3 and 0.7
  (unclear) and stop on multi-layer models.
- **`evaluate_fprm.py` / `analyze_errors.py`** take `--halting threshold` (default, FPRM paper:
  residual < 0.1, `--max-iters` are caps) or `--halting budget` (old behaviour: fixed iterations,
  as in training; reproduces the old outputs exactly).
- **Old imports still work** (`from scripts.train_fprm import evaluate`, `interpretability.plots.stablemax`).

## How it was checked

- `python -m pytest tests/`: 297 passed (about 6–7 minutes on a laptop CPU).
- `tests/regression/`: predictions and step counts of all 15 models must match the pre-merge
  outputs exactly, other numbers to about 1e-5. It also covers `evaluate`, a short training
  run, main's probes and patching, and the attention metrics. Models are matched by a hash
  of their weights, so renaming folders doesn't break it.
- Every changed interpretability / probe script was run on run4591 at the parent commit and
  with the new code (`--halting threshold`). The tables, CSVs and probe activations are
  identical.
- `evaluate_fprm.py` and `analyze_errors.py` with `--halting budget` give exactly the old outputs
  (all metrics and per-graph rows), compared against the pre-merge script.
- The new paths were tried on the other models: two predecessor heads (`base/seed0`), one head
  (`wide-1h`), two layers (`train8-48`).

## Please review

1. **Model names** (`models/README.md`, `models/*/`): are the new names right, and is it OK to
   drop `models/fprm_sssp`? Cluster scripts and docs now point to `size_variants/base/seed2`.
   **Check your own notes, notebooks and job scripts for the old paths.**
2. **Halting decision** (`docs/integration.md`, section "Halting"): training, model selection and
   OOD sweeps use a fixed budget, the attention analyses use threshold 0.1, and for now both are
   reported. The 8–48 models never reach residual 0.1 (their latent state ends up in a 2-cycle),
   so with threshold halting they run about 1,100–2,000 iterations and lose accuracy on large
   graphs. **We need a team decision:** keep the fixed budget, or retrain with threshold halting
   plus a residual / Jacobian penalty.
3. **`evaluate_fprm.py` / `analyze_errors.py` default to threshold halting** (FPRM paper). For
   numbers comparable with training, model selection and the OOD sweeps use `--halting budget`.
   `scripts/cluster.sbatch evaluate` still passes `--max-iters 16 32 64`, which are now caps:
   should it pass `--halting budget`?
4. **Accuracy definitions differ:** `sssp_model.evaluation.evaluate` counts the source vertex,
   while `interpretability.analysis.vertex_metrics` leaves it out. Both are documented; unifying
   them would change reported numbers.
5. **Predecessor-head cut-offs** (`interpretability/analysis.py`: `PREDECESSOR_MASS = 0.5`,
   unclear band 0.3–0.7): these are rough choices. Which heads become pointers looks like an
   accident of the random initialisation.
6. **Merge conflict resolutions** (listed in `docs/integration.md`): README rows from both sides
   kept; in `probe_graphs.py` / `plots.py` both sides were kept (`draw_prediction` uses main's
   arc helpers plus the `annotate` switch from the attention branch).
7. **Size of the diff:** 114 files, ~48k lines added. Most of it is data: the regression
   reference (`tests/regression/reference_outputs.json`, 426 KB), sweep results and model files.
   The code changes are in `sssp_model/`, `interpretability/`, `probes/` and `scripts/`.

## Known open points (not in this PR)

- The interpretability modules are not yet sorted by question (attention / interventions /
  probes); postponed until the Bellman-Ford and settlement analyses exist.
- `scripts/ood_sweep.py`, `compare_heads.py` and `compare_precision.py` keep their own loading
  code: they load EMA weights or several checkpoints.
- `HookedGraphFPRM` ignores `--ff-activation swiglu` (no published model uses SwiGLU).
- `ablate_attention` / `near_ties` don't support multi-layer models (decided: not needed now).
- Comparison of run4591 vs the 8–48 model (accuracy, halting, heads, probes) is running and
  will be reported separately.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
