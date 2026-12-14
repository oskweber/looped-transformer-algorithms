# Integrate the branches into one code base (`integrate/unify` → `main`)

## Why

The work had split into separate lines. The same path `models/fprm_sssp` held different
weights on different branches, and the training, attention and probe code each had their
own loaders, halting rules and helper copies. This PR merges the branches, gives every model
an explicit name and moves shared code into `sssp_model/`. A regression test checks that the
numbers stay the same: every model's outputs were recorded on its branch before the merge,
and the test recomputes them with the merged code.

Full write-up for users (old → new paths, how to load models, halting): `docs/integration.md`.

## User-visible changes

- **Model names.** `models/fprm_sssp/` is gone; its weights are identical to
  `size_variants/base/seed2`. `fprm_sssp_run4591` → `run4591`, `fprm_sssp_train8-48_seed2` →
  `experiments/train8-48_20epochs_seed2`. Load any model with `load_model("<name>")`, or
  `load_model(name, hooked=True)` for interpretability; `available_models()` lists them.
- **Scripts accept names:** `evaluate_fprm.py --checkpoint run4591`, and `--model NAME` on every
  script in `interpretability/` and `probes/`. The default is still `run4591`, and its outputs
  go where they went before. Other models write to a subfolder named after the model.
- **Halting.** The attention scripts and `evaluate_fprm.py` / `analyze_errors.py` take
  `--halting budget` (default for now: the fixed iterations the models were trained with) or
  `--halting threshold` (FPRM paper: residual < 0.1; for the evaluation scripts `--max-iters` are
  then caps). The attention scripts also take `--halting both`. Defaults: `--halting budget`
  reproduces the old outputs of `evaluate_fprm.py` / `analyze_errors.py`, `--halting threshold`
  the old outputs of the attention scripts. See the please review section.
- **Old imports still work with shims** (`from scripts.train_fprm import evaluate`, `interpretability.plots.stablemax`).

## How it was checked

- `python -m pytest tests/`
- `tests/regression/`: predictions and step counts of all 15 models must match the pre-merge
  outputs exactly, other numbers to about 1e-5. It also covers `evaluate`, a short training
  run, main's probes and patching, and the attention metrics. Models are matched by a hash
  of their weights, so renaming folders doesn't break it.
- Every changed interpretability / probe script was run on run4591 at the parent commit and
  with the new code (`--halting threshold`). The tables, CSVs and probe activations are
  identical.
- `evaluate_fprm.py` and `analyze_errors.py` with `--halting budget` give exactly the old outputs.
- The new paths were tried on the other models: two predecessor heads (`base/seed0`), one head
  (`wide-1h`), two layers (`train8-48`).

## Please review

1. **Model names** (`models/README.md`, `models/*/`): are the new names right, and is it OK to
   drop `models/fprm_sssp`? Cluster scripts and docs now point to `size_variants/base/seed2`.
2. **Halting decision** (`docs/integration.md`, section "Halting"): training, model selection and
   OOD sweeps use a fixed budget, the attention analyses use threshold 0.1, and for now both are
   reported. The 8–48 models never reach residual 0.1 (their latent state ends up in a 2-cycle),
   so with threshold halting they run about 1,100–2,000 iterations and lose accuracy on large
   graphs. **Until we have a contraction, I propose** keeping the fixed budget as the default
   everywhere (training, evaluation, analyses), with threshold halting as an option
   (`--halting threshold`). This works now but is not optimal: it contradicts the main
   motivation of the paper and also why we chose it.
3. **Default halting changed for the attention scripts:** they used to halt at residual < 0.1 and
   now run the training budget by default; `--halting threshold` gives their old output.
   `evaluate_fprm.py`, `analyze_errors.py` and `scripts/cluster.sbatch` keep their old
   fixed-budget behaviour.
4. **Accuracy definitions differ:** `sssp_model.evaluation.evaluate` counts the source vertex,
   while `interpretability.analysis.vertex_metrics` leaves it out. Both are documented; unifying
   them would change reported numbers.

## Known open points (not in this PR)

- The interpretability modules are not yet sorted by question (attention / interventions /
  probes); postponed until the Bellman-Ford and settlement analyses exist.
- `scripts/ood_sweep.py`, `compare_heads.py` and `compare_precision.py` keep their own loading
  code: they load EMA weights or several checkpoints.
- `HookedGraphFPRM` ignores `--ff-activation swiglu` (no published model uses SwiGLU).
- `ablate_attention` / `near_ties` don't support multi-layer models (decided: not needed now).
