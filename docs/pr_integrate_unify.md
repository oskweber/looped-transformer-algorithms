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
- **Halting.** The attention scripts now report two modes side by side: threshold halting
  (residual < 0.1, no cap, as in the FPRM paper) and the model's fixed training budget. This is
  a temporary choice; see the please review section. `--halting threshold` reproduces the current output.
- **`evaluate_fprm.py` / `analyze_errors.py`** take `--halting threshold` (default, FPRM paper:
  residual < 0.1, `--max-iters` are caps) or `--halting budget` (current behaviour: fixed iterations,
  as in training; reproduces the old outputs exactly).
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
   graphs. **Until we have a contraction, I propose** keeping the fixed budget (but this
   contradicts the main motivation of the paper and also why we chose it).
3. **`evaluate_fprm.py` / `analyze_errors.py` default to threshold halting** (FPRM paper), also
   on the cluster, where `scripts/cluster.sbatch evaluate` keeps `--max-iters 16 32 64` as caps
   so jobs stay within their time limit. For numbers comparable with training, model selection
   and the OOD sweeps use `--halting budget`.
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
