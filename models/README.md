# Published model weights

Only validation-selected model exports belong here. Full training checkpoints
remain in git-ignored `checkpoints/` or team storage. Exported packages contain
weights, the architecture configuration, epoch and validation metadata; they
omit optimizer, scheduler and RNG state and are intended for inference/evaluation.

## Model names

Every `models/<name>/best.pt` is a model, and its folder path under `models/` is
its name. There is no generic "published model" path: scripts and analyses name
the model they use. Load any of them, plain or with hooks for interpretability:

```python
from sssp_model import available_models, load_model

model = load_model("experiments/train8-48_20epochs_seed2")    # GraphFPRM, eval mode
hooked = load_model("run4591", hooked=True)                  # HookedGraphFPRM, same weights
print(available_models())
```

| Name | Layers / heads | Trained on (nodes) | Notes |
|---|---|---|---|
| `run4591` | 1 / 4 | 8–16 | First published model (cluster run 4591). All interpretability findings so far use it. |
| `size_variants/base/seed2` | 1 / 4 | 8–24 | The improved-recipe model (`local-improved_20ep-seed2`), formerly `models/fprm_sssp`. |
| `size_variants/base/seed0`, `seed1` | 1 / 4 | 8–24 | Same recipe, other seeds. |
| `size_variants/deep/seed0-2`, `wide`, `wide-deep`, `deep-1h`, `wide-1h` | see [size_variants](size_variants/README.md) | 8–24 | Model-size variants. |
| `experiments/train8-48_20epochs_seed2` | 2 / 4 | 8–48 | Formerly `models/fprm_sssp_train8-48_seed2`. |
| `experiments/train8-48_50epochs_seed2` | 2 / 4 | 8–48 | |
| `experiments/train25-42_20epochs_seed2` | 2 / 4 | 25–42 | |
| `experiments/train8-100_20epochs_seed2` | 2 / 4 | 8–100 | |

## Newer models with descriptive names

See the [experiment model catalog](experiments/README.md) for three additional
completed runs, with validation-selected weights, metadata, training settings
and recorded evaluation results. Folder names encode training sizes, total
epochs and seed; architecture and training-step details are in the metadata.

For example, the 50-epoch 8–48 model is stored at:

```text
models/experiments/train8-48_50epochs_seed2/best.pt
```

Its selected checkpoint is from epoch 40. On the existing common 49–100-node
benchmark it achieves 79.75% graph accuracy at 16 inference steps and 80.89%
at 64 steps (one training seed). The 8–100/20-epoch model is also included;
its true size-OOD range starts above 100 nodes, so its OOD scores use a different
definition. The new 8–100/50-epoch run is not yet included locally.

## Previously published reference: trained on 8–48 nodes for 20 epochs

The previously published 20-epoch reference is
[`experiments/train8-48_20epochs_seed2/best.pt`](experiments/train8-48_20epochs_seed2/best.pt):
**4 heads, 2 RT layers, ReLU, node/pair widths 32/8, 24,529 parameters**.
The weights are from epoch **19**, selected on validation graph accuracy
(8–16 nodes), from the 20-epoch `deep_train8-48_seed2_20261210_234320` run.

Training uses seed 2, 5,000 fresh directed ER graphs per epoch with **8–48 nodes**,
batch 8, AdamW, cosine LR 1e-3 to 1e-5 with 10% warmup, EMA 0.999, StableMax
loss, **24 ± 6 training iterations**, and truncation length 2. Validation and
test retain the original 8–16-node seed-0 dataset and a 16-step evaluation limit.

On the same test graphs, at **16 inference steps**:

| Graph accuracy | Original Deep (trained on 8–24) | This model (trained on 8–48) |
|---|---:|---:|
| Test, 8–16 nodes | 99.5% | 99.5% |
| OOD mean, 49–100 nodes | 55.3% | **78.3%** |
| 81–100 nodes | 32.0% | **66.5%** |

The common OOD mean equally weights 49–56, 57–64, 65–80 and 81–100 nodes,
with 2,000 graphs per range (evaluation seed 2026). Sizes 25–48 are **not OOD**
for this model. At 24 steps the OOD mean is 78.7%; longer budgets do not help.
This is a single training seed. Training graph sizes and iteration/update budgets
both changed, so their contributions are not isolated. The checkpoint was not
selected using OOD scores; the recommendation compares validation-selected models
on the existing evaluation benchmark and is not an independent final holdout claim.

Files include [`metadata.json`](experiments/train8-48_20epochs_seed2/metadata.json) with
source/export SHA256 hashes, [`training.json`](experiments/train8-48_20epochs_seed2/training.json)
with the recipe, and [`evaluation.json`](experiments/train8-48_20epochs_seed2/evaluation.json)
with results for 16, 24, 32, 48, 64, 80 and 96 steps. Full optimizer checkpoints
remain on team storage and in the local ignored `checkpoints/` directory.

```python
from sssp_model import load_model

model = load_model("experiments/train8-48_20epochs_seed2")
# output = model(batch, max_steps=16)
```

## Earlier published one-layer model

The earlier selected model is the improved-recipe run **`local-improved_20ep-seed2`**
(now named `size_variants/base/seed2`, which has identical weights),
`best.pt`, epoch **18** of 20, selected by validation graph accuracy. It has the
same architecture as run 4591: 13,537 parameters, node/pair widths 32/8, one RT
layer, four heads and a 16-iteration budget. It was trained on one RTX 2060 with
the improved recipe from the [training guide](../docs/training.md#improved-training-recipe):
cosine LR (warmup 0.1, LR 0.001 to 0.00001), EMA 0.999, fresh directed ER graphs
each epoch with 8-24 vertices, iteration jitter 6, seed 2, 20 epochs. Validation
and test used `er_5000_eval1000_8-16_seed0` (the cluster default dataset).

Graph accuracy at 16 iterations, compared with the previous published model
(run 4591). Probes use 256 fresh graphs per size range, generator seed 777:

| Split | Run 4591 | This model |
|---|---:|---:|
| Validation, 8-16 vertices | 95.2% | 98.9% |
| Test, 8-16 vertices | 94.0% | 99.0% |
| OOD test, 20-24 vertices* | 73.5% | 93.5% |
| Probe, 28-32 vertices | 49.2% | 87.1% |
| Probe, 40-48 vertices | 25.8% | 67.2% |
| Probe, 56-64 vertices | 9.0% | 39.1% |

\*This model trained on up to 24 vertices, so 20-24 is not out of distribution
for it; use the larger probes for size generalisation. These are single-seed
results; the test and probe scores did not select the epoch. The same recipe
gave 97.8-99.0% test graph accuracy over seeds 0-2, and the larger-graph scores
vary more between seeds. Run 4591 remains in Git history (commit `e58cffc`).

### Size-generalisation sweep

To decide whether to keep this model, 33 checkpoints were compared on 2,000
fresh directed ER graphs per size range (generator seed 2026, not used for
training or earlier selection). The checkpoints were run 4591, `best.pt` and
`last.pt` of the six improved-recipe runs (10 and 20 epochs, seeds 0-2), and
every epoch of a warm-restart continuation of this run (`--restart-lr 3e-4`,
epochs 21-40). The table shows graph accuracy at 16 iterations; the OOD mean
averages the seven ranges above the 24-vertex training maximum:

| Checkpoint | Test 8-16 | 25-32 | 33-40 | 41-48 | 49-56 | 57-64 | 65-80 | 81-100 | OOD mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **This model (20 epochs, seed 2, epoch 18)** | **99.0%** | 87.0% | **77.2%** | 64.4% | 55.2% | 42.3% | **24.8%** | **10.2%** | **51.6%** |
| Warm restart, epoch 28 | 98.3% | 83.5% | 75.2% | **65.5%** | **57.7%** | **44.0%** | 24.4% | 8.8% | 51.3% |
| Warm restart, epoch 25 (its `best.pt`) | 98.7% | 83.0% | 73.5% | 63.1% | 56.6% | 40.4% | 21.5% | 7.3% | 49.3% |
| Same run, epoch 20 (`last.pt`) | 99.0% | 87.1% | 75.8% | 63.9% | 52.4% | 36.2% | 19.2% | 7.2% | 48.8% |
| Best other seed (20 epochs, seed 1, epoch 20) | 97.3% | 82.9% | 69.7% | 54.6% | 42.6% | 28.7% | 16.4% | 5.5% | 42.9% |
| Warm restart, epochs 30-40 | 98.1-99.0% | | | | | | | | 31.1-41.0% |
| Run 4591 (previous model) | 94.0% | 54.6% | 37.4% | 22.5% | 14.5% | 7.5% | 3.4% | 0.3% | 20.0% |

This model ranks first. Epoch 28 is a statistical tie on the OOD mean but is
worse in distribution (98.3% test, 90.9% vs 93.4% on 20-24 vertices). The warm
restart lowered accuracy on large graphs after epoch 29 while validation stayed
at 98-99%. Validation on 8-16 vertices therefore does not track size
generalisation. Per-vertex predecessor accuracy stays at about 98% on the OOD
ranges, so graph accuracy falls mainly because larger graphs have more vertices
that must all be correct. Reproduce or extend the sweep (results are cached per
checkpoint):

```bash
python scripts/ood_sweep.py models/size_variants/base/seed2/best.pt models/run4591/best.pt \
    checkpoints/improved*/seed*/best.pt checkpoints/improved*/seed*/last.pt \
    checkpoints/improved_40ep_restart_saved/seed2/epoch_*.pt \
    --test datasets/er_5000_eval1000_8-16_seed0/test.pt --out checkpoints/comparison/ood_sweep.json
```

Included files:

- `size_variants/base/seed2/best.pt`: the selected inference package, 62.0 KiB.
- `size_variants/base/seed2/metadata.json`: configuration, validation scores and
  source/export SHA256 checksums.
- `size_variants/<variant>/seed<N>/`: exports of the model-size variant runs
  (`base`, `deep` for seeds 0-2; `wide`, `wide-deep` for seed 2). See
  [size_variants/README.md](size_variants/README.md).

## Export the selected checkpoint

Run from the repository root. Train with the improved recipe (seed 2, 20 epochs),
then export its validation-selected checkpoint:

```bash
python scripts/train_fprm.py --data datasets/er_5000_eval1000_8-16_seed0     --out checkpoints/improved_20ep/seed2 --device cuda --epochs 20 --batch-size 8     --dim 32 --pair-dim 8 --num-heads 4 --num-layers 1 --max-iter 16 --eval-max-iter 16     --n-backwards 2 --seed 2 --lr 0.001 --lr-scheduler cosine --ema 0.999     --fresh-train --train-n-max 24 --iter-jitter 6

python scripts/export_weights.py --checkpoint checkpoints/improved_20ep/seed2/best.pt     --out models/size_variants/base/seed2 --run-id local-improved_20ep-seed2     --expected-sha256 9d62d828bd8c923e799f1a674842a6e20e7b3b96fbeaae40d6462ae5db6b19c4
```

The expected source hash is that of the exported training checkpoint.
Export validates model shapes, finite values and lossless reloading.
It creates `best.pt` and `metadata.json` in the `--out` folder, which record the
exported file's checksum, size, configuration and source provenance. Existing
exports are not overwritten. Only load trusted full training checkpoints during
export. This small model can be stored directly in Git; no Git LFS is required.

## Load for inference

```python
import torch
from sssp_model import load_model

model = load_model("size_variants/base/seed2")      # any name from the table above

# batch is produced by sssp_data.collate_padded.
with torch.no_grad():
    output = model(batch, max_steps=16)
```

Use the original full `best.pt` or `last.pt` for training resume, rather than this
inference export. Keep one selected export per model; historical versions remain
available through Git history. Checkpoints and datasets should not be force-added.
