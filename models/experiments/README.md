# Additional trained models

Folder names identify training node range, total training epochs and seed. All three models use 4 heads, 2 RT layers, ReLU, node/pair widths 32/8 and 24,529 parameters. These are validation-selected inference exports; optimizer/RNG state stays in the original training checkpoints.

| Folder | Completed epochs | Selected checkpoint epoch | Training steps |
|---|---:|---:|---:|
| [train25-42_20epochs_seed2](train25-42_20epochs_seed2/best.pt) | 20 | 18 | 24 ± 6 |
| [train8-100_20epochs_seed2](train8-100_20epochs_seed2/best.pt) | 20 | 19 | 32 ± 6 |
| [train8-48_50epochs_seed2](train8-48_50epochs_seed2/best.pt) | 50 | 40 | 24 ± 6 |

Each folder contains:

- `best.pt`: exported weights and model configuration; load with `weights_only=True`.
- `metadata.json`: validation scores, parameter count and source/export SHA256 hashes.
- `training.json`: full recorded training recipe.
- `evaluation.json`: available recorded evaluation results, including source filenames and settings.

Total epochs in the folder name describe the training budget, not the selected checkpoint epoch. The 50-epoch model uses a cosine horizon of 50 epochs with five epochs warmup; 20-epoch models use a horizon of 20 with two epochs warmup. All use 5,000 fresh ER graphs per epoch, batch 8, seed 2 and EMA 0.999.

**Validation/checkpoint selection:** 25–42 nodes for `train25-42_20epochs_seed2`; 8–16 nodes for the two other models. All checkpoint selection uses 16 inference steps.

**OOD definitions:** smaller than 25 and larger than 42 for the 25–42 model; larger than 48 for the 8–48 model; larger than 100 for the 8–100 model. Do not compare averages over different OOD ranges. These are single-seed experiments and differ in training computation. The 8–100 evaluation currently includes only 16/24/32/48 inference steps; missing budgets are not claimed as evaluated.

The new 8–100/50-epoch model is not included until its checkpoint is downloaded. `train8-48_20epochs_seed2` (formerly `models/fprm_sssp_train8-48_seed2`) is the 20-epoch
run of the 8–48 recipe; it is not yet listed in `index.json`.

```python
import torch
from sssp_model import FPRMConfig, GraphFPRM

package = torch.load("models/experiments/train8-48_50epochs_seed2/best.pt",
                     map_location="cpu", weights_only=True)
model = GraphFPRM(FPRMConfig(**package["config"])).eval()
model.load_state_dict(package["model"])
```
