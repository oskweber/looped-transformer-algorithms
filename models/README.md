# Published model weights

Only validation-selected model exports belong here. Full training checkpoints
remain in git-ignored `checkpoints/` or team storage. Exported packages contain
weights, the architecture configuration, epoch and validation metadata; they
omit optimizer, scheduler and RNG state and are intended for inference/evaluation.

The current selected model is run **4591**, `best.pt`, epoch **7**, selected by
validation graph accuracy. Its known configuration has 13,537 parameters,
node/pair widths 32/8, one RT layer, four heads and a 16-iteration budget.
Its reported graph accuracy is 95.2% validation, 94.0% test and 73.5% OOD.
These are single-seed results; test scores did not select the epoch.

Included files:

- `fprm_sssp/best.pt`: the selected inference package, 61.2 KiB.
- `fprm_sssp/metadata.json`: configuration, validation scores and source/export
  SHA256 checksums. The source hash matches the checkpoint recorded by job 4610.

## Export the selected checkpoint

Run on the laptop, from the repository root:

```bash
mkdir -p checkpoints/cluster_4591
scp rawald@student-cluster.inf.ethz.ch:/work/courses/dl/team-24/runs/rawald/lrplateau_eval1000_4591/best.pt \
    checkpoints/cluster_4591/best.pt

python scripts/export_weights.py --checkpoint checkpoints/cluster_4591/best.pt \
    --out models/fprm_sssp --run-id 4591 \
    --expected-sha256 91f568a1a1fbad835f96be79ce0839475c72be5ad38b83892b47603e9337133b
```

The expected source hash was recorded by analysis job 4610 for this exact
checkpoint. Export validates model shapes, finite values and lossless reloading.
It creates `models/fprm_sssp/best.pt` and `metadata.json`, which records the
exported file's checksum, size, configuration and source provenance. Existing
exports are not overwritten. Only load trusted full training checkpoints during
export. This small model can be stored directly in Git; no Git LFS is required.

## Load for inference

```python
import torch
from sssp_model import FPRMConfig, GraphFPRM

package = torch.load("models/fprm_sssp/best.pt", map_location="cpu", weights_only=True)
model = GraphFPRM(FPRMConfig(**package["config"]))
model.load_state_dict(package["model"])
model.eval()

# batch is produced by sssp_data.collate_padded.
with torch.no_grad():
    output = model(batch, max_steps=16)
```

Use the original full `best.pt` or `last.pt` for training resume, rather than this
inference export. Keep one selected export per model; historical versions remain
available through Git history. Checkpoints and datasets should not be force-added.
