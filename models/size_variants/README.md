# Model-size variant exports

Inference exports of the validation-selected `best.pt` of each model-size variant
run. The runs and the comparison of these models are described in
[docs/training.md](../../docs/training.md#model-size-variants). Each run used the
improved recipe of `base/seed2` (20 epochs, cosine LR, EMA 0.999, fresh 8-24 vertex
graphs, 16 loop iterations with jitter 6) on one RTX 2060, and only the size and
seed changed. The sweep results are in `results/size_variants/`.

| Directory | Node / pair width | RT layers / heads | Parameters | Epoch | Val graph_acc | OOD mean (16 it.) |
|---|---|---|---:|---:|---:|---:|
| `base/seed0` | 32 / 8 | 1 / 4 | 13,537 | 15 | 98.6% | 33.2% |
| `base/seed1` | 32 / 8 | 1 / 4 | 13,537 | 12 | 98.1% | 42.1% |
| `base/seed2` | 32 / 8 | 1 / 4 | 13,537 | 18 | 98.9% | 51.6% |
| `deep/seed0` | 32 / 8 | 2 / 4 | 24,529 | 19 | 99.0% | 50.1% |
| `deep/seed1` | 32 / 8 | 2 / 4 | 24,529 | 18 | 99.3% | 65.1% |
| `deep/seed2` | 32 / 8 | 2 / 4 | 24,529 | 19 | 99.4% | 68.2% |
| `wide/seed2` | 64 / 8 | 1 / 4 | 46,817 | 20 | 98.8% | 56.9% |
| `wide-deep/seed2` | 64 / 8 | 2 / 4 | 84,497 | 16 | 99.3% | 57.5% |
| `deep-1h/seed2` | 32 / 8 | 2 / 1 | 24,529 | 16 | 99.4% | 44.8% |
| `wide-1h/seed2` | 64 / 8 | 1 / 1 | 46,817 | 19 | 98.7% | 42.7% |

`base/seed2` is the improved-recipe model that used to be published as
`models/fprm_sssp` (run `local-improved_20ep-seed2`, same weights; that copy was
removed, see Git history). Each directory holds `best.pt` (weights, configuration, epoch and
validation metadata; no optimizer, scheduler or RNG state) and `metadata.json`
(configuration, scores and SHA256 checksums). Load them as described in
[models/README.md](../README.md#load-for-inference). Exports were made with:

```bash
python scripts/export_weights.py --checkpoint checkpoints/size_variants/<variant>/seed<N>/best.pt \
    --out models/size_variants/<variant>/seed<N> --run-id local-size_variants-<variant>-seed<N>
```
