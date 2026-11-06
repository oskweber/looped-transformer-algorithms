# Which Algorithms Do Looped Transformers Learn?

ETH Deep Learning 2026 project. We train a looped Relational Transformer (adapted to FPRM) on single-source
shortest paths (SSSP), then try to find out which algorithm it learns (Dijkstra, Bellman-Ford, …).

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux: source .venv/bin/activate
pip install -r requirements.txt   # CPU-only torch: add --index-url https://download.pytorch.org/whl/cpu
pytest tests/
```

## Files

| Path | Contents |
|---|---|
| `sssp_data/graphs.py` | Random graph generators. Currently Erdős–Rényi `sample_er_graph` (directed or undirected, Uniform(1e-3, 1] weights). New families go in `GRAPH_FAMILIES`. |
| `sssp_data/labels.py` | Label computation: `dijkstra` (dist, predecessor, settle order), `bellman_ford_trace` (per-iteration distances and predecessors), `hop_counts`, and `make_example`, which builds one record. |
| `sssp_data/dataset.py` | `ShortestPathDataset` (a saved `.pt` file or a list of records), `RandomShortestPathDataset` (generated on the fly, reproducible per index), and `collate_padded` (pads a batch to its max n). |
| `scripts/make_dataset.py` | CLI that writes `train/val/test/test_ood.pt` and `config.json`. |
| `tests/test_labels.py` | Checks labels against networkx, Bellman-Ford/Dijkstra consistency, and padding. |

## Generating data

```bash
python scripts/make_dataset.py --num 10000 --out datasets/er_8-32            # directed ER, n in [8,32], p in {0.1,0.2,0.3}
python scripts/make_dataset.py --num 10000 --undirected --p 0.15 0.3 --out datasets/er_undir
```

The OOD test split uses n in [48, 64] by default (`--ood-n-min/--ood-n-max`). `datasets/` is git-ignored.

```python
from torch.utils.data import DataLoader
from sssp_data import ShortestPathDataset, RandomShortestPathDataset, collate_padded

train = ShortestPathDataset("datasets/er_8-32/train.pt")
# or: train = RandomShortestPathDataset(10**7, n_min=8, n_max=32, ps=[0.1, 0.2, 0.3], seed=0)
loader = DataLoader(train, batch_size=64, shuffle=True, collate_fn=collate_padded)
```

## Label conventions

- `pred[v] = u` means the predecessor of v on its shortest path from the source s is u. This is the target of row v
  of the model's n×n logit matrix `M[v, :]`. `pred[s] = s`.
- Vertices unreachable from s: `pred[v] = v`, `dist[v] = inf`, `reachable[v] = False`. Mask these out of the loss.
- Weights are continuous, so shortest paths are unique almost surely. Ties are broken towards the lower index.

### Record schema (one graph; `collate_padded` adds a batch dim B and pads n → N, trace length → K)

| Key | Shape / type | Meaning | Padding in batch |
|---|---|---|---|
| `n`, `source`, `hop_depth` | int | size, source vertex, h = max hops of a shortest path | – |
| `adj` | (n, n) bool | `adj[u, v]`: edge u → v | False |
| `weight` | (n, n) float | weight of u → v, 0 if no edge | 0 |
| `pred` | (n,) long | predecessor label | -100 (`IGNORE_INDEX`) |
| `dist` | (n,) float | shortest distance (inf if unreachable) | 0 |
| `reachable` | (n,) bool | v reachable from s | False |
| `hops` | (n,) long | edges on v's shortest path (-1 unreachable) | -1 |
| `dijkstra_order` | (n,) long | rank at which Dijkstra settles v (-1 unreachable) | -1 |
| `bf_dist`, `bf_pred` | (h+1, n) | synchronous Bellman-Ford after k = 0..h iterations (best path with ≤ k edges) | final row repeated; padded vertices 0 / -100 |
| `p`, `directed` | float, bool | generation parameters | – |

The batch also contains `node_mask` (B, N), which is True for real vertices.

## Looped model (FPRM)

`sssp_model.GraphFPRM` adds a shared, pre-norm Relational Transformer block,
the upstream FPRM fixed-point solver, and a predecessor decoder for these batches.
The existing RT implementation and data code are unchanged.

```bash
python scripts/train_fprm.py --data datasets/er_8-32 --out checkpoints/first_run
```

See [docs/fprm.md](docs/fprm.md) for a small runnable example, model equations,
truncated training, intermediate states, and the upstream source and adaptations.
