# Which Algorithms Do Looped Transformers Learn?

**ETH Deep Learning 2026 project**

We investigate what algorithmic behaviour a looped Relational Transformer learns when trained to solve the **single-source shortest-path (SSSP)** problem. Given a weighted graph and a source vertex, the model predicts a shortest-path predecessor for every reachable vertex. We then analyse its intermediate predictions and latent states to investigate whether its computation resembles classical algorithms such as Dijkstra or Bellman–Ford.

> **Task in one sentence:** input a weighted graph and a source node; output the predecessor tree encoding shortest paths from that source to all reachable nodes.

## Contents

- [Problem formulation](#problem-formulation)
- [Model overview](#model-overview)
- [Graph representation](#graph-representation)
- [Relational Transformer and looping](#relational-transformer-and-looping)
- [Prediction and training](#prediction-and-training)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Generate datasets](#generate-datasets)
- [Train and evaluate](#train-and-evaluate)
- [Inspect intermediate computation](#inspect-intermediate-computation)
- [Configuration](#configuration)
- [Notes and limitations](#notes-and-limitations)
- [References](#references)

## Problem formulation

The input is a directed or undirected weighted graph

$$
G=(V,E,w)
$$

and a source vertex $s$. For every vertex $v$ reachable from $s$, the shortest-path problem asks for a path from $s$ to $v$ with minimum total edge weight:

$$
 d(s,v)=\min_{P:s\leadsto v}\sum_{(u,z)\in P}w(u,z).
$$

This project predicts the **single-source shortest-path tree**. Its target for each vertex is the predecessor on a shortest path from the source:

$$
\text{pred}(v)=\text{the vertex immediately before }v\text{ on a shortest path from }s.
$$

Following predecessor pointers backwards from any reachable destination reconstructs its shortest path. By convention, `pred[source] = source`. Unreachable vertices are excluded from the training loss and use themselves as their stored predecessor label.

## Model overview

The model is `sssp_model.GraphFPRM`. It combines:

1. **Graph encoders**, which turn source information and pairwise edge information into learned node and pair representations.
2. **Relational Transformer (RT) layers**, which let each node attend to all real vertices while conditioning attention on pair representations. The layers also update the pair representations.
3. **Fixed-point / looped computation (FPRM)**, which repeatedly applies a shared block of RT layers to the latent node and pair states, using residual scaling and a per-graph stopping criterion.
4. **A predecessor decoder**, which scores every candidate predecessor for every vertex.

The high-level data flow is:

```text
Weighted graph + source vertex
              │
       ┌──────┴──────┐
       │             │
   Node encoder   Pair encoder
       │             │
   node states    pair states
       └──────┬──────┘
              │
   Shared Relational Transformer block
       (node and pair states updated)
              │
       Fixed-point iteration
       (repeat shared block)
              │
      Predecessor decoder
              │
   predecessor scores for each vertex
```

The implementation is a graph adaptation of FPRM: it uses the project's Relational Transformer and graph-specific node/pair states, rather than the original puzzle-token architecture. See [`docs/fprm.md`](docs/fprm.md) for the detailed equations, solver behaviour, training details, and upstream changes.

## Graph representation

For a batch padded to `N` vertices, the model uses two latent streams:

- Node states `x`: shape `(B, N, dim)`.
- Ordered-pair states `p`: shape `(B, N, N, pair_dim)`.

### Node input features

Each vertex receives one binary input feature:

$$
f_i^{node}=\mathbb{1}[i=s].
$$

Thus the model is told which vertex is the source. There is no destination feature because the task predicts the predecessor tree for **all** reachable destinations, not a path to one specified target. A learned linear encoder maps this scalar feature to the node embedding `x_i`.

### Pair input features

Each ordered pair `(i, j)` receives three features:

$$
f_{ij}^{pair}=\left[A_{ji},\;w_{ji},\;\mathbb{1}[i=j]\right].
$$

Here `A[i, j]` indicates whether the directed edge `i → j` exists, and `w[i, j]` is its weight. The diagonal indicator identifies self-pairs. A learned linear encoder maps these three features to `p[i, j]`.

**Orientation convention:** `p[i, j]` describes the potential message from sender `j` to receiver `i`. The input adjacency and weight matrices are transposed when constructing pair features to match this convention. For a missing edge, the existence feature is zero; its stored weight is also zero. The explicit existence feature is necessary because a valid edge may itself have weight zero.

## Relational Transformer and looping

### Relationship-aware attention

In ordinary self-attention, queries, keys, and values are computed from node representations. Here, each pair representation also contributes. In the implementation, separate projections are added:

$$
q_{ij}=W_Qx_i+U_Qp_{ij},\qquad
k_{ij}=W_Kx_j+U_Kp_{ij},
$$

$$
v_{ij}=W_Vx_j+U_Vp_{ij}.
$$

Attention scores are computed for each receiver-sender pair and normalised over sender vertices:

$$
\alpha_{ij}=\text{softmax}_{j}
\left(\frac{q_{ij}^{\top}k_{ij}}{\sqrt{d_h}}\right),
\qquad
x_i'=\sum_j\alpha_{ij}v_{ij}.
$$

The attention is **not restricted to existing graph edges**: every pair of real vertices can participate. Instead, the pair embedding tells the model whether a direct edge exists and, if so, its weight. This allows the model to learn how graph relationships should affect information exchange without using the adjacency matrix as an attention mask.

### Pair-state updates

Pair states are updated as well as node states. For each ordered pair, the pair-update network receives the current pair state, its reverse pair state, and the two updated node states. Schematically:

$$
p_{ij}'=\text{PairUpdate}(p_{ij},p_{ji},x_i',x_j').
$$

Consequently, pair states can develop contextual information during repeated computation; they are not simply fixed copies of the original edge weights. The exact residual and normalisation operations are described in [`docs/fprm.md`](docs/fprm.md).

### Looped fixed-point computation

The model applies a shared block containing `num_layers` Relational Transformer layers repeatedly. The block parameters are reused between iterations; increasing the iteration budget therefore does not add a new set of Transformer parameters at every step.

Writing the combined node and pair state as `z`, one iteration can be viewed as

$$
z^{(k+1)}=F_\theta(z^{(k)};G),
$$

where the graph input is injected into the state and `F` is the shared RT computation. The FPRM solver uses damping and monitors a relative residual to decide when each graph has stabilised or when the iteration budget has been exhausted. A fixed point means the latent state has stopped changing substantially under the learned update; it does **not** by itself mean that the predicted shortest paths are correct.

## Prediction and training

### Predecessor decoder

For each vertex `v` and candidate predecessor `u`, the decoder reads the two node states and the corresponding pair state, then outputs a scalar score:

$$
M[v,u]=\text{Decoder}(x_v,x_u,p_{v,u}).
$$

The predicted predecessor is

$$
\widehat{\text{pred}}(v)=\arg\max_u M[v,u].
$$

The output is therefore an `N × N` predecessor-score matrix (or `(B, N, N)` for a batch). There is no distance-prediction head. Candidate predecessor columns corresponding to padded vertices are masked; self is a valid candidate, which supports the source and unreachable-node conventions.

### Supervision

The dataset generator computes reference shortest-path labels using Dijkstra's algorithm. The loss supervises the final predecessor label for every reachable, non-padding vertex. StableMax is the default probability transform; ordinary softmax cross-entropy is also available. Training can supervise intermediate loop outputs in chunks (`n_backwards` iterations per optimiser update), using truncated backpropagation through the repeated computation.

Bellman-Ford traces, Dijkstra settle order, distances, and hop counts are generated as **analysis/evaluation metadata**. They are not fed into the model and are not used as targets by the training loss. This makes it possible to compare the model's intermediate behaviour with classical algorithm traces without directly teaching it those traces.

## Repository structure

| Path | Purpose |
|---|---|
| `sssp_data/graphs.py` | Random weighted graph generation (currently Erdős–Rényi). |
| `sssp_data/labels.py` | Dijkstra labels, Bellman–Ford traces, hop counts, and example construction. |
| `sssp_data/dataset.py` | Saved and on-the-fly datasets; padded batch collation. |
| `scripts/make_dataset.py` | Generate train, validation, in-distribution test, and OOD test splits. |
| `sssp_model/rt.py` | Relational attention and Relational Transformer implementation. |
| `sssp_model/fprm.py` | Graph encoders, RT/FPRM integration, pair updates, and predecessor decoder. |
| `sssp_model/_fixed_point.py` | Fixed-point solver adapted from upstream FPRM. |
| `sssp_model/loss.py` | Predecessor prediction loss. |
| `scripts/train_fprm.py` | Training and evaluation entry point. |
| `sssp_model/hooked.py` | `HookedGraphFPRM`: the model with hook points for caching and interventions. |
| `sssp_data/probe_graphs.py` | Small hand-made graphs for probing the trained model. |
| `interpretability/` | Plots, attention inspection, edge-weight sweeps, and activation patching. |
| `probes/` | Linear probes on the per-iteration node states. |
| `scripts/ood_sweep.py` | Rank checkpoints on fresh graphs of increasing size (size generalisation); results in [`models/README.md`](models/README.md#size-generalisation-sweep). |
| `tests/` | Tests for labels, masking, model behaviour, and solver integration. |
| `docs/fprm.md` | Detailed model equations, solver details, training, and adaptation notes. |
| `docs/interpretability.md` | Interpretability tools, how to run them, and findings so far. |
| `docs/integration.md` | What the `integrate/unify` merge changed, model names, and how to load models. |
| `docs/images/` | Architecture diagrams. |

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the tests from the repository root:

```bash
python -m pytest tests/
```

For a CPU-only PyTorch installation, follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) and choose the CPU build before installing the remaining requirements.

## Generate datasets

Generate directed Erdős–Rényi graphs with 8–32 vertices for training and in-distribution validation/test, plus an out-of-distribution (OOD) test split with 48–64 vertices:

```bash
python scripts/make_dataset.py --num 10000 --out datasets/er_8-32
```

Generate undirected graphs instead:

```bash
python scripts/make_dataset.py --num 10000 --undirected --p 0.15 0.3 --out datasets/er_undir
```

The generator writes `train.pt`, `val.pt`, `test.pt`, `test_ood.pt`, and `config.json` into the output directory. Dataset files are intended to remain local and `datasets/` is git-ignored. Use `--n-min`, `--n-max`, `--ood-n-min`, `--ood-n-max`, `--p`, `--num-eval`, and `--seed` to control graph sizes, densities, split sizes, and reproducibility. Run `python scripts/make_dataset.py --help` for all options.

## Train and evaluate

For local GPU and ETH Student Cluster setup, parameters, logs, checkpoint resume,
and the group workflow, see the concise [Training quickstart](docs/training.md).
Start a small local run with:

```bash
bash scripts/train_local.sh
```

On the ETH cluster, one batch file covers the whole workflow:

```bash
mkdir -p logs
sbatch --account=dl_jobs scripts/cluster.sbatch train
sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch evaluate
sbatch --account=dl_jobs --time=00:10:00 scripts/cluster.sbatch analyze
```

Training defaults to our 5,000-graph, 16-iteration model with a validation-driven
learning-rate scheduler. Evaluation and analysis default to the published best
weights. See the [training guide](docs/training.md) for setup and overrides.

From the repository root:

```bash
python scripts/train_fprm.py --data datasets/er_8-32 --out checkpoints/first_run
```

The training script evaluates on the validation split after each epoch. It saves `last.pt` for resume and `best.pt` for the highest validation graph accuracy (predecessor accuracy breaks ties; exact ties retain the earlier epoch). Both contain model weights, configuration, optimiser state, epoch, arguments, and RNG state. Final `test.pt` and `test_ood.pt` evaluation uses `best.pt`. Run metadata, metrics and timings are also saved. Choose a new or empty output directory for each new run. Use `--resume path/to/last.pt --epochs TOTAL` to continue; see the quickstart for resume and iteration-budget diagnostics.

A small CPU smoke test is useful to check the pipeline before a longer run:

```bash
python scripts/make_dataset.py --num 32 --num-eval 8 --n-min 3 --n-max 6 \
    --ood-n-min 7 --ood-n-max 9 --out datasets/smoke
python scripts/train_fprm.py --data datasets/smoke --out checkpoints/smoke \
    --epochs 1 --batch-size 4 --dim 16 --pair-dim 8 --num-heads 2 \
    --num-layers 1 --max-iter 4 --n-backwards 2 --device cpu
```

Reported metrics:

- `pred_acc`: accuracy over reachable, real vertices.
- `graph_acc`: fraction of graphs for which all evaluated predecessor predictions are correct.
- `converged`: fraction of graphs whose latent-state residual met the fixed-point threshold. This is **not** prediction accuracy.
- `mean_steps`: mean number of RT-block applications per graph.
- `mean_residual` / `max_residual`: mean / maximum final relative latent-state residual over graphs.
- `mean_path_excess` / `mean_relative_path_excess`: extra reconstructed path cost versus the optimum, averaged over valid reachable non-source paths (relative value `0.05` means 5%).
- `valid_path_rate`: coverage of those cost means; invalid paths are counted separately.
- `mean_path_excess_nonoptimal`: extra cost averaged only over valid nonoptimal paths. Additional cost statistics and denominators are documented in the [training guide](docs/training.md#reading-the-metrics).

## Inspect intermediate computation

For analysis, the model can return intermediate states and predictions:

```python
import torch
from torch.utils.data import DataLoader
from sssp_data import ShortestPathDataset, collate_padded
from sssp_model import FPRMConfig, GraphFPRM

checkpoint = torch.load(
    "checkpoints/first_run/best.pt", map_location="cpu", weights_only=False
)
model = GraphFPRM(FPRMConfig(**checkpoint["config"]))
model.load_state_dict(checkpoint["model"])
model.eval()

loader = DataLoader(
    ShortestPathDataset("datasets/er_8-32/test.pt"),
    batch_size=4,
    collate_fn=collate_padded,
)
batch = next(iter(loader))

with torch.no_grad():
    result = model(batch, return_trace=True)

pred = result["logits"].argmax(dim=-1)  # predicted predecessor for each vertex
steps = result["steps"]                # iterations used by each graph
converged = result["converged"]        # residual-based stopping indicator
first_step = result["trace"][0]        # state after the first iteration
node_states = first_step["node_states"]
pair_states = first_step["pair_states"]
```

Trace entries can be compared with the stored `bf_pred`, `bf_dist`, `hops`, and `dijkstra_order` metadata to study how predictions and representations evolve. Use `return_trace=False` for normal training/evaluation because storing every intermediate state consumes additional memory. See [`docs/fprm.md`](docs/fprm.md) for details about fixed iteration runs and trace semantics.

For hooks, plots, probes, and patching, see [`docs/interpretability.md`](docs/interpretability.md).

## Configuration

The main training options are:

| Argument | Default | Meaning |
|---|---:|---|
| `--dim` | 64 | Node-state dimension. |
| `--pair-dim` | 16 | Pair-state dimension. |
| `--num-heads` | 4 | Relational attention heads. `dim` must be divisible by this value. |
| `--num-layers` | 2 | RT layers inside one shared loop block. |
| `--max-iter` | 32 | Maximum RT-block applications. |
| `--n-backwards` | 4 | Iterations per truncated-backpropagation training chunk. |
| `--fp-thresh` | 1e-3 | Relative residual threshold for fixed-point stopping. |
| `--loss` | `stablemax` | Loss probability transform: `stablemax` or `softmax`. |
| `--degree-normalize` | off | Optional incoming-degree normalisation of vertex losses. |
| `--batch-size` | 16 | Training/evaluation batch size. |
| `--lr` | 1e-3 | AdamW learning rate. |
| `--seed` | 0 | PyTorch training seed. |
| `--device` | auto | CUDA when available, otherwise CPU. |

Run `python scripts/train_fprm.py --help` for the full list. Defaults are starting points, not claimed optimal hyperparameters.

## Notes and limitations

- The current graph generator implements Erdős–Rényi graphs. Other graph families can be added through the graph-family registry.
- The generated edge weights are positive (sampled from a continuous interval), so Dijkstra is an appropriate reference algorithm for the generated data.
- The model predicts predecessors, not shortest-path distances. A correct-looking fixed point is not necessarily a correct solution.
- Pair states have shape proportional to \(N^2\), so memory and compute grow quadratically with the number of vertices (in addition to attention computation).
- The model's all-pairs attention is not adjacency-masked. Missing edges are represented as pair features rather than preventing attention between the corresponding vertices.
- The project investigates whether algorithm-like behaviour emerges; it does not hard-code Dijkstra or Bellman–Ford into the model's forward pass.

## References

- Battaglia et al., [*Relational Inductive Biases, Deep Learning, and Graph Networks*](https://arxiv.org/abs/1806.01261), 2018.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017.
- Upstream [FPRM implementation](https://github.com/nilskiKonjIzDunava/fprm/tree/dev/training), revision `4fd7ab116b1361c4fb040b26b270f19a3d5319b4`; see [`third_party/FPRM_LICENSE`](third_party/FPRM_LICENSE) for the included license notice.
- See [`docs/fprm.md`](docs/fprm.md) for the exact upstream paper citation and a detailed description of the graph adaptation.
