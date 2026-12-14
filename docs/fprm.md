# FPRM for shortest paths

`sssp_model.GraphFPRM` connects the existing SSSP batches to a looped Relational
Transformer. The data generator and the Relational Transformer (`sssp_model/rt.py`, formerly
`scripts/RT.py`) are unchanged.

## Run it

Use Python 3.10 or newer and install `requirements.txt` in a virtual environment.
If using an older PyTorch build such as 2.0, install `numpy<2` in that environment;
its NumPy bridge does not support NumPy 2.

From the repository root:

```bash
python scripts/make_dataset.py --num 1000 --out datasets/er_small
python scripts/train_fprm.py --data datasets/er_small --out checkpoints/first_run
```

For a quick CPU check, use a smaller dataset and model:

```bash
python scripts/make_dataset.py --num 32 --num-eval 8 --n-min 3 --n-max 6 \
    --ood-n-min 7 --ood-n-max 9 --out datasets/smoke
python scripts/train_fprm.py --data datasets/smoke --out checkpoints/smoke \
    --epochs 1 --batch-size 4 --dim 16 --pair-dim 8 --num-heads 2 \
    --num-layers 1 --max-iter 4 --n-backwards 2 --device cpu
```

Training prints validation metrics after each epoch, then evaluates `test.pt`
and `test_ood.pt` if present. Accuracy includes the source and excludes
unreachable and padded vertices, as specified by the existing label conventions.
Graph accuracy requires all those predecessor predictions to be correct.
`converged` is the fraction passing the latent-state threshold, not accuracy.

`last.pt` stores the latest model, configuration, optimizer state and arguments.
`best.pt` retains the highest validation graph accuracy, breaking ties by
predecessor accuracy and retaining the earlier epoch on exact ties. Final test
evaluation uses `best.pt`. Choose a new output folder for each new run, or resume
its `last.pt`. See [training instructions](training.md) for resume and evaluation sweeps.
The script runs on CPU or CUDA without Hydra, W&B, FlashAttention or extra packages.
The defaults are a starting configuration, not tuned experimental settings.

## What happens in one iteration?

The state consists of node vectors `x[B,N,D]` and ordered-pair vectors
`p[B,N,N,Dp]`. One shared block of `num_layers` RT layers is applied repeatedly.
Increasing the loop budget does not add parameters.

1. Encode the graph. A node receives a source indicator. A pair `(i,j)` receives
   the presence and weight of the edge **j → i**, plus a self-pair indicator.
   This orientation matches receiver `i`, sender `j` in relational attention.
2. Mix the current state with these input embeddings.
3. Apply relational attention, a node feed-forward network, a local pair update,
   and a pair feed-forward network. Each sublayer uses RMS pre-norm and scaled
   residuals. Pair updates use both ordered pairs and their two node states.
4. Pass the result to the upstream fixed-point solver. It measures the residual,
   applies damping, and reduces the step size if progress stalls.

Attention spans all real vertices. The model uses no vertex IDs, positional
encoding or grid convolution. Zero initial states make the model permutation
equivariant. `FPRMConfig(init_std=1.0)` enables upstream-style random initial
states; individual runs then depend on that noise. For permutation comparisons,
the random state would have to be permuted along with the graph.

The decoder reads `x_i`, `x_j` and `p_ij`. It returns `logits[B,N,N]`, with
`logits[b,v,u]` scoring predecessor `u` for vertex `v`. Every real vertex is a
candidate, including self; padded candidate columns are masked. Outputs for
padded receiver rows are ignored. There is no distance head.

## Scaling and stopping

The residual coefficients follow upstream FPRM's input-independent variant.
For `L` layers and learned per-channel `a1 = sigmoid(theta1)`,
`a2 = sigmoid(theta2)`:

```text
b2 = 1 - a2 * a1^(2L)
b1 = b2 * (1 - a1) / (1 - a1^(2L) + 1e-5)

input injection: h = a2 * h + b2 * encoded_graph
each sublayer:  h = a1 * h + b1 * sublayer(RMSNorm(h))
```

Node and pair streams have their own coefficients. Both perform two residual
updates per layer. All `a` values start at 0.5 and are excluded from weight decay.

To reuse the original solver, nodes and pairs are packed into one token sequence;
the narrower vectors get zero extra channels. Padded vertices, their pairs and
extra channels remain zero. The solver computes, per graph:

```text
residual = max over tokens (||f(z) - z||_inf / (||f(z)||_inf + 1e-8))
z_next   = stepsize * f(z) + (1 - stepsize) * z
```

The residual is measured **before damping**. A tiny step size therefore cannot
by itself make a graph appear converged. Both node and pair states contribute.
Inference freezes each graph when its residual is below `fp_thresh`, its step
size falls below `1e-3`, or the iteration budget is exhausted. `converged` reports
only the residual criterion; `steps` counts actual block applications. A stable
state can still decode to an incorrect answer.

## Training

`training_steps(batch)` yields a prediction after every `n_backwards` iterations.
Each prediction is supervised against the **final predecessor labels**. The
state is detached between chunks and the input embeddings are recomputed after
each optimizer update. This is truncated backpropagation with deep supervision,
as in upstream FPRM. Halting is checked at chunk boundaries during training.
`max_iter` counts individual iterations, not chunks, including a final partial
chunk. A fresh state is created for every batch.
`training_steps(batch, max_iter=k)` overrides the loop length for one batch;
`--iter-jitter` uses it to vary the length during training.

The default loss uses upstream's stablemax probabilities:
`s(t) = t+1` for nonnegative logits, `s(t) = 1/(1-t)` otherwise, followed by
normalisation over candidate predecessors. `--loss softmax` selects ordinary
cross-entropy. Both average over reachable vertices within each graph, then over
active graphs. `--degree-normalize` instead divides each vertex loss by its
incoming degree (at least one) and sums within each graph, matching the proposed
optional degree weighting. No algorithm trace is read by the model or loss.

```python
model.train()
for output in model.training_steps(batch):
    optimizer.zero_grad()
    loss = predecessor_loss(output["logits"], batch, output["active"])
    loss.backward()
    optimizer.step()
```

Use `training_steps` for training: a regular differentiable `forward` keeps the
entire unroll's gradient history. Keep pair dimensions and batches small at first;
pair states and their gradients grow quadratically with the number of vertices.

## Inspect a trained model

```python
import torch
from torch.utils.data import DataLoader
from sssp_data import ShortestPathDataset, collate_padded
from sssp_model import FPRMConfig, GraphFPRM

checkpoint = torch.load("checkpoints/first_run/best.pt", map_location="cpu", weights_only=False)
model = GraphFPRM(FPRMConfig(**checkpoint["config"]))
model.load_state_dict(checkpoint["model"])
model.eval()
loader = DataLoader(ShortestPathDataset("datasets/er_small/test_ood.pt"),
                    batch_size=4, collate_fn=collate_padded)
batch = next(iter(loader))

with torch.no_grad():
    result = model(batch, max_steps=128, return_trace=True)

pred = result["logits"].argmax(dim=-1)
steps = result["steps"]                 # (B,), per-graph iteration count
converged = result["converged"]         # (B,), independent of prediction accuracy
first = result["trace"][0]             # after iteration 1, not the initial state
nodes = first["node_states"]           # (B,N,D)
pairs = first["pair_states"]           # (B,N,N,Dp)
first_pred = first["logits"].argmax(-1)
```

Trace entries also contain residuals and step counts. They are detached and stay
on the model's device. Halted graphs repeat their final state while others finish.
For a fixed iteration count, pass `early_stop=False`. This also disables damping
halting, so comparisons with `bf_pred`, `hops` or `dijkstra_order` are possible
beyond the first apparent fixed point. Trace storage grows with the loop budget;
leave `return_trace=False` for normal training and evaluation.

## Source and changes from upstream

Source: [FPRM, branch dev/training](https://github.com/nilskiKonjIzDunava/fprm/tree/dev/training),
revision `4fd7ab116b1361c4fb040b26b270f19a3d5319b4`.
The [paper](https://arxiv.org/abs/2606.18206) describes the underlying method.

- `_fixed_point.py` contains `FixedPointOptimizer` and `trunc_normal_init_` copied
  from that revision. Only imports/file layout and `nn.Buffer` registration were
  adjusted for PyTorch 2.0. The MIT notices are in `third_party/FPRM_LICENSE`.
- `fprm.py` adapts the upstream pre-norm and residual-scaling equations to the
  existing relational attention. It retains RT's local pair updates and ReLU
  networks. This is a graph adaptation, not the released puzzle architecture.
- Token and puzzle embeddings, RoPE, depthwise convolution, Q heads and puzzle
  losses are replaced by graph encoders and the predecessor decoder/loss.
- Training uses a fixed iteration cap (upstream's deterministic option), zero
  initial states by default, and no Jacobian regularisation or dropout. It uses
  ordinary batches instead of upstream's asynchronous puzzle replacement.
  Inference halts per graph so iteration counts can be compared across graphs.

Run `python -m pytest tests/` to check data labels, masking, direction, permutation
equivariance, stopping, stablemax, checkpoint loading and truncated updates.
