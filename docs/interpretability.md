# Interpretability tools and findings

Tools for looking inside the trained `GraphFPRM` (`models/fprm_sssp_run4591/best.pt`, run 4591), plus
what they have shown so far. Run every script from the repo root with `python -m ...`; most
take `--help`, and scripts that plot take `--save <folder>` to write PNG files instead of
opening windows.

## Conventions

- **Iterations count from 1.** `out["trace"][t - 1]` and `hook.iteration == t - 1` are the
  state after iteration `t`. The model was trained with a budget of 16 iterations.
- **Pair states** `p[v, u]` belong to the ordered pair (receiver `v`, sender `u`), i.e. to
  edge `u -> v`. The decoder scores `u` as `v`'s parent from `x[v]`, `x[u]` and `p[v, u]`.
- **Graph drawings** put vertex 0 at the top of a circle and number the rest clockwise. Edge
  `u -> v` is an arc that bends to the right of its direction, so `u -> v` and `v -> u` never
  overlap.
- Use `early_stop=False` whenever runs are compared, so they all perform the same iterations.

## Where things are

| Path | What it is |
|---|---|
| `sssp_model/hooked.py` | `HookedGraphFPRM`: the same model with hook points (node, pair, attention, input and logits at every iteration) for caching and interventions. |
| `sssp_data/probe_graphs.py` | Hand-made graphs: `trap5`, `trap8`, `two_paths(len_a, len_b, w_a, w_b)`, `cost_gap_graph(L, c)`, and `probe_graph(name)` for the named ones (`costly_path` = `cost_gap_graph(7, 1)`). |
| `interpretability/plots.py` | Plot functions (library only): `draw_prediction`, `draw_pair_norms`, `plot_pair_norm_iterations`, `plot_attention`, `attention_summary`, `inspect_graph`, `edge_weight_sweep`. |
| `interpretability/inspect_attention.py` | Attention per head and iteration on a probe graph, next to the prediction. |
| `interpretability/edge_sweep.py` | Vary one edge weight and plot the model's parent probabilities. |
| `interpretability/patching.py` | Activation patching of node and pair states between two versions of `cost_gap_graph`. |
| `probes/collect.py` | Run the model on random graphs and save every vertex's node state after every iteration, with labels, to `probes/data/activations.pt` (git-ignored). |
| `probes/linear.py` | Linear (ridge) probes on the saved node states: one per iteration, or one shared. |
| `probes/costly_path.py` | Read the distance probes on `cost_gap_graph(l, 1)`. |
| `probes/steering.py` | Push a vertex's node state along the distance-probe direction and check what changes. |

## Prediction and pair-state drawings

`draw_prediction(weight, probs, source, adj)` draws one graph with the model's parent
probabilities on its edges: blue for correctly predicted vertices, and for wrong ones the true
parent edge in green and the other in-edges in red. Every vertex shows its true distance `d`
and hop count `h`. A wrong vertex also shows the best distance through its predicted parent
and the probabilities of the predicted and the true parent.

`draw_pair_norms(weight, pair_states, source, adj)` uses the same layout. Every ordered pair
gets a blue arc that is stronger the smaller its pair state is, and real edges are labelled
with their pair-state norm (red above 20). `plot_pair_norm_iterations(model, adj, weight,
[1, 4, 8, 16])` runs the model and draws one panel per iteration:

```python
import matplotlib.pyplot as plt
from interpretability.plots import load_model, plot_pair_norm_iterations
from sssp_data.probe_graphs import probe_graph

model = load_model()
adj, weight = probe_graph("costly_path")
plot_pair_norm_iterations(model, adj, weight, [1, 3, 4, 5, 6, 7, 8, 16])
plt.show()
```

## Linear probes

```text
python -m probes.collect                      # ~1 min on a CPU: 3000 graphs, 16 iterations
python -m probes.linear                       # targets dist, bf, hops, shuffled
python -m probes.linear --targets bf --shared
python -m probes.costly_path                  # l = 5 and 7
python -m probes.steering                     # vertex 6 of cost_gap_graph(7, 1)
```

`collect.py` uses ER graphs from the training distribution (8-16 vertices, p in
{0.1, 0.2, 0.3}, seed 12345). Each probe is ridge regression solved in closed form, fitted on
80% of the graphs and scored on the rest. The targets are:

- `dist`: true distance;
- `bf`: the Bellman-Ford distance after `t` steps, i.e. the shortest path with at most `t` edges;
- `hops`: the number of edges on the true shortest path;
- `shuffled`: true distances randomly permuted between vertices, as a control.

The probe weights are returned by `fit_all` and `fit_shared`, not saved.

## Patching

```text
python -m interpretability.patching --vertex 6 10 --at 10 --mode onward
python -m interpretability.patching --pair 11,6 --at 10
python -m interpretability.patching --pair-row 11 --at 10
```

The recipient is `cost_gap_graph(L, c_recipient)`, where the model is wrong, and the donor is
`cost_gap_graph(L, c_donor)`, which has the same edges with path B made much more expensive, so
the model is right. The script copies the donor's node states (`--vertex`) and/or pair states
(`--pair V,U`, `--pair-row V`) into the recipient. It does this at iteration `--at`, either
once or (`--mode onward`) at every later iteration too, and reports P(the end vertex's parent
is the true one).

## Findings so far

All numbers are for the published model.

1. **Distance travels about one hop per iteration.**
   - On `two_paths(L, L + 1)`, the end vertex's parent is decided at exactly iteration
     `L - 1` for every `L` from 2 to 7.
   - The distance probe's error for vertices with hop count `h` drops when `t` reaches about
     `h`.
2. **Node states encode distance linearly.**
   - Test R² of the `dist` probe is 0.60, 0.84, 0.93 at iterations 1-3, and 0.98-0.99 from
     iteration 4. The `shuffled` control gives 0.00.
   - The `bf` target fits at 0.97-0.99 from iteration 1, so the state holds the best distance
     found so far.
   - A single shared `bf` probe reaches R² 0.89-0.96 at every iteration. The probe direction
     slowly rotates over the iterations: cosine 0.11 between iterations 1 and 16, 0.98
     between 12 and 16.
3. **The model prefers paths that arrive first.** In `cost_gap_graph(L, c)`, path B has two
   fewer edges, so its distance reaches the end vertex earlier. The table gives how much more
   than path A it must cost before the model picks A (32 iterations):

   | L | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
   |---|---|---|---|---|---|---|---|---|
   | extra cost of B needed | 0 | 0 | 0.07 | 0.30 | 0.52 | 0.55 | 0.43 | 0.38 |

   Running more iterations does not change these values.
4. **The decision is stored in the pair state, not the node states.** On `cost_gap_graph(7, 1)`:
   - Patching the node states of vertices 6, 10 and 11 (alone or together, once or at every
     iteration from 10) leaves P(correct parent of 11) at about 1e-5.
   - Patching only the pair state `p[11, 6]` once at iteration 10 fixes the prediction for
     every later iteration.
   - Steering vertex 6 along the distance-probe direction moves the probe's reading as
     intended, but does not change vertex 11's prediction, from any start iteration 1-4 and
     for shifts up to -10. A random direction of the same size has no more effect.
5. **The model prunes the in-edges it does not pick.** Their pair states grow to the size of
   non-edge pair states (~60-65), and the edges that stay small form the predicted
   shortest-path tree. On 300 random graphs at iteration 16:
   - edges on the true tree have median norm 2.6, and none are above 20;
   - other edges into reachable vertices have median 60, and 91% are above 20;
   - every edge the model picks as a parent has a small pair state.

   In the failure case, `p[11, 6]` grows 2 → 8 → 18 → 52 → 60 over iterations 4-8: edge
   6 → 11 is pruned before path A's distance arrives, and it never recovers.

## Open questions

- What part of the layer pushes a pair state into the non-edge range, and why is it never
  pushed back?
  - The pair-update message `layers.0.hook_pair_msg` is the natural place to look.
  - How the pair state enters the attention scores may explain why attention to a pruned
    edge stops.
- Is the distance direction causal on random graphs, where the model is right?
- Why does the cutoff in finding 3 fall again for `L >= 9`? Those graphs have 16-18 vertices,
  at or above the largest training size.
