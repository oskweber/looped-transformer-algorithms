# Does the looped SSSP transformer run Bellman-Ford?

**Verdict: yes, mostly.** Its loop iterations follow a Bellman-Ford hop-by-hop wavefront:
about one relaxation round per iteration (one round ahead from iteration 1), and not Dijkstra
order. It is not literally BF: vertices the wave has not reached yet already show a good local
guess instead of "no predecessor yet".

Models: published `models/fprm_sssp/best.pt` (seed 2, epoch 18) and run 4591 (commit `e58cffc`).
No training. 24 iterations, `early_stop=False`, the model's own predecessor decoder at every iteration.
Fresh directed ER graphs: 1,500 in-distribution (n 8-16, p 0.1-0.3, seed 4242) and 800 sparse,
deeper graphs (n 20-32, p 0.1, seed 4243; hop depth up to 10).
Script: `bf_probe.py`; raw output: `published.json`, `r4591.json`.

## 1. The model reproduces BF's *wrong* intermediate answers, on BF's schedule (strongest evidence)

Take every (vertex v, round k) where synchronous BF after k rounds holds a reached-but-suboptimal
predecessor u (best path with at most k hops is not the true shortest path). How often does the model's
argmax predecessor equal that exact u at each iteration? Published model, sparse set:

| BF round k | cells | iter 1 | iter 2 | iter 3 | iter 4 | iter 5 | iter 6 | iter 7 | iter 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1060 | 0.07 | **0.46** | 0.30 | 0.11 | 0.04 | 0.02 | 0.01 | 0.01 |
| 4 | 799 | 0.10 | 0.23 | **0.63** | 0.29 | 0.11 | 0.05 | 0.02 | 0.02 |
| 5 | 372 | 0.07 | 0.18 | 0.37 | **0.63** | 0.31 | 0.13 | 0.05 | 0.04 |
| 6 | 154 | 0.09 | 0.14 | 0.22 | 0.36 | **0.58** | 0.38 | 0.17 | 0.09 |
| 7 | 57 | 0.05 | 0.16 | 0.16 | 0.30 | 0.42 | **0.74** | 0.49 | 0.19 |

A clean diagonal: BF round k's suboptimal predecessor appears in the model at iteration k-1 for
46-74% of cells, then is overwritten by the correct one. Match is 5-10% away from that iteration.
At the peak iteration the share holding the true predecessor dips to 26-46% (from 74-90% at
iteration 1). Run 4591 shows the same diagonal (peaks 0.46-0.75), but it lingers longer.

## 2. Hops, not Dijkstra rank, predict when a vertex settles

Settle iteration = first iteration after which the vertex's predecessor stays correct (vertices
correct at iteration 24). Regression on standardised hops, Dijkstra settle rank and distance together:

| Model, set | coef hops | coef Dijkstra rank | coef distance |
|---|---:|---:|---:|
| Published, in-dist | 0.13 | 0.13 | -0.00 |
| Published, sparse | **0.33** | 0.11 | -0.02 |
| r4591, in-dist | 0.22 | 0.11 | -0.02 |
| r4591, sparse | **0.64** | 0.02 | 0.11 |

On the deeper graphs, where hops and Dijkstra rank can be told apart, hop count wins clearly.
Total R² is low (6-9%) because most vertices are already correct at iterations 1-2 (see caveat).


**Pairwise follow-up (`pairs.py`, clearer than the regression).** Take pairs of vertices in one graph where
Bellman-Ford's order and Dijkstra's order disagree (one has fewer edges on its route but is farther away).
Over all vertices the model's order is close to a tie (51-53% Bellman-Ford among pairs that settle at different
iterations for the published model, 57-62% for run 4591), because most vertices are already right at iteration 1.
Restricted to vertices the model still had wrong after iteration 1, it clearly follows Bellman-Ford:

| Model, set | Bellman-Ford order | same iteration | Dijkstra order | pairs |
|---|---:|---:|---:|---:|
| Published, sparse | 60% | 28% | 12% | 2,888 |
| r4591, sparse | 62% | 22% | 16% | 2,663 |
| Published, in-dist | 46% | 34% | 20% | 326 |
| r4591, in-dist | 49% | 31% | 19% | 277 |

## 3. Whole-graph convergence tracks hop depth (≈ depth - 1 iterations)

Published model, sparse set, mean iteration at which the whole tree becomes and stays correct:
depth 4: 3.0, 5: 4.1, 6: 5.2, 7: 5.7, 8: 6.7, 9: 7.0, 10: 8.4. Spearman with depth 0.54 (with n: 0.38).
Run 4591 is slower, ≈ depth + 1 (depth 8: 9.4, depth 9: 11.5).

## 4. Linear distance probe on node states

5-fold ridge probe from the 32-d node state at iteration t to (a) the true distance and (b) BF's
k-hop distance with k = t, on the same vertices. Published, sparse: iteration 2: 0.934 vs **0.980**;
iteration 3: 0.948 vs **0.977**; iteration 4: 0.967 vs **0.981**; from iteration 6 the targets coincide (0.99).
The states encode the current k-hop distance better than the final distance in early iterations.
(Iteration 1 only covers direct neighbours of the source, so it is uninformative.)

## Caveats

* Not pure BF. Where BF would still have no predecessor, the model already outputs a guess that is
  usually right (about 74-90% of cells in test 1 are correct at iteration 1, likely the cheapest
  incoming edge or similar), and the BF-wave then temporarily overrides it. So: a BF wavefront on top of
  a greedy initial guess.
* Off by one round: iteration t matches BF round t+1 for predecessors, so the first iteration does
  about two relaxations.
* One seed per model; 800-1,500 graphs per set; directed ER only.

## Size variants (base seeds 0-2, deep seeds 0-2), 2026-12-10

Same tests on `models/size_variants/` (base = 1 RT layer per iteration, published model = base seed 2;
deep = 2 RT layers per iteration). Raw output in `variants/`. Sparse n 20-32 set unless noted.

| Model | BF detour peak (rounds 3-7) | peak at iteration | Iterations to solve depth 8 / 10 | Pairs: BF order / same / Dijkstra order |
|---|---|---|---|---|
| base seed 0 | 43-58% | k-1 | 6.7 / 7.4 | 56 / 31 / 13% |
| base seed 1 | 39-56% | k-1 | 7.3 / 10.3 | 56 / 27 / 17% |
| base seed 2 (published) | 46-74% | k-1 | 6.7 / 8.4 | 60 / 28 / 12% |
| deep seed 0 | 24-67% | about k/2 | 3.9 / 4.3 | 36 / 47 / 17% |
| deep seed 1 | 9-67% | about k/2 | 4.5 / 6.0 | 24 / 69 / 7% |
| deep seed 2 | 18-44% | about k/2 | 4.4 / 4.1 | 31 / 52 / 17% |

Base models: one Bellman-Ford round per iteration, consistent over seeds. Deep models: about two rounds per
iteration (one per transformer layer): detours appear at iteration ~k/2, depth-d graphs need ~d/2 iterations,
and many disagreeing pairs become right in the same iteration. Their probe fits the true distance better than
the k = iteration BF distance, consistent with being ~2 rounds ahead of that alignment.
