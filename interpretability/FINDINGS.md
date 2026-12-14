# Attention analysis of the SSSP FPRM: findings

Running log of what we measured, how, and how sure we are. Newest open questions at the end.

## Setup

- Model: `models/fprm_sssp/best.pt`, run 4591, epoch 7. 1 layer, 4 heads, node width 32,
  pair width 8. Trained on directed ER graphs, n 8-16, p in {0.1, 0.2, 0.3}, 16 iterations,
  training threshold 1e-3. Not the same weights as Oskar's published `base/seed2`
  (epoch 18, trained on n 8-24): results below are for our checkpoint unless stated.
- Halting: FPRM criterion, residual < 0.1 (FPRM paper, arXiv 2606.18206), no iteration
  cap. `--hard-cut 16` reproduces the old fixed budget.
- Metrics over reachable non-source vertices: predecessor accuracy, MAE/MSE of path error
  and one-step error. Distance readouts are judged by MAE and bias, not R^2 (R^2 depends
  on the spread of the distances, which shrinks on large graphs).
- Margin of a vertex v: length of the best path to v whose last edge does not come from
  the true parent, minus dist(v). Absolute, in path-length units. A "near tie" has a
  small margin.
- Sample sizes: 100 graphs per group unless noted. Attention maps are single graphs.
- Scripts (branch `interpretability-analysis-ferdi`): `attention_maps.py`,
  `attention_groups.py`, `ablate_attention.py`, helpers in `analysis.py`,
  graphs in `sssp_data/probe_graphs.py`.

## Head roles

- Head 3: predecessor pointer. 0.98 of its attention on the true parent in distribution,
  0.92 at n = 64.
- Heads 0-2: global. Head 0 near uniform (slightly toward vertices near the source),
  head 1 on the source (0.45 of its weight at n 8-16, 0.12 at n = 64), head 2 on far
  vertices. At large n they become flat (normalized entropy -> 1): their output is the
  average of all vertices' values.
- In iteration 1 the state is zero, so attention can only use edge existence, weight,
  diagonal and the source flag.

## 1. More iterations do not fix errors

- Running to convergence instead of 16 iterations changes accuracy by < 0.005
  (n = 64: 0.943 both ways). Exception: `parallel8` is fixed by convergence.
- The model settles into a fixed point with the same mistakes.

## 2. The predecessor front (hop horizon)

- On line graphs head 3 finds the predecessor only up to about 6-10 hops from the
  source, for every edge weight tried (0.05-1.0) and however long it runs (`line32`:
  139 iterations, front still at vertex ~10).
- Training graphs have at most 8 hops (99 % at most 6). Interpretation: the model learned
  to follow predecessors about as deep as training needed and uses global heads beyond.
- Vertices behind the front never settle (high residual, slow convergence). Predictions
  on lines stay correct only because each vertex has one in-edge.
- Same front in all of Oskar's models (vertex 9-12 on `line32`), also those trained on
  n 8-24: larger ER graphs are not deeper. Needs deep training graphs (lines) to move.
- This is not the cause of the accuracy drop on large ER graphs, which are shallower.

## 3. Near ties are the main cause of the drop on large graphs

- Accuracy by margin does not depend on size (final iteration, pooled over 5 samples,
  seeds 3 and 10-13; n 8-16: 500 graphs per sample, n 48: 100 graphs per sample,
  `near_ties.py`):

  | margin | n 8-16: targets / acc | n 48: targets / acc |
  |---|---|---|
  | < 0.01 | 190 / 0.616 | 1113 / 0.618 |
  | 0.01-0.03 | 365 / 0.811 | 2033 / 0.847 |
  | 0.03-0.1 | 1306 / 0.982 | 5913 / 0.974 |
  | >= 0.1 | 11568 / 1.000 | 14087 / 0.998 |

  The overall drop with size is composition: per 100 graphs, n 48 has ~120 targets with
  margin < 0.03, n 8-16 ~11 (more in-edges per vertex, shorter and more compressed
  distances). Targets = vertices with a competing in-neighbour.
- With small margins removed (`enforce_min_margin`, margin >= 0.1) large graphs reach
  0.99-0.996; with forced small margins (`add_small_margins`) accuracy drops to 0.48-0.78.
- The 16 vertices nearest the source lose only 0.2-0.5 points in the whole graph vs
  alone (n 48 / 64), i.e. little pure size effect on them.

## 4. Near ties: attention or states? (2026-12-14, `near_ties.py`)

Per target v: p = true parent, r = strongest competitor. Two runs on the same graphs:
"learned" = the model as trained; "oracle" = head 3 set to 1 on p in every iteration
from iteration 1. "Hard max" = argmax of head 3's learned attention (what a hard max
instead of the softmax would pick). Final iteration, pooled over 5 samples (seeds 3,
10-13). Mean 25 iterations to halt at n 48 (16-81).

| margin | n | targets | head 3 on p / r (seed 3) | hard max | learned | oracle |
|---|---|---|---|---|---|---|
| < 0.01 | 8-16 | 190 | | 0.647 | 0.616 | 0.632 |
| | 48 | 1113 | 0.52 / 0.44 | 0.614 | 0.618 | 0.631 |
| 0.01-0.03 | 8-16 | 365 | | 0.830 | 0.811 | 0.808 |
| | 48 | 2033 | 0.79 / 0.18 | 0.854 | 0.847 | 0.876 |
| 0.03-0.1 | 8-16 | 1306 | | 0.983 | 0.982 | 0.985 |
| | 48 | 5913 | 0.95 / 0.03 | 0.974 | 0.974 | 0.987 |
| >= 0.1 | 8-16 | 11568 | | 1.000 | 1.000 | 1.000 |
| | 48 | 14087 | 0.99 / 0.01 | 0.998 | 0.998 | 1.000 |

Differences in points, one-sample t-test on the 5 per-seed differences (df = 4, 95 % CI):

| margin | n | oracle - learned | p | hard max - learned | p |
|---|---|---|---|---|---|
| < 0.01 | 8-16 | +2.1 [-4.2, +8.4] | 0.41 | +3.3 [-0.5, +7.1] | 0.08 |
| | 48 | +1.2 [-1.9, +4.4] | 0.34 | -0.4 [-1.7, +0.9] | 0.40 |
| 0.01-0.03 | 8-16 | -0.1 [-4.2, +4.1] | 0.97 | +2.0 [-1.4, +5.3] | 0.18 |
| | 48 | **+3.0 [+1.7, +4.3]** | 0.003 | +0.8 [-0.4, +2.1] | 0.13 |
| 0.03-0.1 | 8-16 | +0.3 [-0.3, +1.0] | 0.24 | +0.1 [-0.1, +0.3] | 0.37 |
| | 48 | **+1.3 [+0.8, +1.8]** | 0.002 | +0.0 [-0.1, +0.1] | 0.98 |
| >= 0.1 | 48 | +0.2 [+0.0, +0.5] | 0.04 | 0 | |

Per-iteration tables: `outputs/near_ties/seed*/near_ties_n*.csv`.

- On near ties head 3 splits its attention between p and r; wrong predictions choose r
  in 92-95 % of cases (margin < 0.03, n 48).
- The softmax is not the limit: the same head reaches logit gaps of ~8.5 on clear
  vertices, and a hard max is not significantly better than the model anywhere. Where
  head 3 is wrong, it ranks r above p: the *ordering* of the logits is wrong, not their
  sharpness.
- Oracle attention: a small, significant gain only at n 48 for margins 0.01-0.1
  (+3.0 and +1.3 points). Not significant below 0.01 and not in distribution. Even with
  perfect attention from iteration 1, ~37 % of the closest ties stay wrong: the decoder,
  reading the states of p and r, makes the same mistake. Main bottleneck: precision of
  the information in the vertex / edge states; attention adds a small part on large graphs.
- Over iterations (seed 3, n 48) the gap on near ties grows steadily and levels off
  around iteration 12-16 (median 0.02 at it. 1 -> 0.46 final for margin < 0.01); the
  oracle run improves at the same pace. No sign of early attention errors pushing
  states apart.
- Statistics: the t-test treats the 5 per-seed differences as normal with df = 4, so the
  intervals are wide. Differences are paired (same vertices in both runs). A
  vertex-level paired test with graphs as clusters would have more power.
- Which part of the states (distance code or edge-weight code) limits precision is not
  separated yet.

## 5. Global heads: calibrated to training size (smaller, secondary effect)

- Uniform knock-out of heads 0-2: 0.989 -> 0.978 in distribution, 0.966 -> 0.903 at n 48.
  Head 3 uniform: 0.62 / 0.55.
- Output patching, G (8-16) + 40 unreachable extra vertices: G alone 0.989, with extras
  0.960, with heads 0-2 patched from the G-alone run 0.989. With downstream extras: 0.986,
  patched 0.989. Causal, but in constructed graphs with a strongly shifted average.
- Same margin, with vs without island extras (0.03-0.1): 0.976 -> 0.805 (41 vertices).
- Distance drift across hops: s_t ~ 0.79 s_(t-1) + 0.038.
- On real large ER graphs, patching from the 16 nearest vertices breaks the fixed point
  (head 0 patched: 0.78 at n 64), because those vertices stay connected to the rest.
  Not informative there.

## 6. Comparison with Oskar's models (n 8-24 training, 60 graphs per size)

| model | 8-16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|
| ours (8-16) | 0.984 | 0.971 | 0.976 | 0.963 | 0.949 |
| base s2 (1 layer, 4 heads) | 0.995 | 0.989 | 0.993 | 0.981 | 0.968 |
| wide s2 (width 64) | 0.998 | 0.990 | 0.994 | 0.991 | 0.980 |
| deep s2 (2 layers) | 0.998 | 0.996 | 0.994 | 0.994 | 0.989 |
| deep-1h s2 (2 layers, 1 head) | 1.000 | 0.996 | 0.997 | 0.991 | 0.981 |
| wide-1h s2 (1 layer, 1 head) | 0.956 | 0.870 | 0.854 | 0.744 | 0.713 |

- Near ties remain the weak spot in every model (deep: 0.94 at margin < 0.03, n 64).
- 1 layer + 1 head fails: one head cannot be pointer and global reference at once.
  2 layers + 1 head works with no global head at all (both heads are pointers), so
  global heads are a one-layer shortcut, not a necessity. Converges slowly (239 it.).
- deep needs ~490 iterations at n 64 (hits the 500 cap): accuracies are "at
  convergence or 500 iterations".

## Open questions / next experiments

- Train with more near ties (oversample small margins, `add_small_margins`) and on deeper
  graphs (lines, n up to 48+): does tie accuracy and the hop front improve?
- Separate distance code from edge-weight code as the precision limit, by intervention
  (sweep w(r -> v) on near-tie vertices, `edge_sweep.py`) rather than readouts.
- Repeat the margin-by-size table with >= 100 graphs per size.
- Analyse Oskar's published checkpoint with the same scripts.
