# Is the Bellman-Ford behaviour caused by the training data or by the architecture?

**Verdict: mostly the training data.** The same base architecture (32/8, 1 RT layer, 4 heads), trained with the
full `models/fprm_sssp` recipe (20 epochs, cosine LR, EMA 0.999, 5,000 fresh graphs per epoch), runs a
Bellman-Ford wavefront when trained on random ER graphs, and loses that signature when trained on graphs where
Bellman-Ford's few-edge intermediate answers are expensive traps. The loop budget (16 vs 48-64 iterations) changes
little. Training on a broad mixture (up to 200 vertices, varied weights, loop length = hop depth) brings back a
weaker, partial Bellman-Ford signature on random graphs. So the architecture can express either order; what it
learns follows the data. Caveat: the anti-Bellman-Ford models are less accurate on random graphs (83-93% of
vertices vs 99.5%), so they are not simply "better algorithms", they are specialised to their data.

## Models (3 seeds each)

| Name | Training graphs | Loop budget in training | Notes |
|---|---|---|---|
| `base` (control) | ER n 8-24, p 0.1-0.3 | 16 (jitter 6) | existing `models/size_variants/base` |
| `antibf16` | anti-BF graphs n 8-24 (`antibf.py`) | 16 (jitter 6) | |
| `antibf56` | anti-BF graphs n 8-24 | 56 (jitter 8, i.e. 48-64) | |
| `bigvar` | n 8-200, 60% ER (mean degree 1.5-6) + 40% anti-BF; weight distribution drawn per graph (`bigvar.py`) | per batch = hop depth of the deepest graph (batches grouped by depth) | `train_hops.py` |

Anti-BF graphs: a cheap long chain / bidirected grid with log-uniform weights / deep tree, plus shortcut edges
that skip ahead but cost more than the path they skip. Compared with ER training graphs: mean hop depth 10.4 vs 4.2
(max 23), Bellman-Ford holds a wrong predecessor ~5x as often.

## Results (probe suite at T = 64 iterations, sparse ER n 20-32 test set unless noted)

| Model | BF detour match, rounds 3-7 (peak at iteration k-1?) | Pairs where BF and Dijkstra disagree: BF first / same / Dijkstra first | Depth-vs-n fit: iterations per depth level / per extra vertex | Vertex accuracy |
|---|---|---|---|---|
| base seeds 0-2 | 39-74%, yes | 56-61 / 27-31 / 12-17% | 0.52-0.58 / 0.07-0.10 | 99.5% |
| antibf16 seeds 0-2 | 5-12%, no | 26-40 / 8-48 / 26-54% | -0.45-0.36 / 0.14-0.19 | 83-88% |
| antibf56 seeds 0-2 | 8-17%, no | 26-33 / 9-23 / 51-59% | -0.27-0.09 / 0.07-0.15 | 80-89% |
| bigvar seeds 0-2 | 26-65%, mostly | 48-61 / 22-27 / 16-30% | 0.11-0.38 / 0.09-0.21 | 96-98% |

* **Detour test** (`bfp.py`, test 2): share of cells where Bellman-Ford round k holds a reached-but-suboptimal
  predecessor and the model holds that same predecessor; the control shows a clean diagonal at iteration k-1.
* **Pairs** (`pairs_x.py`): vertices still wrong after iteration 1; which of a disagreeing pair settles first.
* **Depth vs n** (`depth_vs_n.py`): graphs with a backbone of depth d plus n-d-1 hanging vertices, d and n varied
  independently; regression of the whole-graph settle iteration on depth and n (solved cells only). Bellman-Ford
  predicts a slope on depth and none on n.
* Full numbers: `summary.md`, `summary.json`, `results/`.

## Files

`antibf.py`, `bigvar.py` graph generators; `train.py` (anti-BF wrapper around the repo's `scripts/train_fprm.py`),
`train_hops.py` (patched copy for the hop-depth budget); `launch.sh`/`part1.sh`/`part2.sh`/`part2_bigvar.sh`
launchers; `probe_model.sh` runs `bfp.py`, `pairs_x.py`, `depth_vs_n.py` on exported weights (`models/`);
`summarize.py` builds the tables. Training logs in `logs/`, per-run metrics in `run_logs/`.
Compute: block 1 on 2026-12-10, block 2 on 2026-12-17/18, one RTX 2060.
