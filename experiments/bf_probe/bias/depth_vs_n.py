"""Iterations to solve vs hop depth and vs n, with the two varied independently.

Graphs: a cheap backbone path of d edges from the source plus n-d-1 extra vertices, each hung off a
random backbone vertex (so its hop count is at most d+1), plus a few expensive random edges.
Bellman-Ford needs ~depth rounds whatever n is; Dijkstra needs ~n steps whatever the depth is.
For each (d, n) cell: share of graphs solved (whole predecessor tree correct and staying correct
until T) and the mean iteration at which solved graphs become correct.
Usage: python depth_vs_n.py <repo> <weights.pt> <label>   (env T, default 64)
"""
import json, os, sys
import numpy as np, torch
from torch.utils.data import DataLoader
REPO = sys.argv[1]; sys.path.insert(0, REPO)
from sssp_data import collate_padded  # noqa: E402
from sssp_data.labels import make_example  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402
T = int(os.environ.get("T", 64))
torch.set_num_threads(int(os.environ.get("NT", 4)))
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
m = GraphFPRM(FPRMConfig(**ck["config"])); m.load_state_dict(ck["model"]); m.eval()


def graph(d, n, rng):
    adj = np.zeros((n, n), bool); w = np.zeros((n, n), np.float32)
    for i in range(d):
        adj[i, i + 1] = True; w[i, i + 1] = rng.uniform(1e-3, 0.5 / d)
    for v in range(d + 1, n):
        u = int(rng.integers(0, d + 1)); adj[u, v] = True; w[u, v] = rng.uniform(1e-3, 1.0)
    for _ in range(n // 4):
        i, j = rng.choice(n, 2, replace=False)
        if not adj[i, j] and not (j == i + 1 and j <= d):
            adj[i, j] = True; w[i, j] = rng.uniform(0.6, 1.0)
    perm = rng.permutation(n); inv = np.argsort(perm)
    adj = adj[np.ix_(inv, inv)]; w = w[np.ix_(inv, inv)]
    return make_example(adj, np.where(adj, w, 0).astype(np.float32), int(perm[0]))


rng = np.random.default_rng(777)
cells = []
for d in (4, 8, 12, 16):
    for n in (d + 4, 24, 40, 64):
        if n < d + 4 or (n == d + 4 and n in (24, 40, 64)):
            continue
        recs = [graph(d, n, rng) for _ in range(80)]
        settle = []
        for b in DataLoader(recs, batch_size=40, collate_fn=collate_padded):
            with torch.no_grad():
                out = m(b, max_steps=T, return_trace=True, early_stop=False)
            P = torch.stack([t["logits"].argmax(-1) for t in out["trace"]]).numpy()
            pred = b["pred"].numpy(); valid = (b["node_mask"] & b["reachable"]).numpy()
            ok = ((P == pred[None]) | ~valid[None]).all(2)          # (T, B)
            okf = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)
            for i in range(P.shape[1]):
                settle.append(int(np.argmax(okf[:, i])) + 1 if okf[-1, i] else -1)
        s = np.array(settle); depth = float(np.mean([r["hop_depth"] for r in recs]))
        cells.append(dict(d=d, n=n, mean_depth=round(depth, 2), solved=round(float((s > 0).mean()), 3),
                          mean_settle=round(float(s[s > 0].mean()), 2) if (s > 0).any() else None))
# regression over solved cells: settle ~ depth + n
X = [(c["mean_depth"], c["n"]) for c in cells if c["mean_settle"] is not None and c["solved"] >= 0.3]
y = [c["mean_settle"] for c in cells if c["mean_settle"] is not None and c["solved"] >= 0.3]
fit = None
if len(y) >= 4:
    A = np.column_stack([np.ones(len(y)), np.array(X)])
    beta, *_ = np.linalg.lstsq(A, np.array(y), rcond=None)
    fit = {"intercept": round(float(beta[0]), 3), "per_depth": round(float(beta[1]), 3), "per_n": round(float(beta[2]), 3),
           "cells": len(y)}
print(json.dumps({"model": sys.argv[3], "T": T, "cells": cells, "fit_settle_on_depth_and_n": fit}, indent=1))
