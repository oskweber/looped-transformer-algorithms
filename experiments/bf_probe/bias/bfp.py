"""Does the looped SSSP transformer run a Bellman-Ford-like procedure?

For each loop iteration t we decode the model's predecessor choice (its own decoder) and
compare it with synchronous Bellman-Ford after k rounds (bf_pred[k]) and with Dijkstra.

Tests
  1. Settle iteration vs hops: per vertex, the first iteration from which the model's
     predecessor is correct and stays correct. BF predicts it grows with the vertex's hop
     count h(v) (BF settles v at round h(v)); Dijkstra predicts it follows settle rank.
     Reported: mean settle iteration per hop count, Spearman correlations, and a
     regression on hops + Dijkstra rank + distance together.
  2. Intermediate predecessors: where BF after k rounds holds a *suboptimal* predecessor
     (a shorter-hop but longer path), does the model at some iteration hold that same
     predecessor? This is the BF-specific signature; a "jump to the answer" model would not.
  3. Graph-level: iteration at which the whole tree becomes and stays correct vs hop depth.
  4. Linear distance probe on node states per iteration: target true distance vs BF k-hop
     distance (k = t), same vertices, 5-fold CV R^2.

Usage: python bf_probe.py <repo_dir> <weights.pt> <label>
"""
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = sys.argv[1]
sys.path.insert(0, REPO)
from sssp_data import collate_padded, generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402

WEIGHTS, LABEL = sys.argv[2], sys.argv[3]
import os
T = int(os.environ.get("T", 24))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from antibf import generate_antibf  # noqa: E402
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("NT", 4)))

ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
model = GraphFPRM(FPRMConfig(**ck["config"]))
model.load_state_dict(ck["model"])
model.eval()

SETS = {
    "in-dist n8-16 p.1-.3": dict(num=1500, n_min=8, n_max=16, ps=[0.1, 0.2, 0.3], seed=4242),
    "sparse n20-32 p.1 (deep)": dict(num=800, n_min=20, n_max=32, ps=[0.1], seed=4243),
    "antibf n8-24": dict(num=600, n_min=8, n_max=24, seed=4244, family="antibf"),
}


def rankdata(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    # average ties
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(vals))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def ols_r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - res.var() / y.var(), beta


def cv_ridge_r2(X, y, lam=1e-2, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    preds = np.empty(len(y))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        Xtr = np.column_stack([np.ones(len(tr)), X[tr]])
        A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
        beta = np.linalg.solve(A, Xtr.T @ y[tr])
        preds[te] = np.column_stack([np.ones(len(te)), X[te]]) @ beta
    return float(1 - ((y - preds) ** 2).mean() / y.var())


def run_set(name, cfg):
    if cfg.get("family") == "antibf":
        recs = generate_antibf(cfg["num"], cfg["n_min"], cfg["n_max"], seed=cfg["seed"])
    else:
        recs = generate_examples(cfg["num"], cfg["n_min"], cfg["n_max"], cfg["ps"], seed=cfg["seed"])
    V = dict(settle=[], hops=[], drank=[], dist=[], final_ok=[])
    G = dict(settle=[], depth=[], n=[])
    # test 2: counts[t, k] of model==bf_pred[k] on suboptimal-intermediate (v, k) cells
    Kmax = 24
    inter_hit = np.zeros((T, Kmax))
    inter_final = np.zeros((T, Kmax))
    inter_cnt = np.zeros(Kmax)
    inter_any = [0, 0]  # (v,k) cells where model ever (t<=T) held bf's suboptimal pred
    inter_any_rand = [0.0, 0]
    # test 4: probe features
    probe_X = [[] for _ in range(T)]
    probe_true, probe_bf = [], [[] for _ in range(T)]
    acc_t = np.zeros(T)
    nv = 0
    for b in DataLoader(recs, batch_size=50, collate_fn=collate_padded):
        with torch.no_grad():
            out = model(b, max_steps=T, return_trace=True, early_stop=False)
        P = torch.stack([tr["logits"].argmax(-1) for tr in out["trace"]]).numpy()  # (T,B,N)
        X = torch.stack([tr["node_states"] for tr in out["trace"]]).numpy()       # (T,B,N,D)
        pred = b["pred"].numpy()
        valid = (b["node_mask"] & b["reachable"]).numpy()
        src = b["source"].numpy()
        hops = b["hops"].numpy()
        drank = b["dijkstra_order"].numpy()
        dist = b["dist"].numpy()
        bfp = b["bf_pred"].numpy()   # (B,K,N)
        bfd = b["bf_dist"].numpy()
        adj = b["adj"].numpy()
        B, N = pred.shape
        K = bfp.shape[1]
        correct = P == pred[None]                     # (T,B,N)
        acc_t += (correct & valid[None]).sum((1, 2))
        nv += valid.sum()
        # suffix-all-correct: ok_from[t] = correct at all t'>=t
        ok_from = np.flip(np.cumprod(np.flip(correct, 0), 0), 0).astype(bool)
        for i in range(B):
            vs = [v for v in np.flatnonzero(valid[i]) if v != src[i]]
            graph_ok = True
            for v in vs:
                okt = ok_from[:, i, v]
                fin = bool(okt[-1])
                V["final_ok"].append(fin)
                V["hops"].append(hops[i, v]); V["drank"].append(drank[i, v]); V["dist"].append(dist[i, v])
                V["settle"].append(int(np.argmax(okt)) + 1 if fin else -1)
                graph_ok &= fin
                indeg = adj[i, :, v].sum()
                for k in range(1, min(K, Kmax)):
                    u = bfp[i, k, v]
                    if u == v or u == pred[i, v]:
                        continue
                    # BF round k holds a reached-but-suboptimal predecessor u for v
                    inter_cnt[k] += 1
                    inter_hit[:, k] += P[:, i, v] == u
                    inter_final[:, k] += P[:, i, v] == pred[i, v]
                    if k == 1 or bfp[i, k - 1, v] != u:  # count each distinct BF intermediate once
                        inter_any[0] += int((P[:, i, v] == u).any()); inter_any[1] += 1
                        inter_any_rand[0] += 1.0 / max(indeg - 1, 1); inter_any_rand[1] += 1
            if vs:
                full = ok_from[:, i][:, vs].all(1)
                G["settle"].append(int(np.argmax(full)) + 1 if full[-1] else -1)
                G["depth"].append(int(hops[i].max())); G["n"].append(int(b["n"][i]))
            # probe data
            for v in vs:
                probe_true.append(dist[i, v])
                for t in range(T):
                    probe_X[t].append(X[t, i, v])
                    kk = min(t + 1, K - 1)
                    probe_bf[t].append(bfd[i, kk, v])
    S = {k: np.array(v) for k, v in V.items()}
    ok = S["final_ok"]
    res = {"set": name, "vertices": int(len(ok)), "final_vertex_acc_at_T": float(ok.mean()),
           "pred_acc_by_iter": [round(float(a), 4) for a in acc_t / nv]}
    # Test 1
    s, h, r, d = S["settle"][ok], S["hops"][ok], S["drank"][ok], S["dist"][ok]
    res["settle_by_hops"] = {int(hh): [round(float(s[h == hh].mean()), 2), int((h == hh).sum())]
                             for hh in np.unique(h) if (h == hh).sum() >= 20}
    res["spearman_settle_vs"] = {"hops": spearman(s, h), "dijkstra_rank": spearman(s, r),
                                 "distance": spearman(s, d)}
    z = lambda a: (a - a.mean()) / a.std()
    r2_all, beta = ols_r2(np.column_stack([z(h), z(r), z(d)]), s.astype(float))
    res["regression_settle_on_z(hops,dijkstra_rank,dist)"] = {
        "R2": float(r2_all), "coef_hops": float(beta[1]), "coef_drank": float(beta[2]),
        "coef_dist": float(beta[3]),
        "R2_hops_only": float(ols_r2(z(h)[:, None], s.astype(float))[0]),
        "R2_drank_only": float(ols_r2(z(r)[:, None], s.astype(float))[0]),
        "R2_dist_only": float(ols_r2(z(d)[:, None], s.astype(float))[0])}
    # Test 2
    ks = [k for k in range(1, Kmax) if inter_cnt[k] >= 30]
    res["intermediate_pred"] = {
        "cells_per_k": {k: int(inter_cnt[k]) for k in ks},
        "match_bf_k_by_iter": {k: [round(float(x), 3) for x in inter_hit[:16, k] / inter_cnt[k]] for k in ks},
        "match_final_by_iter": {k: [round(float(x), 3) for x in inter_final[:16, k] / inter_cnt[k]] for k in ks},
        "ever_held_bf_intermediate": inter_any[0] / max(inter_any[1], 1),
        "ever_held_cells": inter_any[1],
        "chance_one_iter_uniform_in_neighbour": inter_any_rand[0] / max(inter_any_rand[1], 1)}
    # Test 3
    g = {k: np.array(v) for k, v in G.items()}
    m = g["settle"] > 0
    res["graph_settle_by_depth"] = {int(dd): [round(float(g["settle"][m & (g["depth"] == dd)].mean()), 2),
                                              int((m & (g["depth"] == dd)).sum())]
                                    for dd in np.unique(g["depth"]) if (m & (g["depth"] == dd)).sum() >= 10}
    res["graph_spearman_settle_vs_depth"] = spearman(g["settle"][m], g["depth"][m])
    res["graph_spearman_settle_vs_n"] = spearman(g["settle"][m], g["n"][m])
    # Test 4: linear probe, vertices where BF k-hop distance is finite at every t (same set for both targets)
    yt = np.array(probe_true)
    ybf = np.array(probe_bf)                                    # (T, M)
    rows = []
    for t in [x for x in [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63] if x < T]:
        keep = np.isfinite(ybf[t])
        Xt = np.array(probe_X[t])[keep]
        rows.append({"iter": t + 1,
                     "R2_true_dist": round(cv_ridge_r2(Xt, yt[keep]), 3),
                     "R2_bf_khop_dist(k=iter)": round(cv_ridge_r2(Xt, ybf[t][keep]), 3),
                     "frac_bf_differs": round(float((np.abs(ybf[t][keep] - yt[keep]) > 1e-5).mean()), 3)})
    res["distance_probe"] = rows
    return res


results = {"model": LABEL, "T": T, "sets": [run_set(n, c) for n, c in SETS.items()]}
print(json.dumps(results, indent=1))
