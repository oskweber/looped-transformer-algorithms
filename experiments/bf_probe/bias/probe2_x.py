"""Distance probe with two alignments: BF k-hop distance for k = iteration and k = 2 * iteration (sparse set)."""
import json, sys
import numpy as np, torch
from torch.utils.data import DataLoader
REPO = sys.argv[1]; sys.path.insert(0, REPO)
from sssp_data import collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
m = GraphFPRM(FPRMConfig(**ck["config"])); m.load_state_dict(ck["model"]); m.eval()
T = 8
recs = generate_examples(800, 20, 32, [0.1], seed=4243)
X = [[] for _ in range(T)]; yt = []; yb = {1: [[] for _ in range(T)], 2: [[] for _ in range(T)]}
for b in DataLoader(recs, batch_size=50, collate_fn=collate_padded):
    with torch.no_grad():
        out = m(b, max_steps=T, return_trace=True, early_stop=False)
    S = torch.stack([t["node_states"] for t in out["trace"]]).numpy()
    valid = (b["node_mask"] & b["reachable"]).numpy(); src = b["source"].numpy()
    dist = b["dist"].numpy(); bfd = b["bf_dist"].numpy(); K = bfd.shape[1]
    for i in range(S.shape[1]):
        for v in np.flatnonzero(valid[i]):
            if v == src[i]:
                continue
            yt.append(dist[i, v])
            for t in range(T):
                X[t].append(S[t, i, v])
                for f in (1, 2):
                    yb[f][t].append(bfd[i, min(f * (t + 1), K - 1), v])


def cv(Xm, y, lam=1e-2, folds=5):
    idx = np.random.default_rng(0).permutation(len(y)); pred = np.empty(len(y))
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        A = np.column_stack([np.ones(len(tr)), Xm[tr]])
        beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        pred[te] = np.column_stack([np.ones(len(te)), Xm[te]]) @ beta
    return float(1 - ((y - pred) ** 2).mean() / y.var())


yt = np.array(yt); rows = []
for t in range(1, T):
    r = {"iter": t + 1}
    for f in (1, 2):
        yk = np.array(yb[f][t]); keep = np.isfinite(yk); Xt = np.array(X[t])[keep]
        r[f"R2_true_k{f}set"] = round(cv(Xt, yt[keep]), 4)
        r[f"R2_bf_k{f}"] = round(cv(Xt, yk[keep]), 4)
    rows.append(r)
print(json.dumps(rows))
