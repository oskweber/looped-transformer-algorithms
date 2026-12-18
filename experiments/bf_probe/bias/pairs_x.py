"""Pairwise test: when Bellman-Ford order (edge count) and Dijkstra order (distance) disagree, which does the model follow?"""
import sys, json, numpy as np, torch
from torch.utils.data import DataLoader
REPO = sys.argv[1]; sys.path.insert(0, REPO)
from sssp_data import collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
m = GraphFPRM(FPRMConfig(**ck["config"])); m.load_state_dict(ck["model"]); m.eval()
import os
T = int(os.environ.get("T", 24)); torch.set_num_threads(int(os.environ.get("NT", 4)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from antibf import generate_antibf
SETS = {"in-dist": dict(num=1500, n_min=8, n_max=16, ps=[0.1, 0.2, 0.3], seed=4242),
        "sparse": dict(num=800, n_min=20, n_max=32, ps=[0.1], seed=4243),
        "antibf": dict(num=600, n_min=8, n_max=24, seed=4244, family="antibf")}
res = {}
for name, c in SETS.items():
    recs = (generate_antibf(c["num"], c["n_min"], c["n_max"], seed=c["seed"]) if c.get("family")
            else generate_examples(c["num"], c["n_min"], c["n_max"], c["ps"], seed=c["seed"]))
    bf = dj = tie = 0
    bf2 = dj2 = tie2 = 0
    for b in DataLoader(recs, batch_size=50, collate_fn=collate_padded):
        with torch.no_grad():
            out = m(b, max_steps=T, return_trace=True, early_stop=False)
        P = torch.stack([t["logits"].argmax(-1) for t in out["trace"]]).numpy()
        pred = b["pred"].numpy(); valid = (b["node_mask"] & b["reachable"]).numpy()
        ok = P == pred[None]
        okf = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)
        for i in range(P.shape[1]):
            vs = [v for v in np.flatnonzero(valid[i]) if v != int(b["source"][i]) and okf[-1, i, v]]
            st = {v: int(np.argmax(okf[:, i, v])) + 1 for v in vs}
            h = b["hops"][i].numpy(); r = b["dijkstra_order"][i].numpy()
            for a in vs:
                for z in vs:
                    # a: more edges but closer (Dijkstra first); z: fewer edges but farther (BF first)
                    if h[a] > h[z] and r[a] < r[z]:
                        if st[z] < st[a]: bf += 1
                        elif st[a] < st[z]: dj += 1
                        else: tie += 1
                        if st[a] > 1 and st[z] > 1:
                            if st[z] < st[a]: bf2 += 1
                            elif st[a] < st[z]: dj2 += 1
                            else: tie2 += 1
    n = bf + dj + tie
    res[name] = dict(pairs=n, bf_first=bf / n, dijkstra_first=dj / n, same_iter=tie / n,
                     bf_share_of_decided=bf / max(bf + dj, 1),
                     worked_pairs=bf2 + dj2 + tie2, worked_bf_first=bf2 / max(bf2 + dj2 + tie2, 1),
                     worked_dijkstra_first=dj2 / max(bf2 + dj2 + tie2, 1), worked_same=tie2 / max(bf2 + dj2 + tie2, 1))
print(json.dumps(res, indent=1))
