"""Collect results/*.json into one table per test (prints markdown, writes summary.json)."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
labels = sorted({os.path.basename(p)[4:-5] for p in glob.glob(os.path.join(R, "bfp_*.json"))})


def load(prefix, lab):
    p = os.path.join(R, f"{prefix}_{lab}.json")
    try:
        return json.load(open(p))
    except Exception:
        return None


out = {}
for lab in labels:
    b, pr, dv = load("bfp", lab), load("pairs", lab), load("dvn", lab)
    row = {}
    if b:
        for s in b["sets"]:
            key = s["set"].split()[0]
            ip = s["intermediate_pred"]
            peaks = {}
            for k, vals in ip["match_bf_k_by_iter"].items():
                k = int(k)
                if k < 3:
                    continue
                i = int(np.argmax(vals))
                peaks[k] = (round(vals[i], 2), i + 1)
            row[key] = {"acc_T": round(s["final_vertex_acc_at_T"], 3),
                        "peaks(k: value, iter)": peaks,
                        "settle_by_depth": s["graph_settle_by_depth"],
                        "rho_depth": round(s["graph_spearman_settle_vs_depth"], 2),
                        "rho_n": round(s["graph_spearman_settle_vs_n"], 2),
                        "settle_coef": {k: round(v, 3) for k, v in s["regression_settle_on_z(hops,dijkstra_rank,dist)"].items()},
                        "probe": s["distance_probe"][:5]}
    if pr:
        for k, v in pr.items():
            row.setdefault("pairs", {})[k] = {"worked_bf/same/dij": [round(v["worked_bf_first"], 2), round(v["worked_same"], 2),
                                                                      round(v["worked_dijkstra_first"], 2)],
                                               "worked_pairs": v["worked_pairs"],
                                               "all_bf_share_decided": round(v["bf_share_of_decided"], 2)}
    if dv:
        row["depth_vs_n_fit"] = dv["fit_settle_on_depth_and_n"]
        row["depth_vs_n_cells"] = {f"d{c['d']} n{c['n']}": (c["solved"], c["mean_settle"]) for c in dv["cells"]}
    out[lab] = row
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)

print("| model | set | acc@T | detour peaks k:(match, iter) | pairs worked BF/same/Dij | rho settle~depth / ~n |")
print("|---|---|---|---|---|---|")
for lab, row in out.items():
    for key in ("in-dist", "sparse", "antibf"):
        if key not in row:
            continue
        r = row[key]
        pk = " ".join(f"{k}:({v[0]},{v[1]})" for k, v in sorted(r["peaks(k: value, iter)"].items()) if k <= 12)
        pp = row.get("pairs", {}).get(key, {}).get("worked_bf/same/dij")
        print(f"| {lab} | {key} | {r['acc_T']} | {pk} | {pp} | {r['rho_depth']} / {r['rho_n']} |")
print()
print("| model | depth-vs-n fit: per depth level | per extra vertex | cells |")
print("|---|---|---|---|")
for lab, row in out.items():
    f = row.get("depth_vs_n_fit")
    if f:
        print(f"| {lab} | {f['per_depth']} | {f['per_n']} | {f['cells']} |")
