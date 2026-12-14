"""Read the distance probes on the costly-short-path graphs, where the model fails for l >= 6.

    python -m probes.costly_path                 # l = 5 (model right) and l = 7 (model wrong)
    python -m probes.costly_path --lengths 6 8 --save probes/results
    python -m probes.costly_path --lengths 7 --probe shared   # one bf probe for all iterations

Graph: cost_gap_graph(l, 1) from sssp_data/probe_graphs.py, source 0,
    path A: l edges of weight 0.1                        (cost 0.1 l, the true shortest path)
    path B: l - 2 edges of weight 0.1 (l + 1) / (l - 2)  (cost 0.1 (l + 1), fewer edges)
both ending at the end vertex n - 1.

For the end vertex and the last vertex of each path, plots the distance read from the node
state by the 'dist' probe of each iteration (iterations past the probes' range use the last
probe), against the true distance and what Bellman-Ford would hold after t steps. Needs
probes/data/activations.pt (python -m probes.collect).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from interpretability.plots import load_model, stablemax
from probes.collect import load_data
from sssp_model.registry import add_model_argument, output_dir
from probes.linear import fit_all, fit_shared, predict
from sssp_data.dataset import collate_padded
from sssp_data.labels import make_example
from sssp_data.probe_graphs import cost_gap_graph


def decode(model, probes, adj, weight, iterations=32, source=0):
    """Probe-decoded distance of every vertex after each iteration, the end vertex's parent
    probabilities, and the Bellman-Ford distances. probes: as in plot_case."""
    record = make_example(adj, weight, source)
    with torch.no_grad():
        out = model(collate_padded([record]), max_steps=iterations, early_stop=False, return_trace=True)
    decoded, parent_probs = [], []
    for t, step in enumerate(out["trace"], 1):
        p = probes[min(t, len(probes)) - 1]                       # probe for iteration t, or the last one
        decoded.append(predict(step["node_states"][0], p["w"], p["b"]).numpy())
        parent_probs.append(stablemax(step["logits"][0].double())[-1].numpy())
    bf = record["bf_dist"].numpy()                                  # (hop_depth + 1, n)
    bf_at = np.stack([bf[min(t, len(bf) - 1)] for t in range(1, iterations + 1)])
    return np.array(decoded), np.array(parent_probs), bf_at, record["dist"].numpy()


def plot_case(model, probes, L, iterations=32, axes=None, probe_name="per-iteration"):
    """Probe readings (top) and the end vertex's parent probabilities (bottom) for
    cost_gap_graph(L, 1). probes: fit_all(...)['dist'] (one probe per iteration), or a
    one-element list holding a fit_shared probe."""
    adj, weight = cost_gap_graph(L, 1.0)
    n = adj.shape[0]
    end, a_last, b_last = n - 1, L - 1, n - 2
    decoded, parent_probs, bf_at, dist = decode(model, probes, adj, weight, iterations)
    ts = np.arange(1, iterations + 1)

    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=(2, 1))
    ax = axes[0]
    for v, colour, name in ((a_last, "green", f"{a_last} (last on path A)"),
                            (b_last, "red", f"{b_last} (last on path B)"),
                            (end, "black", f"{end} (end vertex)")):
        ax.plot(ts, decoded[:, v], "o-", ms=3, color=colour, label=f"probe: {name}")
        ax.step(ts, np.where(np.isfinite(bf_at[:, v]), bf_at[:, v], np.nan), where="mid",
                color=colour, ls=":", lw=1.2, alpha=0.7)
    via_a, via_b = dist[a_last] + weight[a_last, end], dist[b_last] + weight[b_last, end]
    ax.axhline(via_a, color="green", lw=0.8, alpha=0.4)
    ax.axhline(via_b, color="red", lw=0.8, alpha=0.4)
    ax.text(iterations + 0.3, via_a, f"end via A = {via_a:.2f} (true)", va="center", fontsize=7, color="green")
    ax.text(iterations + 0.3, via_b, f"end via B = {via_b:.2f}", va="center", fontsize=7, color="red")
    if len(probes) > 1:
        ax.axvline(len(probes) + 0.5, color="0.7", ls="--", lw=0.8)
    ax.set_ylabel("decoded distance")
    ax.set_title(f"cost_gap_graph({L}, 1): solid = {probe_name} probe reading of the node state, "
                 f"dotted = Bellman-Ford after t steps", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ts, parent_probs[:, a_last], "o-", ms=3, color="green", label=f"P(parent = {a_last}), true")
    ax.plot(ts, parent_probs[:, b_last], "o-", ms=3, color="red", label=f"P(parent = {b_last})")
    if len(probes) > 1:
        ax.axvline(len(probes) + 0.5, color="0.7", ls="--", lw=0.8)
        ax.set_xlabel(f"iteration (dashed line: after {len(probes)}, the last probe is reused)")
    else:
        ax.set_xlabel("iteration (one shared probe for every iteration)")
    ax.set_ylabel("end vertex")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    print(f"\nl={L}: true d({a_last})={dist[a_last]:.2f}, d({b_last})={dist[b_last]:.2f}, "
          f"d({end})={dist[end]:.2f} (via B would be {via_b:.2f})")
    print("   t  " + "  ".join(f"{v:>6d}" for v in (a_last, b_last, end)) + "   P(A)")
    for t in range(min(iterations, 12)):
        print(f"  {t + 1:2d}  " + "  ".join(f"{decoded[t, v]:6.3f}" for v in (a_last, b_last, end))
              + f"   {parent_probs[t, a_last]:.3f}")
    print(f"  {iterations:2d}  " + "  ".join(f"{decoded[-1, v]:6.3f}" for v in (a_last, b_last, end))
          + f"   {parent_probs[-1, a_last]:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="default: the --model's file from probes.collect")
    add_model_argument(ap)
    ap.add_argument("--lengths", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--iterations", type=int, default=32)
    ap.add_argument("--probe", choices=("per-iteration", "shared"), default="per-iteration",
                    help="per-iteration 'dist' probes, or one 'bf' probe fitted on all iterations")
    ap.add_argument("--save", type=Path, help="directory to save the plot as PNG instead of showing it")
    args = ap.parse_args()

    data = load_data(args.data, args.model)
    if args.save:
        args.save = output_dir(args.save, args.model)
    if args.probe == "shared":
        probes = [fit_shared(data, "bf")]            # one probe, used at every iteration
    else:
        probes = fit_all(data, ["dist"])["dist"]
    model = load_model(args.model)

    fig, axes = plt.subplots(2, len(args.lengths), figsize=(8 * len(args.lengths), 7),
                             sharex=True, height_ratios=(2, 1), squeeze=False)
    for j, L in enumerate(args.lengths):
        plot_case(model, probes, L, args.iterations, axes[:, j], args.probe)
    fig.tight_layout()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        path = args.save / f"costly_path_{'_'.join(map(str, args.lengths))}_{args.probe}.png"
        fig.savefig(path, dpi=100)
        print(f"saved {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
