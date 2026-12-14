"""Fit one linear probe per iteration on the saved node states (see probes/collect.py).

    python -m probes.linear                          # plots in windows
    python -m probes.linear --save probes/results    # plots saved as PNG files instead
    python -m probes.linear --targets bf --shared    # also one 'bf' probe for all iterations

Each probe is ridge regression, solved in closed form (no training loop): for iteration t,
target(v) ~ w_t . x_t(v) + b_t, fitted on 80% of the graphs and scored on the other 20%
(split by graph). fit_all fits one probe per iteration; fit_shared fits a single probe on
the states of all iterations pooled together. The probe weights are returned, not saved:
refitting takes a few seconds.

Targets (only vertices where the target is finite are used):
    dist      true distance from the source
    bf        Bellman-Ford distance after t steps (shortest path with at most t edges)
    hops      number of edges on the true shortest path
    shuffled  true distances randomly permuted over vertices: a control, should give R^2 ~ 0
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from probes.collect import load_data
from sssp_model.registry import add_model_argument, output_dir
TARGETS = ("dist", "bf", "hops", "shuffled")


def fit_ridge(X, y, ridge=1e-3):
    """Least squares w, b minimising |X w + b - y|^2 + ridge |w|^2 (bias not penalised)."""
    X, y = X.double(), y.double()
    x_mean, y_mean = X.mean(0), y.mean()
    Xc = X - x_mean
    A = Xc.T @ Xc + ridge * len(X) * torch.eye(X.shape[1], dtype=X.dtype)
    w = torch.linalg.solve(A, Xc.T @ (y - y_mean))
    return w, y_mean - x_mean @ w


def predict(X, w, b):
    """Probe output w . x + b for each row x of X."""
    return X.double() @ w + b


def target_values(data, name, t, shuffle_perm=None):
    """(values, usable mask) over all vertices for iteration t (counted from 1).
    shuffle_perm: vertex permutation, only needed for the 'shuffled' target."""
    if name == "dist":
        y = data["dist"]
    elif name == "bf":
        y = data["bf_dist"][t - 1]
    elif name == "hops":
        y = data["hops"].float()
    elif name == "shuffled":
        y = data["dist"][shuffle_perm]
    else:
        raise ValueError(f"unknown target {name!r}, choose from {TARGETS}")
    return y, torch.isfinite(y) & (y >= 0)


def split_by_graph(graph, test_frac=0.2, seed=0):
    """Boolean mask over vertices: True for vertices of the test graphs."""
    graphs = graph.unique()
    rng = np.random.default_rng(seed)
    test_graphs = torch.from_numpy(rng.permutation(graphs.numpy())[: int(test_frac * len(graphs))])
    return torch.isin(graph, test_graphs)


def fit_all(data, targets=TARGETS, ridge=1e-3, test_frac=0.2, seed=0):
    """Fit one probe per (target, iteration).

    Returns {target: [result for t = 1 .. T]}, each result a dict with the probe (w, b), its
    test scores (r2, mae), and the test vertices' indices and predictions (test_index, pred).
    """
    T = data["states"].shape[0]
    test = split_by_graph(data["graph"], test_frac, seed)
    # Shuffle among reachable vertices only, so the control has the same target distribution.
    reach = torch.nonzero(data["reachable"]).flatten()
    perm = torch.arange(len(test))
    perm[reach] = reach[torch.from_numpy(np.random.default_rng(seed).permutation(len(reach)))]

    results = {}
    for name in targets:
        results[name] = []
        for t in range(1, T + 1):
            y, ok = target_values(data, name, t, perm)
            X = data["states"][t - 1]
            tr, te = ok & ~test, ok & test
            w, b = fit_ridge(X[tr], y[tr], ridge)
            pred = predict(X[te], w, b)
            err = pred - y[te].double()
            r2 = 1 - (err ** 2).sum() / ((y[te].double() - y[te].double().mean()) ** 2).sum()
            results[name].append(dict(t=t, w=w, b=b, r2=r2.item(), mae=err.abs().mean().item(),
                                      test_index=torch.nonzero(te).flatten(), pred=pred))
        print(f"{name:9s} R^2 by iteration: " + " ".join(f"{r['r2']:.2f}" for r in results[name]))
    return results


def fit_shared(data, name="bf", iterations=None, ridge=1e-3, test_frac=0.2, seed=0):
    """One probe for all iterations: fitted on the states of every iteration in `iterations`
    (default all) pooled together, each paired with that iteration's target.

    Returns dict(w, b, rows), rows[k] = test R^2 / MAE of the shared probe at iteration t,
    for every t (including ones it was not fitted on).
    """
    T = data["states"].shape[0]
    iterations = list(range(1, T + 1)) if iterations is None else list(iterations)
    if name == "shuffled":
        raise ValueError("a shared probe on the 'shuffled' control is not meaningful")
    test = split_by_graph(data["graph"], test_frac, seed)
    Xs, ys = [], []
    for t in iterations:
        y, ok = target_values(data, name, t)
        Xs.append(data["states"][t - 1][ok & ~test])
        ys.append(y[ok & ~test])
    w, b = fit_ridge(torch.cat(Xs), torch.cat(ys), ridge)

    rows = []
    for t in range(1, T + 1):
        y, ok = target_values(data, name, t)
        te = ok & test
        truth = y[te].double()
        err = predict(data["states"][t - 1][te], w, b) - truth
        r2 = 1 - (err ** 2).sum() / ((truth - truth.mean()) ** 2).sum()
        rows.append(dict(t=t, r2=r2.item(), mae=err.abs().mean().item()))
    print(f"shared {name} probe (fitted on iterations {iterations[0]}..{iterations[-1]}) R^2 by iteration: "
          + " ".join(f"{r['r2']:.2f}" for r in rows))
    return dict(w=w, b=b, rows=rows)


def plot_r2(results):
    """Test R^2 against iteration, one line per target."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, rows in results.items():
        ax.plot([r["t"] for r in rows], [r["r2"] for r in rows], "o-", ms=3, label=name)
    ax.set_xlabel("iteration t (probe fitted on the node states after iteration t)")
    ax.set_ylabel("test R^2")
    ax.set_ylim(min(-0.05, min(r["r2"] for rows in results.values() for r in rows)), 1.02)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_title("Linear probes on node states, one per iteration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_error_by_hops(data, rows, name="dist", min_count=20):
    """Heatmap of the probe's mean absolute error, iteration t against true hop count h.
    rows: fit_all(...)[name] for name 'dist', 'bf' or 'hops'."""
    hops = data["hops"]
    T, H = len(rows), int(hops.max()) + 1
    mae = np.full((H, T), np.nan)
    for r in rows:
        h = hops[r["test_index"]]
        truth = target_values(data, name, r["t"])[0]
        err = (r["pred"] - truth[r["test_index"]].double()).abs()
        for k in range(H):
            sel = h == k
            if sel.sum() >= min_count:
                mae[k, r["t"] - 1] = err[sel].mean()
    keep = ~np.isnan(mae).all(1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(mae[keep], aspect="auto", origin="lower", cmap="viridis",
                   extent=(0.5, T + 0.5, -0.5, keep.sum() - 0.5))
    ax.set_yticks(range(keep.sum()), [str(k) for k in np.flatnonzero(keep)])
    ax.plot([0.5, T + 0.5], [0.5, T + 0.5], color="white", ls="--", lw=1, label="t = h")
    ax.set_ylim(-0.5, keep.sum() - 0.5)          # the t = h line would otherwise stretch the axis
    ax.set_xlabel("iteration t")
    ax.set_ylabel("hop count h of the vertex")
    ax.set_title(f"'{name}' probe: mean absolute error on test vertices (cells with >= {min_count})")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, label="mean |prediction - target|")
    fig.tight_layout()
    return fig


def plot_scatter(data, rows, t=None):
    """Predicted against true distance for the 'dist' probe at iteration t (default: last)."""
    r = rows[-1] if t is None else rows[t - 1]
    truth = data["dist"][r["test_index"]].numpy()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(truth, r["pred"].numpy(), s=3, alpha=0.3)
    top = float(np.max(truth))
    ax.plot([0, top], [0, top], color="0.5", ls="--", lw=1, label="prediction = truth")
    ax.set_xlabel("true distance")
    ax.set_ylabel("probe prediction")
    ax.set_title(f"'dist' probe after iteration {r['t']} (test vertices)")
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def plot_shared(per_iteration, shared, name):
    """Test R^2 of the per-iteration probes against the single shared probe."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["t"] for r in per_iteration], [r["r2"] for r in per_iteration], "o-", ms=3,
            label="separate probe per iteration")
    ax.plot([r["t"] for r in shared["rows"]], [r["r2"] for r in shared["rows"]], "s-", ms=3,
            label="one probe, fitted on all iterations")
    ax.set_xlabel("iteration t")
    ax.set_ylabel(f"test R^2 ('{name}' target)")
    ax.set_title(f"'{name}': shared probe against one probe per iteration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="default: the --model's file from probes.collect")
    add_model_argument(ap)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--ridge", type=float, default=1e-3, help="ridge penalty, relative to the number of vertices")
    ap.add_argument("--shared", action="store_true",
                    help="also fit one probe for all iterations, for each target except 'shuffled'")
    ap.add_argument("--save", type=Path, help="directory to save the plots as PNG instead of showing them")
    args = ap.parse_args()

    data = load_data(args.data, args.model)
    if args.save:
        args.save = output_dir(args.save, args.model)
    T, V, D = data["states"].shape
    print(f"{V} vertices from {len(data['graph'].unique())} graphs, {T} iterations, node dim {D}")
    results = fit_all(data, args.targets, args.ridge)

    figs = {"r2_by_iteration": plot_r2(results)}
    if "dist" in results:
        figs["dist_error_by_hops"] = plot_error_by_hops(data, results["dist"], "dist")
        figs["dist_scatter_final"] = plot_scatter(data, results["dist"])
    if "bf" in results:
        figs["bf_error_by_hops"] = plot_error_by_hops(data, results["bf"], "bf")
    if args.shared:
        for name in args.targets:
            if name != "shuffled":
                shared = fit_shared(data, name, ridge=args.ridge)
                figs[f"{name}_shared"] = plot_shared(results[name], shared, name)

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(args.save / f"{name}.png", dpi=100)
        print(f"saved {len(figs)} plots to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
