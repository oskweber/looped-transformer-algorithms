"""PCA of edge (pair) states and node states over many random graphs and iterations.

The model runs a fixed number of iterations on random ER graphs; every state after every
iteration is collected. Three figures:

  edge_pca.png       PCA of the states of real edges u -> v (p[v, u]): coloured by what happens to
                     the edge (correct = u is v's true parent; losing edges pruned or not, pruned =
                     |p| > 30 at the last iteration), coloured by iteration, and PC1 over iterations.
                     The pruned vector (interpretability/vectors/pruned_vector_<model>.pt), if there
                     is one for this model, is marked; non-edge pairs are projected for comparison.
  edge_line_slack.png  only the unpruned edge states (|p| <= 30, iterations >= 8): losing edges
                     coloured by slack d(u) + w - d(v), correct edges by d(u) - w.
  node_pca.png       PCA of node states, iterations >= 8: odd and even iterations together
                     (coloured by parity), and each parity on its own, coloured by distance.

Variance explained and the correlations of the main components are printed.

    python -m interpretability.pca_states
    python -m interpretability.pca_states --model run4591 --graphs 64
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.plots import load_model
from sssp_data.dataset import collate_padded
from sssp_data.graphs import sample_er_graph
from sssp_data.labels import make_example
from sssp_model.registry import add_model_argument, model_slug, output_dir

PRUNED = 30.0       # |p| above this counts as pruned
LATE = 8            # "late" iterations start here
VECTORS = Path(__file__).resolve().parent / "vectors"


def run_graphs(model, graphs, iterations):
    """Run the model; return the batch and the states after each iteration."""
    batch = collate_padded([make_example(adj, weight, 0) for adj, weight in graphs])
    with torch.no_grad():
        trace = model(batch, max_steps=iterations, early_stop=False, return_trace=True)["trace"]
    return batch, trace


def pca(X):
    """Mean, principal directions (rows) and share of variance of each."""
    mean = X.mean(0)
    _, s, directions = np.linalg.svd(X - mean, full_matrices=False)
    return mean, directions, s ** 2 / (s ** 2).sum()


def edge_data(batch, trace):
    """Edge states (T, E, P), plus per edge: kind, slack, d(u), w; and non-edge states (T, M, P)."""
    mask, pred = batch["node_mask"], batch["pred"]
    reach = batch["reachable"] & mask
    adj = batch["adj"].bool().transpose(1, 2) & reach[:, :, None] & reach[:, None, :]   # [g, v, u]: edge u -> v
    g, v, u = torch.nonzero(adj, as_tuple=True)
    dist, weight = batch["dist"].double(), batch["weight"].transpose(1, 2).double()
    correct = (u == pred[g, v]) & (v != batch["source"][g])
    slack = dist[g, u] + weight[g, v, u] - dist[g, v]
    slack = torch.where(correct | (slack < 1e-5), 0.0, slack)           # float32 distances: tiny slack is 0
    X = torch.stack([step["pair_states"][g, v, u] for step in trace]).double().numpy()
    pruned = np.linalg.norm(X[-1], axis=-1) > PRUNED
    kind = np.where(correct.numpy(), 0, np.where(pruned, 2, 1))        # 0 correct, 1 losing kept, 2 losing pruned
    real = mask[:, :, None] & mask[:, None, :] & ~torch.eye(mask.shape[1], dtype=torch.bool)
    non_edge = real & ~batch["adj"].bool().transpose(1, 2)
    N = torch.stack([step["pair_states"][non_edge][::20] for step in trace]).double().numpy()
    return X, kind, slack.numpy(), dist[g, u].numpy(), weight[g, v, u].numpy(), N


def plot_edges(X, kind, N, pruned_vector, title, out):
    T = X.shape[0]
    flat = X.reshape(-1, X.shape[-1])
    mean, directions, var = pca(flat)
    if np.median((X[-1, kind == 2] - mean) @ directions[0]) < 0:       # orient PC1: pruned edges positive
        directions[0] *= -1
    pcs = directions[:2]
    print(f"edge states: {X.shape[1]} edges x {T} iterations; variance explained by PC1..: "
          + " ".join(f"{v:.1%}" for v in var[:4]))
    Z = (X - mean) @ pcs.T                                             # (T, E, 2)
    its = np.broadcast_to(np.arange(1, T + 1)[:, None], Z.shape[:2])
    kinds = np.broadcast_to(kind, Z.shape[:2])
    rng = np.random.default_rng(0)
    pick = rng.permutation(Z.shape[0] * Z.shape[1])[:20000]
    Zf, itf, kf = Z.reshape(-1, 2)[pick], its.reshape(-1)[pick], kinds.reshape(-1)[pick]
    Zn = ((N - mean) @ pcs.T).reshape(-1, 2)

    fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))
    names = {0: ("tab:blue", "correct edges"), 1: ("tab:orange", "losing, never pruned"),
             2: ("red", "losing, pruned by the last iteration")}
    for k in (2, 1, 0):
        colour, name = names[k]
        sel = kf == k
        ax[0].scatter(Zf[sel, 0], Zf[sel, 1], s=3, c=colour, alpha=0.35, label=name, rasterized=True)
    ax[0].scatter(Zn[::4, 0], Zn[::4, 1], s=3, c="0.6", alpha=0.2, label="non-edges (projected)", rasterized=True)
    ax[0].set_title("Edge states, coloured by what happens to the edge")
    sc = ax[1].scatter(Zf[:, 0], Zf[:, 1], s=3, c=itf, cmap="viridis", alpha=0.5, rasterized=True)
    fig.colorbar(sc, ax=ax[1], label="iteration")
    ax[1].set_title("Same, coloured by iteration")
    if pruned_vector is not None:
        zp = (pruned_vector - mean) @ pcs.T
        cos = pruned_vector @ directions[0] / np.linalg.norm(pruned_vector)
        print(f"  pruned vector: cosine with PC1 {cos:+.3f}, with PC2 {pruned_vector @ directions[1] / np.linalg.norm(pruned_vector):+.3f}")
        for a in ax[:2]:
            a.scatter(*zp, marker="*", s=500, c="black", edgecolor="white", zorder=5)
            a.annotate("pruned vector", zp, xytext=(zp[0] - 12, zp[1] - 1.5), fontsize=11, fontweight="bold")
        title += f"; cosine(pruned vector, PC1) = {cos:+.2f}"
    for a in ax[:2]:
        a.set(xlabel=f"PC1 ({var[0]:.0%} of variance)", ylabel=f"PC2 ({var[1]:.0%} of variance)")
        a.grid(alpha=0.3)
    ax[0].legend(markerscale=4, fontsize=9, loc="lower left")
    for k in (0, 1, 2):
        colour, name = names[k]
        if (kind == k).any():
            ax[2].plot(range(1, T + 1), np.median(Z[:, kind == k, 0], axis=1), color=colour, lw=2, label=name)
    if pruned_vector is not None:
        ax[2].axhline(zp[0], color="black", ls="--", label="pruned vector")
    ax[2].set(title="PC1 over iterations (median)", xlabel="iteration", ylabel="PC1")
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "edge_pca.png", dpi=85)
    plt.close(fig)
    return mean, pcs


def plot_edge_line(X, kind, slack, d_u, w, mean, pcs, title, out):
    """Only the unpruned edge states (|p| <= PRUNED) at iterations >= LATE."""
    Z = (X[LATE - 1:] - mean) @ pcs.T
    on_line = np.linalg.norm(X[LATE - 1:], axis=-1) <= PRUNED
    edge = np.broadcast_to(np.arange(X.shape[1]), on_line.shape)[on_line]
    P = Z[on_line]
    correct = kind[edge] == 0
    s, x = slack[edge], (d_u - w)[edge]
    print(f"unpruned edge states (|p| <= {PRUNED:g}, iterations >= {LATE}): {len(P)}, of which {(~correct).sum()} losing")
    edges = np.quantile(P[:, 0], [0, .25, .5, .75, 1])
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (P[:, 0] >= lo) & (P[:, 0] <= hi)
        losing = sel & ~correct
        if sel.any():
            median = f"{np.median(s[losing]):.3f}" if losing.any() else "-"
            print(f"  PC1 {lo:6.1f} to {hi:6.1f}: {sel.sum():6d} states, {losing.sum() / sel.sum():6.1%} losing, median slack of those {median}")

    fig, ax = plt.subplots(1, 2, figsize=(17, 7))
    ax[0].scatter(P[correct, 0], P[correct, 1], s=5, c="0.75", label=f"correct edges, slack 0 ({correct.sum()})", rasterized=True)
    if (~correct).any():
        lo, hi = np.percentile(s[~correct], [2, 98])
        sc = ax[0].scatter(P[~correct, 0], P[~correct, 1], s=9, c=s[~correct], cmap="plasma", norm=LogNorm(lo, hi),
                           rasterized=True, label=f"losing edges, coloured by slack ({(~correct).sum()})")
        fig.colorbar(sc, ax=ax[0], label="slack d(u) + w - d(v) (log scale)")
    ax[0].legend(markerscale=2, loc="lower right")
    ax[0].set_title("Unpruned edges: losing edges coloured by slack")
    lo, hi = np.percentile(x[correct], [2, 98])
    sc = ax[1].scatter(P[correct, 0], P[correct, 1], s=5, c=x[correct], cmap="viridis", vmin=lo, vmax=hi, rasterized=True)
    fig.colorbar(sc, ax=ax[1], label="d(u) - w")
    ax[1].scatter(P[~correct, 0], P[~correct, 1], s=5, c="0.8", rasterized=True)
    ax[1].set_title("Correct edges only, coloured by d(u) - w (losing edges grey)")
    for a in ax:
        a.set(xlabel="PC1", ylabel="PC2")
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "edge_line_slack.png", dpi=85)
    plt.close(fig)


def plot_nodes(batch, trace, title, out):
    mask = batch["node_mask"] & batch["reachable"]
    X = np.stack([step["node_states"][mask].double().numpy() for step in trace])   # (T, V, D)
    dist = batch["dist"][mask].double().numpy()
    T = X.shape[0]
    sets = {"even": list(range(LATE, T + 1, 2)), "odd": list(range(LATE + 1, T + 1, 2)), "all": list(range(LATE, T + 1))}
    fits = {}
    for name, its in sets.items():
        Y = np.concatenate([X[t - 1] for t in its])
        mean, directions, var = pca(Y)
        fits[name] = (Y, mean, directions, var, its)
        Z = (Y - mean) @ directions[:2].T
        d = np.tile(dist, len(its))
        line = f"node states, {name} iterations {its[0]}-{its[-1]}: variance PC1 {var[0]:.1%}, PC2 {var[1]:.1%}; " \
               f"corr with distance PC1 {np.corrcoef(Z[:, 0], d)[0, 1]:+.2f}, PC2 {np.corrcoef(Z[:, 1], d)[0, 1]:+.2f}"
        if name == "all":
            parity = np.repeat(np.array(its) % 2, X.shape[1])
            line += f"; corr with parity PC1 {np.corrcoef(Z[:, 0], parity)[0, 1]:+.2f}"
        print(line)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 2, figsize=(15, 12))
    ax = ax.flat
    Y, mean, directions, var, its = fits["all"]
    Z = (Y - mean) @ directions[:2].T
    parity = np.repeat(np.array(its) % 2, X.shape[1])
    pick = rng.permutation(len(Z))[:20000]
    for p, colour, name in ((0, "tab:blue", "even iterations"), (1, "tab:red", "odd iterations")):
        sel = pick[parity[pick] == p]
        ax[0].scatter(Z[sel, 0], Z[sel, 1], s=3, c=colour, alpha=0.4, label=name, rasterized=True)
    ax[0].set(title=f"Iterations {its[0]}-{its[-1]}, coloured by parity",
              xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})")
    ax[0].legend(markerscale=4)
    for a, name in ((ax[1], "even"), (ax[2], "odd")):
        Y, mean, directions, var, its = fits[name]
        Z = (Y - mean) @ directions[:2].T
        d = np.tile(dist, len(its))
        pick = rng.permutation(len(Z))[:20000]
        sc = a.scatter(Z[pick, 0], Z[pick, 1], s=3, c=d[pick], cmap="viridis", vmax=np.percentile(dist, 98), rasterized=True)
        fig.colorbar(sc, ax=a, label="distance from the source")
        a.set(title=f"{name.capitalize()} iterations only, coloured by distance",
              xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})")
    for name, colour in (("even", "tab:blue"), ("odd", "tab:red"), ("all", "0.3")):
        ax[3].plot(range(1, 11), np.cumsum(fits[name][3][:10]), "o-", color=colour, label=f"{name} iterations")
    ax[3].set(title="Cumulative variance explained", xlabel="number of PCs", ylabel="share of variance", ylim=(0, 1.02))
    ax[3].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "node_pca.png", dpi=85)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser, default="experiments/train8-48_20epochs_seed2")
    parser.add_argument("--graphs", type=int, default=32)
    parser.add_argument("--n-range", type=int, nargs=2, default=(20, 32), metavar=("MIN", "MAX"),
                        help="vertices per graph, uniform in MIN..MAX")
    parser.add_argument("--degree", type=float, default=4.0, help="expected out-degree (edge probability = degree / n)")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--out", type=Path, default=Path("outputs/pca_states"))
    args = parser.parse_args()

    model = load_model(args.model)
    rng = np.random.default_rng(args.seed)
    graphs = []
    for _ in range(args.graphs):
        n = int(rng.integers(args.n_range[0], args.n_range[1] + 1))
        graphs.append(sample_er_graph(n, args.degree / n, rng))
    batch, trace = run_graphs(model, graphs, args.iterations)
    out = output_dir(args.out, args.model, default="experiments/train8-48_20epochs_seed2")
    out.mkdir(parents=True, exist_ok=True)

    vector_file = VECTORS / f"pruned_vector_{model_slug(args.model).removeprefix('experiments_')}.pt"
    pruned_vector = torch.load(vector_file)["pruned_vector"].double().numpy() if vector_file.exists() else None
    if pruned_vector is None:
        print(f"no pruned vector for this model ({vector_file.name}); figures are drawn without it")

    graphs_text = f"{args.graphs} random graphs ({args.n_range[0]}-{args.n_range[1]} vertices)"
    X, kind, slack, d_u, w, N = edge_data(batch, trace)
    mean, pcs = plot_edges(X, kind, N, pruned_vector,
                           f"PCA of edge states: {args.model}, {graphs_text}, iterations 1-{args.iterations}", out)
    plot_edge_line(X, kind, slack, d_u, w, mean, pcs,
                   f"Unpruned edge states (|p| <= {PRUNED:g}), iterations {LATE}-{args.iterations}; same PCA axes", out)
    plot_nodes(batch, trace, f"PCA of node states: {args.model}, {graphs_text}", out)
    print(f"saved edge_pca.png, edge_line_slack.png, node_pca.png in {out}")


if __name__ == "__main__":
    main()
