"""Plot functions for looking inside a trained HookedGraphFPRM.

Library only: the runnable scripts are inspect_attention.py and edge_sweep.py in
this folder. Functions that run the model take it as their first argument.
"""

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from sssp_model import HookedGraphFPRM
from sssp_data.dataset import collate_padded
from sssp_data.labels import bellman_ford_trace, dijkstra, hop_counts, make_example


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models/fprm_sssp/best.pt"


def load_model(path=DEFAULT_CHECKPOINT):
    """The exported model with hooks, in eval mode. Path works from any directory."""
    return HookedGraphFPRM.from_checkpoint(path)


def stablemax(logits): #Take in (B,N,N) of logits and return the stablemax probabilities
    scores = torch.where(logits >= 0, logits + 1, 1/(1-logits))
    return scores/scores.sum(dim=-1,keepdim=True)

def draw_prediction(weight, probs, source, adj=None, ax=None, min_prob=1e-4, title=None, annotate=True):
    """Draw the graph on a circle with the model's predecessor predictions on its edges.

    weight: (N, N) np.float32, weight[u, v] = weight of edge u -> v (0 if none).
    probs:  (N, N) tensor/array, probs[v, u] = P(u is the predecessor of v).

    Edge u -> v is coloured by the prediction for its head v:
      v correct: blue, intensity ~ log P(u is v's predecessor)
      v wrong:   true parent edge green; other in-edges red, intensity ~ log P
    Edges with P < min_prob are thin grey and unlabelled. A dashed red arrow marks
    a predicted parent with no edge, a dashed red ring a vertex predicted as its
    own parent. Each node shows its true distance d from the source.
    annotate=False drops edge weights and d/h labels (for large graphs).
    """
    weight = np.asarray(weight)
    adj = weight != 0 if adj is None else np.asarray(adj, dtype=bool)
    probs = probs.detach().cpu().numpy() if torch.is_tensor(probs) else np.asarray(probs)
    n = weight.shape[0]

    dist, true_pred, _ = dijkstra(weight, adj, source)   # pred[s] = s, pred[v] = v if unreachable
    reachable = np.isfinite(dist)
    hops = hop_counts(true_pred, source, reachable)       # edges on the true shortest path, -1 if unreachable
    pred = probs.argmax(-1)
    wrong = reachable & (pred != true_pred)

    angles =np.pi / 2 - 2 * np.pi * np.arange(n) / n     # vertex 0 at the top, clockwise
    pos = np.stack((np.cos(angles), np.sin(angles)), 1)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    node_radius = 0.07

    def strength(p):                                      # log10 P mapped from [min_prob, 1] to [0, 1]
        return float(np.clip(1 - np.log10(max(p, 1e-30)) / np.log10(min_prob), 0, 1))

    def arrow(u, v, colour, width, style="-", label=None, z=1):
        # Curved arcs bend to the right of their direction, so u->v and v->u never overlap.
        rad = 0.15
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=12, color=colour, lw=width,
                                     linestyle=style, shrinkA=13, shrinkB=13, zorder=z))
        if label is not None and annotate:
            d = pos[v] - pos[u]
            mid = (pos[u] + pos[v]) / 2 + 0.5 * rad * np.array([d[1], -d[0]])   # midpoint of the arc
            ax.text(*mid, label, fontsize=7, ha="center", va="center", color=colour, zorder=z + 1,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

    for v in range(n):
        for u in np.flatnonzero(adj[:, v]):
            s = strength(probs[v, u])
            if wrong[v] and u == true_pred[v]:
                arrow(u, v, "green", 3.0, label=f"{weight[u, v]:.2f}", z=4)
            elif s == 0 or not reachable[v]:
                arrow(u, v, "0.8", 0.6)
            else:
                cmap = plt.cm.Reds if wrong[v] else plt.cm.Blues
                arrow(u, v, cmap(0.3 + 0.7 * s), 0.6 + 2.4 * s, label=f"{weight[u, v]:.2f}", z=2 + s)
        if wrong[v] and pred[v] != v and not adj[pred[v], v]:
            arrow(pred[v], v, "red", 1.5, style="--", label="no edge", z=4)

    for v in range(n):
        face = "gold" if v == source else ("0.85" if not reachable[v] else "white")
        ax.add_patch(plt.Circle(pos[v], node_radius, fc=face, ec="red" if wrong[v] else "black",
                                lw=2.5 if wrong[v] else 1, zorder=10))
        ax.text(*pos[v], str(v), ha="center", va="center", fontsize=9, zorder=11)
        if wrong[v] and pred[v] == v:
            ax.add_patch(plt.Circle(pos[v], 1.4 * node_radius, fill=False, ec="red", ls="--", zorder=10))
        # Labels start just outside the node and grow away from the circle, so they
        # cannot run back over other nodes; the red line goes on the outer side.
        x, y = pos[v]
        ha = "left" if x > 0.3 else "right" if x < -0.3 else "center"
        va = "bottom" if y > 0.3 else "top" if y < -0.3 else "center"
        anchor = (1 + 1.6 * node_radius) * pos[v]
        label = f"d={dist[v]:.2f}\nh={hops[v]}" if reachable[v] else "d=∞\nh=∞"
        if annotate:
            ax.annotate(label, anchor, ha=ha, va=va, fontsize=8, color="0.25")
        if wrong[v] and annotate:
            # Shortest path to v whose last edge is the predicted one: dist[u] + w(u -> v).
            u = pred[v]
            if u == v:
                via = "via itself"
            elif not adj[u, v]:
                via = f"via {u}: no edge"
            elif not reachable[u]:
                via = f"via {u}: unreachable"
            else:
                alt = dist[u] + weight[u, v]
                via = f"via {u}: d={alt:.2f} (+{alt - dist[v]:.3g})"
            # offset in points: beyond the two grey lines (~10 pt each at fontsize 8)
            offset, via_va = {"bottom": ((0, 21), "bottom"), "top": ((0, -21), "top"),
                              "center": ((0, -11), "top")}[va]
            ax.annotate(via, anchor, xytext=offset, textcoords="offset points",
                        ha=ha, va=via_va, fontsize=8, color="red")

    ax.legend(handles=[
        Line2D([], [], color=plt.cm.Blues(0.9), lw=2.5, label="in-edge of correct vertex (∝ log P)"),
        Line2D([], [], color="green", lw=3, label="true parent edge of wrong vertex"),
        Line2D([], [], color=plt.cm.Reds(0.9), lw=2.5, label="in-edge of wrong vertex (∝ log P)"),
        Line2D([], [], color="0.8", lw=1, label=f"P < {min_prob:g}"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")
    ax.set_title(title or f"source {source}: {wrong.sum()} wrong of {reachable.sum()} reachable")
    return ax


def plot_attention(pattern, probs, weight, adj, source, iteration, min_attn=1e-3, title=None):
    """The model's prediction (left) next to the attention of every head in one iteration.

    pattern: (h, N, N), [head, receiver i, sender j], e.g. a slice of the cached
             layers.{l}.attn.hook_pattern. Same orientation as the logits: cell (i, j)
             belongs to the edge j -> i, i.e. "does i look at its candidate parent j".
    probs:   (N, N) predecessor probabilities after this iteration (for draw_prediction).
    iteration: 1-based loop iteration the pattern comes from.

    Attention may go to every real vertex, not only to in-neighbours; black dots mark
    the cells that are actual edges j -> i. Green box: true (Dijkstra) predecessor.
    Dashed magenta box: the best predecessor using at most `iteration` edges, if it
    differs from the true one. Message passing moves about one hop per iteration, so
    that is the most a step-by-step (Bellman-Ford-like) model could know at this point.
    """
    pattern = pattern.detach().cpu().numpy() if torch.is_tensor(pattern) else np.asarray(pattern)
    weight, adj = np.asarray(weight), np.asarray(adj, dtype=bool)
    h, n, _ = pattern.shape
    dist, true_pred, _ = dijkstra(weight, adj, source)
    reachable = np.isfinite(dist)
    _, bf_pred = bellman_ford_trace(weight, adj, source)
    budget = bf_pred[min(iteration, len(bf_pred) - 1)]   # bf_pred[k, v] = v: nothing within k edges
    edge_i, edge_j = np.nonzero(adj.T)                    # adj.T[i, j]: edge j -> i

    fig, axes = plt.subplots(1, h + 1, figsize=(4.3 * (h + 1) + 1, 5.2), squeeze=False,
                             constrained_layout=True)
    graph_ax, axes = axes[0, 0], axes[0, 1:]
    draw_prediction(weight, probs, source, adj=adj, ax=graph_ax,
                    title=f"prediction after iteration {iteration}")
    norm = LogNorm(min_attn, 1)
    labels = ["s" if v == source else str(v) for v in range(n)]
    for head, ax in enumerate(axes):
        image = ax.imshow(np.clip(pattern[head], min_attn, 1), cmap="Blues", norm=norm)
        if n <= 10:                                       # small graphs: print the weights
            for i in range(n):
                for j in range(n):
                    value = pattern[head, i, j]
                    ax.text(j, i + 0.3, f"{value:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if value > 0.1 else "black", zorder=5)
        ax.scatter(edge_j, edge_i, s=5, c="black", edgecolors="white", linewidths=0.3, zorder=3)
        for i in np.flatnonzero(reachable):
            if i == source:
                continue
            ax.add_patch(Rectangle((true_pred[i] - 0.5, i - 0.5), 1, 1, fill=False,
                                   ec="limegreen", lw=1.6, zorder=4))
            if budget[i] not in (i, true_pred[i]):
                ax.add_patch(Rectangle((budget[i] - 0.5, i - 0.5), 1, 1, fill=False,
                                       ec="magenta", lw=1.2, ls="--", zorder=4))
        ax.set_xticks(range(n), labels, fontsize=6)
        ax.set_yticks(range(n), labels, fontsize=6)
        for tick, v in zip(ax.get_yticklabels(), range(n)):
            if not reachable[v]:
                tick.set_color("0.6")                     # unreachable rows have no target
        ax.set_xlabel("j (sender / candidate parent)")
        ax.set_title(f"head {head}")
    axes[0].set_ylabel("i (receiver)")
    fig.colorbar(image, ax=axes, shrink=0.8, label="attention weight (log)")
    fig.suptitle(title or f"Iteration {iteration} (source {source})")
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", mfc="black", mec="white", label="edge j → i"),
        Rectangle((0, 0), 1, 1, fill=False, ec="limegreen", lw=1.6, label="true predecessor"),
        Rectangle((0, 0), 1, 1, fill=False, ec="magenta", ls="--",
                  label=f"best parent using ≤ {iteration} edges"),
    ], loc="lower right", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.98, -0.05))
    return fig


def plot_attention_rows(patterns, probs, weight, adj, source, iterations, min_attn=1e-3, title=None):
    """One row per iteration: the prediction graph, then the attention of every head.

    patterns:   (T, h, N, N) attention of one layer, [iteration, head, receiver i, sender j].
    probs:      (T, N, N) predecessor probabilities after each iteration.
    iterations: 1-based iterations to show, one row each (e.g. first, middle, last).
    Same marks as plot_attention: black dots = edges j -> i, green box = true predecessor,
    dashed magenta = best predecessor using at most `iteration` edges if it differs.
    """
    patterns = patterns.detach().cpu().numpy() if torch.is_tensor(patterns) else np.asarray(patterns)
    weight, adj = np.asarray(weight), np.asarray(adj, dtype=bool)
    _, h, n, _ = patterns.shape
    dist, true_pred, _ = dijkstra(weight, adj, source)
    reachable = np.isfinite(dist)
    _, bf_pred = bellman_ford_trace(weight, adj, source)
    edge_i, edge_j = np.nonzero(adj.T)
    tick_step = 1 if n <= 16 else int(np.ceil(n / 16))
    ticks = list(range(0, n, tick_step))
    labels = ["s" if v == source else str(v) for v in ticks]
    norm = LogNorm(min_attn, 1)

    rows = len(iterations)
    fig, axes = plt.subplots(rows, h + 1, figsize=(3.6 * (h + 1) + 1, 3.7 * rows), squeeze=False,
                             constrained_layout=True)
    for row, t in enumerate(iterations):
        pattern = patterns[t - 1]
        budget = bf_pred[min(t, len(bf_pred) - 1)]
        draw_prediction(weight, probs[t - 1], source, adj=adj, ax=axes[row, 0],
                        title=f"iteration {t}: prediction", annotate=n <= 20)
        if row < rows - 1:
            axes[row, 0].get_legend().remove()
        for head in range(h):
            ax = axes[row, head + 1]
            image = ax.imshow(np.clip(pattern[head], min_attn, 1), cmap="Blues", norm=norm)
            if n <= 10:
                for i in range(n):
                    for j in range(n):
                        value = pattern[head, i, j]
                        ax.text(j, i + 0.3, f"{value:.2f}", ha="center", va="center", fontsize=5,
                                color="white" if value > 0.1 else "black", zorder=5)
            ax.scatter(edge_j, edge_i, s=4 if n <= 32 else 1, c="black", edgecolors="white",
                       linewidths=0.3, zorder=3)
            for i in np.flatnonzero(reachable):
                if i == source:
                    continue
                ax.add_patch(Rectangle((true_pred[i] - 0.5, i - 0.5), 1, 1, fill=False,
                                       ec="limegreen", lw=1.2, zorder=4))
                if budget[i] not in (i, true_pred[i]):
                    ax.add_patch(Rectangle((budget[i] - 0.5, i - 0.5), 1, 1, fill=False,
                                           ec="magenta", lw=1.0, ls="--", zorder=4))
            ax.set_xticks(ticks, labels, fontsize=6)
            ax.set_yticks(ticks, labels, fontsize=6)
            ax.set_title(f"iteration {t}: head {head}", fontsize=9)
            if row == rows - 1:
                ax.set_xlabel("j (sender / candidate parent)", fontsize=8)
            if head == 0:
                ax.set_ylabel("i (receiver)", fontsize=8)
    fig.colorbar(image, ax=axes[:, 1:], shrink=0.6, label="attention weight (log)")
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", mfc="black", mec="white", label="edge j → i"),
        Rectangle((0, 0), 1, 1, fill=False, ec="limegreen", lw=1.2, label="true predecessor"),
        Rectangle((0, 0), 1, 1, fill=False, ec="magenta", ls="--",
                  label="best parent within the iteration's hop budget"),
    ], loc="lower right", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.98, -0.03))
    if title:
        fig.suptitle(title)
    return fig


def attention_summary(patterns, logits, weight, adj, source, title=None):
    """How attention and predictions develop over the iterations, per head.

    patterns: (T, h, N, N) attention of one layer for one graph, one entry per iteration.
    logits:   (T, N, N) decoded logits after each iteration (from return_trace=True).
    Each attention value is taken per receiver, then averaged over reachable non-source
    vertices. Dashed grey lines show uniform attention, the no-information baseline.
    """
    patterns = patterns.detach().cpu().numpy() if torch.is_tensor(patterns) else np.asarray(patterns)
    logits = logits.detach().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits)
    weight, adj = np.asarray(weight), np.asarray(adj, dtype=bool)
    T, h, n, _ = patterns.shape
    dist, true_pred, _ = dijkstra(weight, adj, source)
    rows = np.flatnonzero(np.isfinite(dist) & (np.arange(n) != source))
    steps = np.arange(1, T + 1)

    on_pred = patterns[:, :, rows, true_pred[rows]].mean(-1)                  # (T, h)
    on_edges = (patterns * adj.T).sum(-1)[:, :, rows].mean(-1)
    on_self = np.diagonal(patterns, axis1=-2, axis2=-1)[:, :, rows].mean(-1)
    accuracy = (logits.argmax(-1)[:, rows] == true_pred[rows]).mean(-1)

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
    panels = [(on_pred, "mass on true predecessor", 1 / n),
              (on_edges, "mass on in-neighbours", adj.T[rows].sum(-1).mean() / n),
              (on_self, "mass on itself", 1 / n)]
    for ax, (values, label, uniform) in zip(axes, panels):
        for head in range(h):
            ax.plot(steps, values[:, head], marker=".", label=f"head {head}")
        ax.axhline(uniform, color="0.6", ls="--", lw=1)
        ax.set_title(label)
        ax.set_ylim(0, 1)
        ax.set_xlabel("iteration")
    axes[0].legend(fontsize=8)
    axes[3].plot(steps, accuracy, marker=".", color="black")
    axes[3].set_title("prediction accuracy (vs true predecessor)")
    axes[3].set_ylim(0, 1.02)
    axes[3].set_xlabel("iteration")
    fig.suptitle(title or f"Attention and accuracy over iterations (source {source})")
    return fig


def edge_weight_sweep(model, adj, weight, u, v, values, source=0, starts=(None,), title=None):
    """Vary the weight of edge u -> v and record P(parent of v) after max_iter iterations.

    starts: for each entry one panel.
      None: the graph itself changes, so the new weight is injected in every iteration.
      t:    the original graph runs; from iteration t (1-based) on, hook_inject_p
            re-injects the changed edge instead. The first t-1 iterations saw the old weight.
    Vertical dotted lines mark where the true (Dijkstra) parent of v changes.
    """
    weight, adj = np.asarray(weight, dtype=np.float32), np.asarray(adj, dtype=bool)
    assert adj[u, v], "edge u -> v must exist"
    T = model.config.max_iter
    candidates = np.flatnonzero(adj[:, v])                # in-neighbours of v
    original = collate_padded([make_example(adj, weight, source)])
    true_parent, probs = [], {start: [] for start in starts}
    for value in values:
        changed = weight.copy()
        changed[u, v] = value
        true_parent.append(dijkstra(changed, adj, source)[1][v])
        batch = collate_padded([make_example(adj, changed, source)])
        with torch.no_grad():
            new_pair = model.encode(batch)[1][:, v, u]    # pair (receiver v, sender u) = edge u -> v
            for start in starts:
                if start is None:
                    output = model(batch, max_steps=T, early_stop=False)
                else:
                    def patch(p, hook, start=start):
                        if hook.iteration < start - 1:   # hook.iteration is 0-based
                            return None
                        p = p.clone()
                        p[:, v, u] = new_pair
                        return p
                    with model.hooks([("hook_inject_p", patch)]):
                        output = model(original, max_steps=T, early_stop=False)
                probs[start].append(stablemax(output["logits"])[0, v].numpy())
    true_parent = np.array(true_parent)
    flips = [(values[k] + values[k + 1]) / 2 for k in range(len(values) - 1)
             if true_parent[k] != true_parent[k + 1]]

    fig, axes = plt.subplots(1, len(starts), figsize=(5.5 * len(starts), 4), squeeze=False,
                             constrained_layout=True)
    for ax, start in zip(axes[0], starts):
        p = np.array(probs[start])                        # (len(values), N)
        for c in candidates:
            ax.plot(values, p[:, c], marker=".", label=f"P(parent of {v} = {c})")
        for x in flips:
            ax.axvline(x, color="black", ls=":", lw=1.2)
        ax.axvline(weight[u, v], color="0.6", ls="--", lw=1)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f"weight of edge {u} → {v}")
        ax.set_title("graph changed (all iterations)" if start is None
                     else f"edge re-injected from iteration {start} on")
    axes[0, 0].set_ylabel("model probability after the last iteration")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title or f"Edge-weight sweep {u} → {v}: dotted = true parent flips, "
                          "dashed = original weight")
    return fig

# def plot_predecessors(weight, probs, source, adj=None, title=None, log_scale=True):
#     """Show the predicted predecessor distribution as an (N, N) matrix.

#     weight: (N, N) np.float32, weight[u, v] = weight of edge u -> v (0 if none).
#     probs:  (N, N) tensor/array, probs[v, u] = P(u is the predecessor of v).
#     Cell (i, j) is coloured by P(j is the predecessor of i) and shows the weight
#     of edge j -> i ("·" if there is no edge). For wrongly predicted vertices,
#     red box = predicted parent, green box = true parent (Dijkstra).
#     """
#     weight = np.asarray(weight)
#     adj = weight != 0 if adj is None else np.asarray(adj, dtype=bool)
#     probs = probs.detach().cpu().numpy() if torch.is_tensor(probs) else np.asarray(probs)
#     n = weight.shape[0]

#     dist, true_pred, _ = dijkstra(weight, adj, source)   # pred[s] = s, pred[v] = v if unreachable
#     reachable = np.isfinite(dist)
#     pred = probs.argmax(-1)
#     edge_in = adj.T                                       # edge_in[i, j]: edge j -> i
#     w_in = weight.T

#     fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.55 * n + 1.5))
#     if log_scale:
#         shown = np.clip(probs, 1e-6, 1)
#         image = ax.imshow(shown, cmap="Blues", norm=LogNorm(1e-6, 1))
#         dark = shown > 1e-2
#     else:
#         image = ax.imshow(probs, cmap="Blues", vmin=0, vmax=1)
#         dark = probs > 0.5
#     fig.colorbar(image, ax=ax, fraction=0.046, label="P(j is predecessor of i)")

#     for i in range(n):
#         for j in range(n):
#             text = f"{w_in[i, j]:.2f}" if edge_in[i, j] else ("s" if i == j == source else "·")
#             ax.text(j, i, text, ha="center", va="center", fontsize=7,
#                     color="white" if dark[i, j] else "black")

#     wrong = reachable & (pred != true_pred)
#     for i in np.flatnonzero(wrong):
#         for j, colour in ((pred[i], "red"), (true_pred[i], "limegreen")):
#             ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=colour, lw=2))

#     labels = [f"{v} (src)" if v == source else f"{v} (unreach.)" if not reachable[v] else str(v)
#               for v in range(n)]
#     ax.set_xticks(range(n), range(n))
#     ax.set_yticks(range(n), labels)
#     ax.set_xlabel("j (candidate predecessor)")
#     ax.set_ylabel("i (vertex)")
#     ax.set_title(title or f"{wrong.sum()} wrong of {reachable.sum()} reachable vertices"
#                           " (red = predicted, green = true)")
#     fig.tight_layout()
#     return fig


def inspect_graph(model, adj, weight, source=0, iterations=(1, None), label=""):
    """Attention summary, plus one figure per iteration (prediction + attention heads).

    iterations: 1-based iterations to show in detail; None means the last one.
    """
    T = model.config.max_iter
    layer = model.config.num_layers - 1      # 0 for the exported model
    name = f"layers.{layer}.attn.hook_pattern"
    batch = collate_padded([make_example(adj, weight, source)])   # batch size 1
    # early_stop=False: every iteration runs, so the cache has exactly T entries.
    with torch.no_grad():
        output, cache = model.run_with_cache(batch, names=[name], max_steps=T,
                                             early_stop=False, return_trace=True)
    patterns = cache[name][:, 0]             # (T, h, N, N): one entry per iteration, graph 0
    logits = torch.stack([step["logits"][0] for step in output["trace"]])   # (T, N, N)

    attention_summary(patterns, logits, weight, adj, source,
                      title=f"{label}: attention and accuracy over iterations")
    for t in iterations:
        t = T if t is None else t
        plot_attention(patterns[t - 1], stablemax(logits[t - 1]), weight, adj, source,
                       iteration=t, title=f"{label}: iteration {t}")


#we don't actually need return_trace here because we can use the hooks to achieve the same thing. Whichever you prefer.

'''
Reminder of the model type signature:
Graph FPRM takes as input a graph processed by "collate_padded" (dataset.py), which is a
dict of:
- adjacency (B,N,N) (b,i,j = 1 if there is an edge i -> j at graph b)
- weights (B,N,N)
- source (B,) (gives index of source; graphFPRM will 1-hot encode this)
- node_mask (B,N) (1 at real nodes, 0 else)

Output type
- logits: (B,N,N)
- node_states: (B,N,D)
- pair_states: (B, N, N, P)
- steps: (B,)
- residual: (B,)
- converged: (B,)
- with return_trace = True, trace: list of dicts giving the activations at the end of each fprm loop
'''






