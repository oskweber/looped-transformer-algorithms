import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so sssp_* imports work

from sssp_model import FPRMConfig, HookedGraphFPRM
from sssp_data.labels import make_example
from sssp_data.dataset import collate_padded
from sssp_data.graphs import sample_er_graph
from sssp_data.labels import dijkstra, hop_counts


package = torch.load("models/fprm_sssp/best.pt", map_location="cpu", weights_only=True)
model = HookedGraphFPRM(FPRMConfig(**package["config"]))
model.load_state_dict(package["model"])
model.eval()

def stablemax(logits): #Take in (B,N,N) of logits and return the stablemax probabilities
    scores = torch.where(logits >= 0, logits + 1, 1/(1-logits))
    return scores/scores.sum(dim=-1,keepdim=True)

def draw_prediction(weight, probs, source, adj=None, ax=None, min_prob=1e-4, title=None):
    """Draw the graph on a circle with the model's predecessor predictions on its edges.

    weight: (N, N) np.float32, weight[u, v] = weight of edge u -> v (0 if none).
    probs:  (N, N) tensor/array, probs[v, u] = P(u is the predecessor of v).

    Edge u -> v is coloured by the prediction for its head v:
      v correct: blue, intensity ~ log P(u is v's predecessor)
      v wrong:   true parent edge green; other in-edges red, intensity ~ log P
    Edges with P < min_prob are thin grey and unlabelled. A dashed red arrow marks
    a predicted parent with no edge, a dashed red ring a vertex predicted as its
    own parent. Each node shows its true distance d from the source.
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
        if label is not None:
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
        ax.annotate(label, anchor, ha=ha, va=va, fontsize=8, color="0.25")
        if wrong[v]:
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


n = 20
p = 0.2
rng = np.random.default_rng(0)
s=0
max_steps = 1 #surely it won't be able to make good predictions if it can only iterate once...

adj, weight = sample_er_graph(n, p, rng)  # numpy (n,n) bool / float32
record = make_example(adj, weight, s)  # s is source index
batch = collate_padded([record]) # batch size is 1
with torch.no_grad():
    output = model(batch, return_trace = True, max_steps = max_steps)
    preds = stablemax(output["logits"])
preds = preds.squeeze(0) #(N,N), since B = 1 right now
draw_prediction(weight,preds,s)
plt.show()

# plot_predecessors(weight, preds, s)
# plt.show()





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






