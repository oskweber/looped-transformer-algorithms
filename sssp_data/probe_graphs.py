"""Small hand-made graphs for probing a trained model (not used in training).

Same format as sample_er_graph: adj[u, v] = True and weight[u, v] = w for an edge
u -> v. Source is vertex 0 in all of them.
"""

import numpy as np

from .graphs import sample_er_graph


def make_graph(n, edges):
    """(adj, weight) from a list of directed edges (u, v, w), same format as sample_er_graph."""
    adj = np.zeros((n, n), dtype=bool)
    weight = np.zeros((n, n), dtype=np.float32)
    for u, v, w in edges:
        adj[u, v], weight[u, v] = True, w
    return adj, weight


# Trap graphs, source 0. Each trap separates "cheapest incoming edge" or "best path
# with few edges" from the true shortest path:
#   2: in-edges 0->2 (0.60) and 3->2 (0.20). Cheapest in-edge is 3, but
#      dist(3) + 0.20 = 0.80 > 0.60, so the true parent is 0. It flips to 3 above 0.80.
#   4: in-edges 0->4 (0.95) and 3->4 (0.30). The direct edge is the obvious choice, but
#      0->1->3->4 costs 0.90 < 0.95, so the true parent is 3 (needs 3 hops).
TRAP_EDGES = [(0, 1, 0.30), (1, 3, 0.30), (0, 2, 0.60), (3, 2, 0.20), (0, 4, 0.95), (3, 4, 0.30)]
# Eight vertices keep the graph inside the training range (8-16 vertices, ~11 edges, p ~ 0.2):
#   6: in-edges 2->6 (0.40) and 5->6 (0.10). Cheapest is 5, but 0.60 + 0.40 = 1.00 beats
#      0.90 + 0.20 + 0.10 = 1.20, so the true parent is 2.
#   7: in-edges 1->7 (0.90) and 6->7 (0.30). Cheapest is 6, but 0.30 + 0.90 = 1.20 beats
#      1.00 + 0.30 = 1.30, so the true parent is 1.
TRAP8_EDGES = TRAP_EDGES + [(4, 5, 0.20), (2, 6, 0.40), (5, 6, 0.10), (6, 7, 0.30), (1, 7, 0.90)]

PROBE_GRAPHS = ("trap5", "trap8", "random")


def probe_graph(name):
    """(adj, weight) of a named probe graph; see PROBE_GRAPHS."""
    if name == "trap5":                      # 5 vertices: below the training range (8-16)
        return make_graph(5, TRAP_EDGES)
    if name == "trap8":
        return make_graph(8, TRAP8_EDGES)
    if name == "random":                     # Max's original example: n = 20, above 16
        return sample_er_graph(20, 0.2, np.random.default_rng(0))
    raise ValueError(f"Unknown probe graph {name!r}, choose from {PROBE_GRAPHS}")