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


def two_paths(len_a=5, len_b=6, w_a=0.1, w_b=None):
    """Two disjoint paths of len_a and len_b edges from source 0 to the last vertex.

    Path A uses vertices 1 .. len_a-1, path B the next len_b-1 vertices, and both
    end at vertex n-1, with n = len_a + len_b.
    w_a, w_b: edge weights of path A and B, either one number for every edge of the
    path or a list with one weight per edge (in order from the source). w_b = None
    means the same as w_a.

    two_paths(5, 6):   0 -> 1 -> 2 -> 3 -> 4 -> 10        (cost 0.5)
                       0 -> 5 -> 6 -> 7 -> 8 -> 9 -> 10   (cost 0.6)
    True parent of 10 is 4. 11 vertices, inside the training range (8-16).
    """
    if min(len_a, len_b) < 1:
        raise ValueError("Both paths need at least one edge.")
    if len_a == len_b == 1:
        raise ValueError("Two one-edge paths would be the same edge 0 -> end.")
    w_b = w_a if w_b is None else w_b
    n = len_a + len_b
    end = n - 1
    edges = []
    for path, w in (([0, *range(1, len_a), end], w_a), ([0, *range(len_a, end), end], w_b)):
        weights = np.broadcast_to(np.asarray(w, dtype=np.float32), (len(path) - 1,))
        edges += [(u, v, wt) for (u, v), wt in zip(zip(path, path[1:]), weights)]
    return make_graph(n, edges)


def cost_gap_graph(L, c):
    """two_paths where the path with fewer edges is the more expensive one by 0.1 c.

    Path A: L edges of weight 0.1 (cost 0.1 L). Path B: L - 2 edges of weight
    0.1 (L + c) / (L - 2) (cost 0.1 (L + c)). Both end at vertex n - 1, n = 2L - 2;
    the last vertex of A is L - 1, the last vertex of B is n - 2.
    c > 0: A is the shortest path, but B's distance reaches the end vertex first (fewer
    hops). For L>5 the trained model picks B unless c is large enough (c > ~5.2 at L = 7).
    c < 0: B is the shortest path.
    """
    if L < 3:
        raise ValueError("Path B has L - 2 edges, so L must be at least 3.")
    return two_paths(L, L - 2, w_a=0.1, w_b=0.1 * (L + c) / (L - 2))


PROBE_GRAPHS = ("trap5", "trap8", "random", "costly_path")


def probe_graph(name):
    """(adj, weight) of a named probe graph; see PROBE_GRAPHS."""
    if name == "trap5":                      # 5 vertices: below the training range (8-16)
        return make_graph(5, TRAP_EDGES)
    if name == "trap8":
        return make_graph(8, TRAP8_EDGES)
    if name == "costly_path":                # 12 vertices; the model picks the wrong parent of 11
        return cost_gap_graph(7, 1.0)
    if name == "random":                     # Max's original example: n = 20, above 16
        return sample_er_graph(20, 0.2, np.random.default_rng(0))
    raise ValueError(f"Unknown probe graph {name!r}, choose from {PROBE_GRAPHS}")
