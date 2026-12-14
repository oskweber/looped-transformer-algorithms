"""Small hand-made graphs for probing a trained model (not used in training).

Same format as sample_er_graph: adj[u, v] = True and weight[u, v] = w for an edge
u -> v. Source is vertex 0 in all of them.
"""

import numpy as np

from .graphs import sample_er_graph
from .labels import dijkstra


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


def line_graph(n, w=0.5):
    """Path 0 -> 1 -> ... -> n-1, every edge weight w. Every vertex has one in-edge,
    so the parent is readable from the edges alone; hop depth is n - 1."""
    return make_graph(n, [(i, i + 1, w) for i in range(n - 1)])


def parallel_graph(k, gap=0.05, w=0.3, gap_at="first"):
    """Two parallel strands of k inner vertices from source 0 to target t = 2k + 1.

    Strand A: 0 -> 1 -> ... -> k -> t,        every edge w.
    Strand B: 0 -> k+1 -> ... -> 2k -> t,     every edge w, one edge w + gap.
    gap_at="first": the gap sits on 0 -> k+1, so the difference has to travel k + 1
    hops before t can see it. gap_at="last": it sits on 2k -> t, the edge t compares.
    True parent of t: k for gap > 0, 2k for gap < 0. n = 2k + 2 (k = 3 gives 8).
    """
    if k < 1 or gap_at not in ("first", "last") or w <= 0 or w + gap <= 0:
        raise ValueError("need k >= 1, gap_at in {'first', 'last'} and positive weights")
    t = 2 * k + 1
    strand_a = [0, *range(1, k + 1), t]
    strand_b = [0, *range(k + 1, 2 * k + 1), t]
    edges = [(u, v, w) for u, v in zip(strand_a, strand_a[1:])]
    b_edges = list(zip(strand_b, strand_b[1:]))
    bumped = 0 if gap_at == "first" else len(b_edges) - 1
    edges += [(u, v, w + gap if i == bumped else w) for i, (u, v) in enumerate(b_edges)]
    return make_graph(2 * k + 2, edges)


# In-distribution near tie: drawn from the training distribution (directed ER, n = 8,
# p = 0.3, weights rounded to 3 decimals). Vertex 6 has two disjoint 2-hop paths:
#   0 -> 1 -> 6: 0.173 + 0.046 = 0.219   (true parent 1)
#   0 -> 7 -> 6: 0.033 + 0.192 = 0.225   (runner-up 7, only 0.006 longer)
# The parent flips to 7 when w(1 -> 6) exceeds 0.052 or w(7 -> 6) drops below 0.186.
NEAR_TIE_EDGES = [
    (0, 1, 0.173), (0, 3, 0.220), (0, 4, 0.621), (0, 7, 0.033), (1, 2, 0.898),
    (1, 5, 0.154), (1, 6, 0.046), (2, 3, 0.536), (2, 6, 0.879), (3, 5, 0.602),
    (4, 7, 0.667), (5, 2, 0.856), (5, 3, 0.699), (5, 6, 0.250), (6, 0, 0.942),
    (6, 1, 0.509), (6, 7, 0.093), (7, 0, 0.777), (7, 3, 0.599), (7, 6, 0.192),
]


def near_tie_graph():
    """The NEAR_TIE_EDGES graph (8 vertices, source 0); vertex 6 is the near tie."""
    return make_graph(8, NEAR_TIE_EDGES)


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

# ----- graph transformations for the ablation scripts ---------------------------
# All of them keep the shortest-path tree from `source`: they only remove, add or
# reweight edges that are not on it, so dist and pred stay the same.

def parent_margins(adj, weight, source):
    """(margin, runner_up) per vertex: how much longer the best path to v through a
    non-parent in-neighbour is than dist(v). nan / -1 where there is no such path."""
    dist, pred, _ = dijkstra(weight, adj, source)
    n = adj.shape[0]
    margin, runner = np.full(n, np.nan), np.full(n, -1)
    for v in range(n):
        if v == source or not np.isfinite(dist[v]):
            continue
        alternatives = [(dist[u] + weight[u, v] - dist[v], u) for u in np.flatnonzero(adj[:, v])
                        if u != pred[v] and np.isfinite(dist[u])]
        if alternatives:
            margin[v], runner[v] = min(alternatives)
    return margin, runner


def enforce_min_margin(adj, weight, source, delta=0.1):
    """Drop every non-parent in-edge u -> v whose path comes within delta of dist(v).
    Afterwards every vertex's margin is >= delta."""
    adj = adj.copy()
    dist, pred, _ = dijkstra(weight, adj, source)
    for v in range(adj.shape[0]):
        for u in np.flatnonzero(adj[:, v]):
            if u != pred[v] and np.isfinite(dist[u]) and dist[u] + weight[u, v] - dist[v] < delta:
                adj[u, v] = False
    return adj, np.where(adj, weight, 0).astype(np.float32)


def add_small_margins(adj, weight, source, rng, max_margin=0.02, w_low=1e-3, w_high=1.0):
    """Give every vertex that has a reachable non-parent in-neighbour a small margin:
    the best such edge u -> v is reweighted so that its margin is U(0, max_margin).
    Edges whose new weight would leave [w_low, w_high] are left unchanged."""
    weight = weight.copy()
    dist, pred, _ = dijkstra(weight, adj, source)
    _, runner = parent_margins(adj, weight, source)
    for v in np.flatnonzero(runner >= 0):
        u = runner[v]
        w = dist[v] - dist[u] + rng.uniform(1e-4, max_margin)
        if w_low <= w <= w_high:
            weight[u, v] = w
    return adj, weight.astype(np.float32)


def add_extra_vertices(adj, weight, extra, p, rng, mode="island"):
    """Append `extra` ER(p) vertices after the original ones (which keep indices 0..n-1).

    mode="island":     no edges between the two parts, the extras are unreachable.
    mode="downstream": the original vertices also get edges into the extras (prob. p),
                       never back, so the extras are reachable but cannot shorten a path.
    """
    if mode not in ("island", "downstream"):
        raise ValueError("mode must be 'island' or 'downstream'")
    n = adj.shape[0]
    big_adj = np.zeros((n + extra, n + extra), dtype=bool)
    big_weight = np.zeros((n + extra, n + extra), dtype=np.float32)
    big_adj[:n, :n], big_weight[:n, :n] = adj, weight
    big_adj[n:, n:], big_weight[n:, n:] = sample_er_graph(extra, p, rng)
    if mode == "downstream":
        cross = rng.random((n, extra)) < p
        big_adj[:n, n:] = cross
        big_weight[:n, n:] = np.where(cross, rng.uniform(1e-3, 1.0, (n, extra)), 0)
    return big_adj, big_weight


def er_records_spec(count, n_min, n_max, rng, ps=(0.1, 0.2, 0.3)):
    """(adj, weight, source, p) for `count` ER graphs from the training distribution
    (n ~ U{n_min..n_max}, p ~ U(ps), uniform weights, random source)."""
    graphs = []
    for _ in range(count):
        n = int(rng.integers(n_min, n_max + 1))
        p = float(rng.choice(ps))
        adj, weight = sample_er_graph(n, p, rng)
        graphs.append((adj, weight, int(rng.integers(n)), p))
    return graphs


def order_by_distance(adj, weight, source):
    """Relabel vertices by Dijkstra order (source -> 0, then increasing distance,
    unreachable vertices last). The first m vertices of the result are closed under
    predecessors, so the induced subgraph [:m, :m] keeps their dist and pred exactly:
    the same graph, smaller, without the part further away. Returns (adj, weight, order)."""
    dist, _, rank = dijkstra(weight, adj, source)
    order = np.argsort(np.where(rank >= 0, rank, adj.shape[0] + np.arange(adj.shape[0])), kind="stable")
    return adj[np.ix_(order, order)], weight[np.ix_(order, order)], order
