"""Random graph generators.

Every generator returns ``(adj, weight)``, or ``(adj, weight, source)`` when the
graph is built around a fixed source (then the caller must use that source):
    adj    : (n, n) bool array, adj[u, v] = True iff there is an edge u -> v. No self loops.
    weight : (n, n) float32 array, weight[u, v] = weight of edge u -> v, 0 where there is no edge.
For undirected graphs both arrays are symmetric.
"""

import numpy as np


def sample_er_graph(n, p, rng, directed=True, w_low=1e-3, w_high=1.0):
    """Erdos-Renyi graph G(n, p) with i.i.d. Uniform(w_low, w_high] edge weights.

    Directed: each ordered pair (u, v), u != v, is an edge independently with prob. p.
    Undirected: each unordered pair is an edge with prob. p; the weight is shared by both directions.
    """
    if directed:
        adj = rng.random((n, n)) < p
        np.fill_diagonal(adj, False)
        weight = rng.uniform(w_low, w_high, size=(n, n)).astype(np.float32)
    else:
        upper = np.triu(rng.random((n, n)) < p, k=1)
        adj = upper | upper.T
        w = np.triu(rng.uniform(w_low, w_high, size=(n, n)), k=1)
        weight = (w + w.T).astype(np.float32)
    weight = np.where(adj, weight, 0.0).astype(np.float32)
    return adj, weight


def sample_deep_chain_graph(n, p, rng, directed=True, w_low=1e-3, w_high=1.0, chain_high=0.3,
                            small_margin_frac=0.3, small_margin=0.03, max_margin=0.5, shorter_frac=0.05):
    """Graph whose shortest paths (mostly) use the largest possible hop count.

    A chain s = c_0 -> c_1 -> ... -> c_{n-1} through all vertices (random labels) with
    Uniform(w_low, chain_high] weights is the unique shortest-path tree: c_k is reached at
    exactly k hops, and dist strictly increases along the chain up to the last vertex.
    Competing edges are added with probability p per ordered pair:
      forward shortcuts c_i -> c_j (j > i + 1): fewer hops but longer by a margin m > 0,
        weight = dist(c_j) - dist(c_i) + m; m ~ U(w_low, small_margin] with probability
        small_margin_frac (near ties), else U(small_margin, max_margin]. Shortcuts whose
        weight would exceed w_high are left out, so all weights stay in (w_low, w_high].
      backward edges c_j -> c_i (j > i): Uniform(w_low, w_high], never on a shortest path.
    Bellman-Ford finds dist(c_k) only at hop k; before, only the (longer) shortcuts are
    seen. Every edge's reduced cost w(u, v) - (dist(v) - dist(u)) is > 0 except on the
    chain, so the chain is the unique shortest path to every vertex.
    shorter_frac: share of forward shortcuts made *shorter* than the chain instead
      (m ~ -U(w_low, min(max_margin, chain distance skipped - w_low)]), so "the path with
      the most hops wins" is not a rule the model can rely on. Such a shortcut becomes the
      parent of its head and shortens every later chain distance by the same amount.
      shorter_frac = 0 gives the pure chain tree. Labels always come from Dijkstra.
    Returns (adj, weight, source). Directed only.
    """
    if not directed:
        raise ValueError("deep_chain graphs are directed only")
    order = rng.permutation(n)                                  # order[k] = vertex at chain position k
    step = rng.uniform(w_low, chain_high, size=n - 1).astype(np.float32)
    dist = np.concatenate(([0.0], np.cumsum(step, dtype=np.float64)))   # by chain position
    adj_pos = np.zeros((n, n), dtype=bool)
    weight_pos = np.zeros((n, n), dtype=np.float64)
    adj_pos[np.arange(n - 1), np.arange(1, n)] = True
    weight_pos[np.arange(n - 1), np.arange(1, n)] = step
    i, j = np.triu_indices(n, k=2)                              # forward shortcuts i -> j
    small = rng.random(i.size) < small_margin_frac
    margin = np.where(small, rng.uniform(w_low, small_margin, i.size), rng.uniform(small_margin, max_margin, i.size))
    gap = dist[j] - dist[i]
    shorter = (rng.random(i.size) < shorter_frac) & (gap > 2 * w_low)
    cut = rng.uniform(w_low, np.maximum(np.minimum(max_margin, gap - w_low), 2 * w_low))
    margin = np.where(shorter, -cut, margin)
    w = gap + margin
    keep = (rng.random(i.size) < p) & (w <= w_high) & (w >= w_low)
    adj_pos[i[keep], j[keep]] = True
    weight_pos[i[keep], j[keep]] = w[keep]
    j, i = np.triu_indices(n, k=1)                              # backward edges i -> j, i > j
    keep = rng.random(i.size) < p
    adj_pos[i[keep], j[keep]] = True
    weight_pos[i[keep], j[keep]] = rng.uniform(w_low, w_high, keep.sum())
    adj = np.zeros((n, n), dtype=bool)
    weight = np.zeros((n, n), dtype=np.float32)
    adj[np.ix_(order, order)] = adj_pos
    weight[np.ix_(order, order)] = weight_pos.astype(np.float32)
    return adj, weight, int(order[0])


GRAPH_FAMILIES = {
    "er": sample_er_graph,
    "deep_chain": sample_deep_chain_graph,
}


def parse_families(text):
    """'er:0.5,deep_chain:0.5' -> {'er': 0.5, 'deep_chain': 0.5} (normalised); 'er' -> {'er': 1.0}."""
    families = {}
    for part in text.split(","):
        name, _, share = part.strip().partition(":")
        if name not in GRAPH_FAMILIES:
            raise ValueError(f"unknown graph family {name!r}; choose from {sorted(GRAPH_FAMILIES)}")
        families[name] = float(share) if share else 1.0
    total = sum(families.values())
    if total <= 0 or min(families.values()) < 0:
        raise ValueError("family shares must be nonnegative with a positive sum")
    return {name: share / total for name, share in families.items()}
