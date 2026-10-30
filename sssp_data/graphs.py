"""Random graph generators.

Every generator returns ``(adj, weight)``:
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


GRAPH_FAMILIES = {
    "er": sample_er_graph,
}
