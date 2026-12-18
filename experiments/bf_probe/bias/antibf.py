"""'Anti-Bellman-Ford' graph family: deep graphs where routes with few edges are expensive traps.

Every generator returns (adj, weight) like sssp_data.graphs (directed, weights in (0, 1]).
The source is relabelled to be the first vertex of the structure, then a random permutation
hides the structure from vertex indices. `sample_antibf(n, p, rng)` ignores p and picks one of

  chain  a cheap Hamiltonian path plus 'shortcut' edges that skip ahead but cost more than the
         path they skip (traps), plus a few random backward edges.
  grid   a bidirected r x c grid with log-uniform weights (1e-3..1) plus a few long trap edges.
  tree   a random recursive tree with cheap downward edges plus extra trap edges.

so true shortest paths have many hops, and synchronous Bellman-Ford spends many rounds holding
suboptimal few-hop predecessors. The source is always vertex SOURCE_SLOT after permutation, and
sample_example draws a random source; we therefore return the graph with the source placed
where sample_example will choose it (see sample_example_antibf).
"""
import numpy as np

W_LOW = 1e-3


def _trap_weight(cost_skipped, rng):
    """A weight strictly above the cost of the cheap route it skips (capped at 1)."""
    lo = min(cost_skipped * 1.05 + 0.02, 0.98)
    return float(rng.uniform(lo, 1.0))


def _chain(n, rng):
    adj = np.zeros((n, n), bool)
    w = np.zeros((n, n), np.float32)
    step = rng.uniform(W_LOW, 0.9 / max(n - 1, 1), size=n - 1)  # whole path costs < 0.9
    prefix = np.concatenate([[0.0], np.cumsum(step)])
    for i in range(n - 1):
        adj[i, i + 1] = True
        w[i, i + 1] = step[i]
    for _ in range(rng.integers(n // 2, 2 * n)):  # forward traps
        i = int(rng.integers(0, n - 2))
        j = int(rng.integers(i + 2, n))
        adj[i, j] = True
        w[i, j] = _trap_weight(prefix[j] - prefix[i], rng)
    for _ in range(rng.integers(0, n // 3 + 1)):  # random backward edges (never useful)
        i = int(rng.integers(1, n))
        j = int(rng.integers(0, i))
        adj[i, j] = True
        w[i, j] = rng.uniform(W_LOW, 1.0)
    return adj, w, 0


def _grid(n, rng):
    r = int(rng.integers(2, max(2, int(np.sqrt(n))) + 1))
    c = int(np.ceil(n / r))
    m = r * c
    adj = np.zeros((m, m), bool)
    for a in range(r):
        for b in range(c):
            u = a * c + b
            if b + 1 < c:
                adj[u, u + 1] = adj[u + 1, u] = True
            if a + 1 < r:
                adj[u, u + c] = adj[u + c, u] = True
    w = np.exp(rng.uniform(np.log(W_LOW), 0.0, size=(m, m))).astype(np.float32)
    keep = np.arange(n)  # drop the extra cells of the last row
    adj, w = adj[np.ix_(keep, keep)], w[np.ix_(keep, keep)]
    for _ in range(rng.integers(0, n // 3 + 1)):  # long, expensive edges
        i, j = rng.choice(n, 2, replace=False)
        adj[i, j] = True
        w[i, j] = rng.uniform(0.7, 1.0)
    src = 0 if rng.random() < 0.5 else int(rng.integers(n))
    return adj, np.where(adj, w, 0).astype(np.float32), src


def _tree(n, rng):
    adj = np.zeros((n, n), bool)
    w = np.zeros((n, n), np.float32)
    parent = np.full(n, -1)
    depth_cost = np.zeros(n)
    # random recursive tree biased to deep: attach to one of the last few vertices
    for v in range(1, n):
        u = int(rng.integers(max(0, v - 3), v))
        parent[v] = u
        step = rng.uniform(W_LOW, 0.9 / max(n - 1, 1))
        adj[u, v] = True
        w[u, v] = step
        depth_cost[v] = depth_cost[u] + step
    for _ in range(rng.integers(n // 2, 2 * n)):  # trap edges from an ancestor to a descendant
        v = int(rng.integers(2, n))
        anc = [parent[v]]
        while parent[anc[-1]] >= 0:
            anc.append(parent[anc[-1]])
        if len(anc) < 2:
            continue
        u = int(rng.choice(anc[1:]))
        adj[u, v] = True
        w[u, v] = _trap_weight(depth_cost[v] - depth_cost[u], rng)
    for _ in range(rng.integers(0, n // 3 + 1)):  # random cross edges
        i, j = rng.choice(n, 2, replace=False)
        if not adj[i, j]:
            adj[i, j] = True
            w[i, j] = rng.uniform(0.5, 1.0)
    return adj, w, 0


KINDS = {"chain": _chain, "grid": _grid, "tree": _tree}


def sample_antibf(n, rng, kind=None):
    """Return (adj, weight, source) with vertices randomly permuted."""
    kind = kind or ["chain", "grid", "tree"][int(rng.integers(3))]
    adj, w, s = KINDS[kind](n, rng)
    perm = rng.permutation(n)  # new label of old vertex i is perm[i]
    inv = np.argsort(perm)
    adj = adj[np.ix_(inv, inv)]
    w = w[np.ix_(inv, inv)]
    np.fill_diagonal(adj, False)
    w = np.where(adj, w, 0).astype(np.float32)
    return adj, w, int(perm[s])


def sample_example_antibf(rng, n_min, n_max, ps=None, directed=True, family="er"):
    from sssp_data.labels import make_example
    n = int(rng.integers(n_min, n_max + 1))
    adj, w, s = sample_antibf(n, rng)
    return make_example(adj, w, s, p=float("nan"), directed=True)


def generate_antibf(num, n_min, n_max, seed=0):
    rng = np.random.default_rng(seed)
    return [sample_example_antibf(rng, n_min, n_max) for _ in range(num)]


def install():
    """Make sssp_data's fresh-graph sampler draw anti-BF graphs (call before training starts)."""
    import sssp_data.dataset as ds
    ds.sample_example = sample_example_antibf
