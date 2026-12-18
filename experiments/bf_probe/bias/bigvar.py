"""Graphs up to 200 vertices with a weight distribution that changes from graph to graph.

sample_bigvar(rng, n_min, n_max) -> record (sssp_data.labels.make_example)
  family: 60% directed ER with mean out-degree c ~ U(1.5, 6) (p = c / (n-1), at most 0.5),
          40% anti-Bellman-Ford structures from antibf.py (chain / grid / tree with expensive shortcuts).
  weights (ER and grid): one distribution drawn per graph from
          uniform(lo, hi), log-uniform(10^-a, 1), exponential, beta(a, b), discrete k/K, bimodal cheap/expensive;
          always rescaled into [1e-3, 1]. Chain and tree keep their trap weights (cheap path, expensive shortcuts).
"""
import numpy as np

from antibf import sample_antibf

W_LOW = 1e-3


def draw_weights(rng, size):
    kind = int(rng.integers(6))
    if kind == 0:
        lo = rng.uniform(W_LOW, 0.5); hi = rng.uniform(lo + 0.05, 1.0)
        w = rng.uniform(lo, hi, size)
    elif kind == 1:
        a = rng.uniform(0.5, 3.0)
        w = 10 ** rng.uniform(-a, 0.0, size)
    elif kind == 2:
        w = rng.exponential(1.0, size); w = w / max(w.max(), 1e-9)
    elif kind == 3:
        a, b = np.exp(rng.uniform(np.log(0.3), np.log(3.0), 2))
        w = rng.beta(a, b, size)
    elif kind == 4:
        K = int(rng.integers(2, 11))
        w = rng.integers(1, K + 1, size) / K
    else:
        q = rng.uniform(0.1, 0.9)
        w = np.where(rng.random(size) < q, rng.uniform(W_LOW, 0.1, size), rng.uniform(0.5, 1.0, size))
    return np.clip(w, W_LOW, 1.0).astype(np.float32)


def sample_bigvar(rng, n_min, n_max):
    from sssp_data.labels import make_example
    n = int(rng.integers(n_min, n_max + 1))
    if rng.random() < 0.6:
        c = rng.uniform(1.5, 6.0)
        p = min(c / (n - 1), 0.5)
        adj = rng.random((n, n)) < p
        np.fill_diagonal(adj, False)
        w = np.where(adj, draw_weights(rng, (n, n)), 0).astype(np.float32)
        s = int(rng.integers(n))
    else:
        kind = ["chain", "grid", "tree"][int(rng.integers(3))]
        adj, w, s = sample_antibf(n, rng, kind)
        if kind == "grid":
            w = np.where(adj, draw_weights(rng, (n, n)), 0).astype(np.float32)
    return make_example(adj, w, s, p=float("nan"), directed=True)


def generate_bigvar(num, n_min, n_max, seed):
    rng = np.random.default_rng(seed)
    return [sample_bigvar(rng, n_min, n_max) for _ in range(num)]
