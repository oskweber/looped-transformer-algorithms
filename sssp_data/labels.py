"""Shortest-path labels and algorithm traces.

Conventions (shared with the model):
    pred[v] = u  means "the predecessor of v on its shortest path from s is u",
                 i.e. the target of row v of the model's (n, n) logit matrix M.
    pred[s] = s, and pred[v] = v for vertices unreachable from s.
    dist[v] = shortest-path distance from s (inf if unreachable).
Ties (probability ~0 with continuous weights) are broken towards the lowest index.
"""

import heapq

import numpy as np
import torch


def dijkstra(weight, adj, s):
    """Dijkstra from source s.

    Returns
        dist  : (n,) float64, inf if unreachable
        pred  : (n,) int64
        order : (n,) int64, rank at which each vertex is settled (source = 0), -1 if unreachable
    """
    n = adj.shape[0]
    dist = np.full(n, np.inf)
    pred = np.arange(n)
    order = np.full(n, -1)
    dist[s] = 0.0
    heap = [(0.0, s)]
    rank = 0
    while heap:
        d, u = heapq.heappop(heap)
        if order[u] >= 0:
            continue
        order[u] = rank
        rank += 1
        for v in np.flatnonzero(adj[u]):
            nd = d + float(weight[u, v])
            if nd < dist[v] or (nd == dist[v] and order[v] < 0 and u < pred[v]):
                dist[v] = nd
                pred[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, pred, order


def bellman_ford_trace(weight, adj, s):
    """Synchronous (Jacobi) Bellman-Ford from source s.

    bf_dist[k, v] is the length of the shortest s->v path using at most k edges (inf if none),
    bf_pred[k, v] the corresponding predecessor (same conventions as `dijkstra`).
    Runs until convergence, so the trace has h + 1 rows (k = 0..h) where h is the hop depth.
    """
    n = adj.shape[0]
    w = np.where(adj, weight.astype(np.float64), np.inf)  # w[u, v], inf if no edge
    dist = np.full(n, np.inf)
    dist[s] = 0.0
    pred = np.arange(n)
    dists, preds = [dist.copy()], [pred.copy()]
    for _ in range(n - 1):
        cand = dist[:, None] + w                 # cand[u, v] = dist[u] + w[u, v]
        best_u = np.argmin(cand, axis=0)         # argmin picks the lowest index on ties
        best = cand[best_u, np.arange(n)]
        improve = best < dist
        if not improve.any():
            break
        dist = np.where(improve, best, dist)
        pred = np.where(improve, best_u, pred)
        dists.append(dist.copy())
        preds.append(pred.copy())
    return np.stack(dists), np.stack(preds)


def hop_counts(pred, s, reachable):
    """Number of edges on each vertex's shortest path from s (-1 if unreachable)."""
    n = pred.shape[0]
    hops = np.full(n, -1)
    hops[s] = 0
    for v in range(n):
        if not reachable[v] or hops[v] >= 0:
            continue
        path = []
        u = v
        while hops[u] < 0:
            path.append(u)
            u = pred[u]
        for x in reversed(path):
            hops[x] = hops[pred[x]] + 1
    return hops


def make_example(adj, weight, s, p=float("nan"), directed=True):
    """Assemble one training record (dict of tensors) for the graph (adj, weight) and source s."""
    dist, pred, order = dijkstra(weight, adj, s)
    reachable = np.isfinite(dist)
    hops = hop_counts(pred, s, reachable)
    bf_dist, bf_pred = bellman_ford_trace(weight, adj, s)
    n = adj.shape[0]
    return {
        "n": n,
        "source": s,
        "adj": torch.from_numpy(adj.astype(bool)),
        "weight": torch.from_numpy(weight.astype(np.float32)),
        "pred": torch.from_numpy(pred.astype(np.int64)),
        "dist": torch.from_numpy(dist.astype(np.float32)),
        "reachable": torch.from_numpy(reachable),
        "hops": torch.from_numpy(hops.astype(np.int64)),
        "hop_depth": int(hops.max()),
        "dijkstra_order": torch.from_numpy(order.astype(np.int64)),
        "bf_dist": torch.from_numpy(bf_dist.astype(np.float32)),
        "bf_pred": torch.from_numpy(bf_pred.astype(np.int64)),
        "p": float(p),
        "directed": bool(directed),
    }
