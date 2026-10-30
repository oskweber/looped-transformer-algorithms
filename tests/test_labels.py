import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import (  # noqa: E402
    IGNORE_INDEX,
    RandomShortestPathDataset,
    ShortestPathDataset,
    bellman_ford_trace,
    collate_padded,
    dijkstra,
    generate_examples,
    sample_er_graph,
)

CASES = [(n, p, d, seed) for n in (1, 2, 8, 25) for p in (0.05, 0.2, 0.6) for d in (True, False) for seed in range(3)]


def to_nx(adj, weight, directed):
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_nodes_from(range(adj.shape[0]))
    for u, v in zip(*np.nonzero(adj)):
        g.add_edge(int(u), int(v), weight=float(weight[u, v]))
    return g


@pytest.mark.parametrize("n,p,directed,seed", CASES)
def test_dijkstra_matches_networkx(n, p, directed, seed):
    rng = np.random.default_rng(seed)
    adj, weight = sample_er_graph(n, p, rng, directed=directed)
    s = int(rng.integers(n))
    dist, pred, order = dijkstra(weight, adj, s)
    ref_dist, ref_paths = nx.single_source_dijkstra(to_nx(adj, weight, directed), s)
    for v in range(n):
        if v in ref_dist:
            assert dist[v] == pytest.approx(ref_dist[v])
            assert pred[v] == (ref_paths[v][-2] if v != s else s)
            assert order[v] >= 0
        else:
            assert np.isinf(dist[v]) and pred[v] == v and order[v] == -1


@pytest.mark.parametrize("n,p,directed,seed", CASES)
def test_example_consistency(n, p, directed, seed):
    rng = np.random.default_rng(seed)
    adj, weight = sample_er_graph(n, p, rng, directed=directed)
    if not directed:
        assert (adj == adj.T).all() and (weight == weight.T).all()
    assert not adj.diagonal().any()
    assert ((weight > 0) == adj).all()

    from sssp_data import make_example
    s = int(rng.integers(n))
    r = make_example(adj, weight, s, p=p, directed=directed)
    dist, pred, reach, hops = r["dist"], r["pred"], r["reachable"], r["hops"]

    # predecessor relation is consistent with the distances
    assert pred[s] == s and dist[s] == 0 and hops[s] == 0
    for v in range(n):
        if reach[v] and v != s:
            u = int(pred[v])
            assert adj[u, v]
            assert dist[v].item() == pytest.approx(dist[u].item() + weight[u, v], abs=1e-5)
            assert hops[v] == hops[u] + 1
        elif not reach[v]:
            assert pred[v] == v and hops[v] == -1

    # Bellman-Ford: one row per iteration k = 0..h, converging to Dijkstra
    assert r["bf_dist"].shape == (r["hop_depth"] + 1, n)
    assert torch.allclose(r["bf_dist"][-1], dist, atol=1e-5)  # isclose treats inf == inf as close
    assert torch.equal(r["bf_pred"][-1], pred)
    # after k iterations exactly the vertices with hops <= k have their final distance
    for k in range(r["hop_depth"] + 1):
        settled = reach & (hops <= k)
        assert torch.allclose(r["bf_dist"][k][settled], dist[settled], atol=1e-5)
        assert (r["bf_dist"][k][reach & (hops > k)] > dist[reach & (hops > k)] + 1e-7).all()

    # Dijkstra settles in order of distance
    order = r["dijkstra_order"]
    by_order = dist[reach][torch.argsort(order[reach])]
    assert (by_order[1:] >= by_order[:-1]).all()


def test_bellman_ford_unreachable_rows_stay_inf():
    adj = np.zeros((3, 3), dtype=bool)
    adj[0, 1] = True
    weight = np.where(adj, 0.5, 0).astype(np.float32)
    bf_dist, bf_pred = bellman_ford_trace(weight, adj, 0)
    assert bf_dist.shape == (2, 3)
    assert np.isinf(bf_dist[:, 2]).all() and (bf_pred[:, 2] == 2).all()


def test_collate_padding(tmp_path):
    records = generate_examples(16, 5, 12, [0.2, 0.4], seed=1)
    path = tmp_path / "d.pt"
    torch.save(records, path)
    ds = ShortestPathDataset(path)
    loader = DataLoader(ds, batch_size=8, collate_fn=collate_padded)
    i = 0
    for batch in loader:
        B, N = batch["node_mask"].shape
        K = batch["bf_dist"].shape[1]
        assert batch["adj"].shape == (B, N, N) and batch["bf_pred"].shape == (B, K, N)
        for b in range(B):
            r = records[i]
            i += 1
            n = r["n"]
            assert batch["node_mask"][b].sum() == n
            assert torch.equal(batch["pred"][b, :n], r["pred"])
            assert (batch["pred"][b, n:] == IGNORE_INDEX).all()
            assert not batch["adj"][b, n:].any() and not batch["adj"][b, :, n:].any()
            assert not batch["reachable"][b, n:].any()
            # trace padded by repeating the converged row
            assert torch.equal(batch["bf_pred"][b, -1, :n], r["pred"])
    assert i == len(records)


def test_random_dataset_reproducible():
    ds = RandomShortestPathDataset(100, 8, 16, [0.3], seed=5)
    a, b = ds[7], ds[7]
    assert torch.equal(a["adj"], b["adj"]) and torch.equal(a["pred"], b["pred"])
    assert 8 <= a["n"] <= 16
