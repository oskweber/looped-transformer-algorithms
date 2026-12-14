"""deep_chain generator and graph-family mixtures."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import RandomShortestPathDataset, generate_examples  # noqa: E402
from sssp_data.graphs import parse_families, sample_deep_chain_graph  # noqa: E402
from sssp_data.labels import dijkstra  # noqa: E402


def chain_of(adj, weight, source):
    """Vertices in shortest-path order from Dijkstra, with their hop counts."""
    dist, pred, _ = dijkstra(weight, adj, source)
    order = np.argsort(dist)
    return dist, pred, order


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n,p", [(8, 0.1), (24, 0.3), (48, 0.2)])
def test_shortest_path_tree_is_the_chain(seed, n, p):
    adj, weight, s = sample_deep_chain_graph(n, p, np.random.default_rng(seed), shorter_frac=0)
    assert adj.shape == weight.shape == (n, n) and not adj.diagonal().any()
    assert weight.dtype == np.float32 and (weight[adj] > 0).all() and (weight[adj] <= 1.0).all()
    assert (weight[~adj] == 0).all()
    dist, pred, order = chain_of(adj, weight, s)
    assert np.isfinite(dist).all() and order[0] == s
    # every vertex's parent is the previous vertex on the chain: hop count = chain position
    assert (pred[order[1:]] == order[:-1]).all()
    assert (np.diff(dist[order]) > 0).all()                        # distances strictly increase


@pytest.mark.parametrize("seed", range(4))
def test_competing_edges_are_strictly_longer(seed):
    adj, weight, s = sample_deep_chain_graph(32, 0.3, np.random.default_rng(seed), shorter_frac=0)
    dist, pred, _ = chain_of(adj, weight, s)
    u, v = np.nonzero(adj)
    reduced = weight[u, v] - (dist[v] - dist[u])
    on_tree = pred[v] == u
    assert np.allclose(reduced[on_tree], 0, atol=1e-5)
    assert (reduced[~on_tree] > 0).all()
    assert (~on_tree).sum() > 0                                     # there are competitors
    assert (reduced[~on_tree] < 0.03).any()                         # including near ties


def test_reproducible_and_directed_only():
    a = sample_deep_chain_graph(16, 0.2, np.random.default_rng(3))
    b = sample_deep_chain_graph(16, 0.2, np.random.default_rng(3))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with pytest.raises(ValueError):
        sample_deep_chain_graph(16, 0.2, np.random.default_rng(3), directed=False)


def test_shorter_shortcuts_sometimes_win():
    """Default 5 % shorter shortcuts: some chains are cut short, weights stay in range,
    every vertex stays reachable."""
    depths = []
    for seed in range(60):
        adj, weight, s = sample_deep_chain_graph(32, 0.3, np.random.default_rng(seed))
        assert (weight[adj] >= 1e-3).all() and (weight[adj] <= 1.0).all()
        dist, pred, _ = dijkstra(weight, adj, s)
        assert np.isfinite(dist).all()
        hops = np.zeros(32, int)
        for v in np.argsort(dist)[1:]:
            hops[v] = hops[pred[v]] + 1
        depths.append(hops.max())
    assert min(depths) < 31 and max(depths) == 31


def test_examples_use_the_chain_source_and_full_depth():
    for record in generate_examples(5, 10, 20, [0.2], seed=1, family="deep_chain"):
        assert float(record["dist"][record["source"]]) == 0 and bool(record["reachable"].all())
        assert record["hop_depth"] >= 0.3 * (record["n"] - 1)   # winning shortcuts skip only a few hops


def test_parse_families():
    assert parse_families("er") == {"er": 1.0}
    assert parse_families("er:1,deep_chain:3") == {"er": 0.25, "deep_chain": 0.75}
    with pytest.raises(ValueError):
        parse_families("lines:1")


def test_single_family_mixture_keeps_er_graphs_unchanged():
    plain = RandomShortestPathDataset(6, 8, 16, [0.1, 0.2], seed=4)
    mixed = RandomShortestPathDataset(6, 8, 16, [0.1, 0.2], seed=4, family=parse_families("er"))
    for i in range(6):
        assert all(np.array_equal(plain[i][k], mixed[i][k]) for k in ("adj", "weight", "source"))


def test_mixture_draws_both_families():
    data = RandomShortestPathDataset(200, 12, 12, [0.2], seed=0, family=parse_families("er:0.5,deep_chain:0.5"))
    deep = sum(data[i]["hop_depth"] == 11 for i in range(200))
    assert 60 < deep < 140
