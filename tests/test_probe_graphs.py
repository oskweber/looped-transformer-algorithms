"""The probe graphs have the shortest-path structure their comments promise."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data.labels import dijkstra, hop_counts  # noqa: E402
from sssp_data.probe_graphs import line_graph, near_tie_graph, parallel_graph  # noqa: E402


@pytest.mark.parametrize("graph", [line_graph(10), parallel_graph(3), parallel_graph(3, -0.1, gap_at="last"),
                                   near_tie_graph()])
def test_graph_format(graph):
    adj, weight = graph
    assert adj.shape == weight.shape and not adj.diagonal().any()
    assert (weight[adj] > 0).all() and (weight[~adj] == 0).all()


def test_line_graph():
    adj, weight = line_graph(6)
    dist, pred, _ = dijkstra(weight, adj, 0)
    assert pred.tolist() == [0, 0, 1, 2, 3, 4]
    assert adj.sum(0).max() == 1                      # one in-edge per vertex
    assert np.allclose(dist, 0.5 * np.arange(6))


@pytest.mark.parametrize("gap_at", ["first", "last"])
@pytest.mark.parametrize("k", [1, 3, 8])
def test_parallel_graph_parent_follows_sign_of_gap(k, gap_at):
    t = 2 * k + 1
    for gap, parent in ((0.05, k), (-0.05, 2 * k)):
        adj, weight = parallel_graph(k, gap=gap, gap_at=gap_at)
        assert adj.shape == (2 * k + 2,) * 2 and adj.sum() == 2 * (k + 1)
        dist, pred, _ = dijkstra(weight, adj, 0)
        assert pred[t] == parent
        assert dist[t] == pytest.approx(0.3 * (k + 1) + min(gap, 0))
        assert hop_counts(pred, 0, np.isfinite(dist))[t] == k + 1


def test_parallel_graph_rejects_nonpositive_weights():
    with pytest.raises(ValueError):
        parallel_graph(3, gap=-0.3)


def test_near_tie():
    adj, weight = near_tie_graph()
    dist, pred, _ = dijkstra(weight, adj, 0)
    assert pred[6] == 1
    assert dist[7] + weight[7, 6] - dist[6] == pytest.approx(0.006, abs=1e-6)
    for w, parent in ((0.051, 1), (0.053, 7)):        # flips above w(1 -> 6) = 0.052
        changed = weight.copy()
        changed[1, 6] = w
        assert dijkstra(changed, adj, 0)[1][6] == parent


def _er(seed=0, n=14, p=0.3):
    from sssp_data.graphs import sample_er_graph
    return sample_er_graph(n, p, np.random.default_rng(seed))


@pytest.mark.parametrize("seed", range(5))
def test_margin_transforms_keep_the_shortest_path_tree(seed):
    from sssp_data.probe_graphs import add_small_margins, parent_margins, enforce_min_margin
    adj, weight = _er(seed)
    dist, pred, _ = dijkstra(weight, adj, 0)
    free = enforce_min_margin(adj, weight, 0, delta=0.1)
    small = add_small_margins(adj, weight, 0, np.random.default_rng(seed), max_margin=0.02)
    for a, w in (free, small):
        d2, p2, _ = dijkstra(w, a, 0)
        assert np.allclose(d2, dist) and (p2 == pred).all()
    assert np.nanmin(np.append(parent_margins(*free, 0)[0], np.inf)) >= 0.1
    margin_before = parent_margins(adj, weight, 0)[0]
    margin_after = parent_margins(*small, 0)[0]
    assert np.nanmean(margin_after < 0.02 + 1e-6) >= np.nanmean(margin_before < 0.02)


@pytest.mark.parametrize("mode", ["island", "downstream"])
def test_extra_vertices_do_not_change_original_labels(mode):
    from sssp_data.probe_graphs import add_extra_vertices
    adj, weight = _er(3, n=10)
    dist, pred, _ = dijkstra(weight, adj, 0)
    big_adj, big_weight = add_extra_vertices(adj, weight, 20, 0.2, np.random.default_rng(0), mode)
    d2, p2, _ = dijkstra(big_weight, big_adj, 0)
    assert big_adj.shape == (30, 30) and not big_adj[10:, :10].any()
    assert np.allclose(d2[:10], dist) and (p2[:10] == pred).all()
    assert np.isinf(d2[10:]).all() == (mode == "island")


@pytest.mark.parametrize("seed", range(4))
def test_distance_order_prefix_keeps_labels(seed):
    from sssp_data.probe_graphs import order_by_distance
    adj, weight = _er(seed, n=40, p=0.15)
    big_adj, big_weight, order = order_by_distance(adj, weight, 5)
    assert order[0] == 5
    dist, pred, _ = dijkstra(big_weight, big_adj, 0)
    for m in (6, 12):
        m = min(m, int(np.isfinite(dist).sum()))
        d2, p2, _ = dijkstra(big_weight[:m, :m], big_adj[:m, :m], 0)
        assert np.allclose(d2, dist[:m]) and (p2 == pred[:m]).all()
