"""Weighted path excess, including downstream errors and invalid chains."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import collate_padded  # noqa: E402
from sssp_data.labels import make_example  # noqa: E402
from sssp_model.diagnostics import diagnose_graph  # noqa: E402
from sssp_model.path_metrics import PathCostMetrics, batch_path_metrics  # noqa: E402


def graph():
    adj = np.zeros((5, 5), dtype=bool)
    weight = np.zeros((5, 5), dtype=np.float32)
    for u, v, cost in ((0, 1, 1), (1, 2, 1), (0, 2, 3), (2, 3, 1), (2, 1, 1)):
        adj[u, v], weight[u, v] = True, cost
    return make_example(adj, weight, 0)


def measure(record, prediction):
    batch = collate_padded([record])
    costs, valid, eligible = batch_path_metrics(batch, torch.tensor([prediction]))
    metrics = PathCostMetrics()
    metrics.update(costs, batch["dist"], eligible, valid)
    return costs[0], valid[0], metrics.summary()


def test_excess_includes_downstream_paths_and_excludes_unreachable_source():
    record = graph()
    costs, valid, metrics = measure(record, [0, 0, 0, 2, 4])
    torch.testing.assert_close(costs[:4], torch.tensor([0., 1., 3., 4.], dtype=torch.float64))
    assert valid.tolist() == [True, True, True, True, False]
    assert metrics["path_targets"] == metrics["valid_paths"] == 3
    assert metrics["nonoptimal_paths"] == 2
    assert metrics["mean_path_excess"] == pytest.approx(2 / 3)
    assert metrics["mean_relative_path_excess"] == pytest.approx((1 / 2 + 1 / 3) / 3)
    assert metrics["mean_path_excess_nonoptimal"] == metrics["max_path_excess"] == 1
    assert metrics["mean_relative_path_excess_nonoptimal"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert metrics["optimal_path_rate"] == pytest.approx(1 / 3)
    diagnostic = diagnose_graph(record, [0, 0, 0, 2, 4])
    assert diagnostic["path_metrics"] == metrics
    assert diagnostic["targets"][2]["path_excess"] == 1


@pytest.mark.parametrize("prediction", [[0, 2, 1, 2, 4], [0, 1, 1, 2, 4]])
def test_cycles_and_downstream_targets_are_not_reported_as_zero_cost(prediction):
    _, _, metrics = measure(graph(), prediction)
    assert metrics["valid_paths"] == 0 and metrics["invalid_paths"] == 3
    assert metrics["valid_path_rate"] == metrics["optimal_path_rate"] == 0
    assert metrics["mean_path_excess"] is None
    assert metrics["mean_relative_path_excess"] is None


def test_source_only_graph_has_no_path_cost_denominator():
    record = make_example(np.zeros((1, 1), dtype=bool), np.zeros((1, 1), dtype=np.float32), 0)
    _, _, metrics = measure(record, [0])
    assert metrics["path_targets"] == 0
    assert metrics["valid_path_rate"] is None and metrics["mean_path_excess"] is None


def test_zero_distance_is_excluded_only_from_relative_excess():
    adj = np.array([[False, True], [False, False]])
    record = make_example(adj, np.zeros((2, 2), dtype=np.float32), 0)
    _, _, metrics = measure(record, [0, 0])
    assert metrics["valid_paths"] == 1 and metrics["zero_distance_valid_paths"] == 1
    assert metrics["mean_path_excess"] == 0
    assert metrics["relative_paths"] == 0 and metrics["mean_relative_path_excess"] is None


def test_batch_padding_and_longest_chain():
    adj = np.zeros((6, 6), dtype=bool)
    weight = np.zeros((6, 6), dtype=np.float32)
    for u in range(5):
        adj[u, u + 1], weight[u, u + 1] = True, 1
    chain = make_example(adj, weight, 0)
    tiny = make_example(np.zeros((1, 1), dtype=bool), np.zeros((1, 1), dtype=np.float32), 0)
    batch = collate_padded([chain, tiny])
    costs, valid, eligible = batch_path_metrics(batch, torch.tensor([[0, 0, 1, 2, 3, 4], [0, 0, 0, 0, 0, 0]]))
    assert valid[0].all() and not valid[1, 1:].any()
    torch.testing.assert_close(costs[0], torch.arange(6, dtype=torch.float64))
    metrics = PathCostMetrics()
    metrics.update(costs, batch["dist"], eligible, valid)
    assert metrics.summary()["path_targets"] == 5
    assert metrics.summary()["mean_path_excess"] == 0


def test_invalid_edge_is_not_a_valid_shortcut():
    # 0 -> 3 does not exist, even though the missing weight is stored as zero.
    _, valid, metrics = measure(graph(), [0, 0, 1, 0, 4])
    assert not valid[3]
    assert metrics["valid_paths"] == 2 and metrics["invalid_paths"] == 1
    assert metrics["mean_path_excess"] == 0 and metrics["valid_path_rate"] == pytest.approx(2 / 3)
