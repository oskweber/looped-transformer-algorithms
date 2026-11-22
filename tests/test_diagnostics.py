"""Distinguish exact labels, structural failures, and optimal alternative paths."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data.labels import make_example  # noqa: E402
from sssp_model.diagnostics import diagnose_graph, summarize_diagnostics  # noqa: E402


def example(n=4):
    adj = np.zeros((n, n), dtype=bool)
    weight = np.zeros((n, n), dtype=np.float32)
    for u, v, w in ((0, 1, 1), (1, 2, 1), (0, 2, 3), (2, 3, 1), (2, 1, 1)):
        adj[u, v], weight[u, v] = True, w
    return make_example(adj, weight, 0, p=0.2)


def test_correct_tree_and_unreachable_nodes():
    record = example(5)
    prediction = record["pred"].tolist()
    prediction[4] = 99  # unreachable target must not affect accuracy or paths
    row = diagnose_graph(record, prediction)
    assert row["correct"] and row["all_paths_optimal"]
    assert row["reachable_nodes"] == 4 and not row["fully_reachable"]
    assert row["weak_components"] == 2
    assert row["invalid_predecessors"] == row["cycle_count"] == 0


def test_cycles_can_use_valid_edges():
    row = diagnose_graph(example(), [0, 2, 1, 2])
    assert not row["correct"]
    assert row["invalid_predecessors"] == 0
    assert row["cycle_count"] == 1
    assert row["cycle_affected_targets"] == 3  # includes downstream target 3
    assert row["invalid_paths"] == 3


def test_invalid_edge_and_cycle_categories_overlap():
    row = diagnose_graph(example(), [0, 0, 3, 2])
    assert row["invalid_predecessors"] == 1
    assert row["cycle_count"] == 1 and row["cycle_affected_targets"] == 2
    summary = summarize_diagnostics([row])
    categories = summary["overall"]["failure_categories"]
    assert categories["invalid_predecessor"] == categories["cycle"] == 1
    assert summary["by_graph_feature"]["n"]["4"]["failed_graphs"] == 1


def test_valid_but_longer_paths():
    row = diagnose_graph(example(), [0, 0, 0, 2])
    assert row["invalid_paths"] == row["cycle_count"] == 0
    assert row["nonoptimal_valid_paths"] == 2  # longer route also affects node 3
    assert row["wrong_nodes"] == 1
    assert not row["all_paths_optimal"]


def test_alternative_optimal_tree_is_not_a_path_error():
    record = example()
    record["weight"][0, 2] = 2
    record = make_example(record["adj"].numpy(), record["weight"].numpy(), 0)
    prediction = record["pred"].tolist()
    prediction[2] = 1 if prediction[2] == 0 else 0
    row = diagnose_graph(record, prediction)
    assert not row["correct"] and row["all_paths_optimal"]
    assert row["alternative_optimal_targets"] == 1
    assert row["invalid_paths"] == row["nonoptimal_valid_paths"] == 0


def test_source_error_is_separate_from_path_optimality():
    row = diagnose_graph(example(), [1, 0, 1, 2])
    assert row["source_wrong"] and not row["correct"] and not row["all_paths_optimal"]
    assert row["invalid_paths"] == row["nonoptimal_valid_paths"] == 0
    assert row["alternative_optimal_targets"] == 0
