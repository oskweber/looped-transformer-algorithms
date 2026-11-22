"""CPU diagnostics for predecessor trees, paths, and graph difficulty."""

from collections import defaultdict
import math

import torch

from .path_metrics import PathCostMetrics


def target_cost_summary(targets):
    """Use the same cost aggregation as the training/evaluation entry point."""
    metrics = PathCostMetrics()
    costs = torch.tensor([item["path_cost"] if item["valid_path"] else 0.0 for item in targets], dtype=torch.float64)
    reference = torch.tensor([item["reference_distance"] for item in targets], dtype=torch.float64)
    eligible = torch.tensor([item["hops"] != 0 for item in targets], dtype=torch.bool)
    valid = torch.tensor([item["valid_path"] for item in targets], dtype=torch.bool)
    metrics.update(costs, reference, eligible, valid)
    return metrics.summary()


def diagnose_graph(record, prediction, index=0):
    """Keep reference-label accuracy separate from valid/optimal reconstructed paths.

    Cycles and invalid edges are overlapping categories. Unreachable target nodes
    are excluded, exactly as in training/evaluation. Path costs use a tolerance
    because stored distances and weights are float32.
    """
    n, source = int(record["n"]), int(record["source"])
    adj, weights = record["adj"].bool(), record["weight"].double()
    pred = [int(value) for value in prediction[:n]]
    reference = record["pred"].tolist()
    reachable = record["reachable"].tolist()
    cycles, targets = set(), []
    for v in range(n):
        if not reachable[v]:
            continue
        current, path, seen = v, [], {}
        invalid_link, cost, cycle = False, 0.0, False
        while current != source:
            if current in seen:
                loop = path[seen[current]:]
                rotation = loop.index(min(loop))
                cycles.add(tuple(loop[rotation:] + loop[:rotation]))
                cycle = True
                break
            seen[current] = len(path)
            path.append(current)
            parent = pred[current]
            if not 0 <= parent < n:
                invalid_link = True
                break
            if not adj[parent, current]:
                invalid_link = True
            cost += float(weights[parent, current])
            current = parent
        valid_path = current == source and not invalid_link
        reference_distance = float(record["dist"][v])
        optimal = valid_path and math.isclose(cost, reference_distance, rel_tol=1e-5, abs_tol=1e-5)
        excess = (0.0 if optimal else max(0.0, cost - reference_distance)) if valid_path and v != source else None
        parent = pred[v]
        invalid_predecessor = v != source and (not 0 <= parent < n or not bool(adj[parent, v]))
        targets.append(dict(node=v, reference=reference[v], predicted=parent,
                            correct=parent == reference[v], hops=int(record["hops"][v]),
                            in_degree=int(adj[:, v].sum()), invalid_predecessor=invalid_predecessor,
                            cycle_affected=cycle, valid_path=valid_path, optimal_path=optimal,
                            path_cost=cost if valid_path else None,
                            reference_distance=reference_distance, path_excess=excess,
                            relative_path_excess=excess / reference_distance if excess is not None and reference_distance > 0 else None))

    # Weak connectivity is distinct from reachability from the directed source.
    weak = adj | adj.T
    remaining, components = set(range(n)), 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            neighbours = set(torch.where(weak[stack.pop()])[0].tolist()) & remaining
            remaining.difference_update(neighbours)
            stack.extend(neighbours)

    wrong = sum(not item["correct"] for item in targets)
    invalid = sum(item["invalid_predecessor"] for item in targets)
    source_wrong = pred[source] != source
    return dict(index=index, n=n, source=source, p=float(record.get("p", float("nan")))
                if math.isfinite(float(record.get("p", float("nan")))) else None,
                directed=bool(record.get("directed", True)), edge_count=int(adj.sum()),
                density=float(adj.sum()) / max(n * (n - 1), 1),
                reachable_nodes=len(targets), reachable_fraction=len(targets) / n,
                fully_reachable=len(targets) == n, weak_components=components,
                hop_depth=int(record["hop_depth"]), mean_in_degree=float(adj.sum(0).float().mean()),
                correct=wrong == 0, wrong_nodes=wrong, source_wrong=source_wrong,
                invalid_predecessors=invalid,
                self_predecessors=sum(item["predicted"] == item["node"] != source for item in targets),
                cycle_count=len(cycles), cycle_affected_targets=sum(item["cycle_affected"] for item in targets),
                invalid_paths=sum(not item["valid_path"] for item in targets),
                nonoptimal_valid_paths=sum(item["valid_path"] and not item["optimal_path"] for item in targets),
                alternative_optimal_targets=sum(item["node"] != source and not item["correct"] and item["optimal_path"] for item in targets),
                all_paths_optimal=not source_wrong and all(item["optimal_path"] for item in targets),
                targets=targets, path_metrics=target_cost_summary(targets))


def aggregate_graphs(rows):
    count = len(rows)
    targets = sum(row["reachable_nodes"] for row in rows)
    failures = [row for row in rows if not row["correct"]]
    return dict(graphs=count, failed_graphs=len(failures),
                graph_acc=sum(row["correct"] for row in rows) / count if count else None,
                pred_acc=1 - sum(row["wrong_nodes"] for row in rows) / targets if targets else None,
                optimal_tree_acc=sum(row["all_paths_optimal"] for row in rows) / count if count else None,
                mean_wrong_nodes_per_failed_graph=sum(row["wrong_nodes"] for row in failures) / len(failures) if failures else 0,
                **target_cost_summary([target for row in rows for target in row["targets"]]),
                failure_categories=dict(
                    invalid_predecessor=sum(row["invalid_predecessors"] > 0 for row in failures),
                    source_error=sum(row["source_wrong"] for row in failures),
                    cycle=sum(row["cycle_count"] > 0 for row in failures),
                    invalid_reconstructed_path=sum(row["invalid_paths"] > 0 for row in failures),
                    valid_but_nonoptimal_path=sum(row["nonoptimal_valid_paths"] > 0 for row in failures),
                    alternative_optimal_tree=sum(row["all_paths_optimal"] for row in failures)))


def summarize_diagnostics(rows):
    """Report denominators for each feature bucket; associations are not causal."""
    grouped = {}
    for feature in ("n", "p", "hop_depth", "fully_reachable", "weak_components", "directed"):
        buckets = defaultdict(list)
        for row in rows:
            buckets[str(row[feature])].append(row)
        grouped[feature] = {key: aggregate_graphs(bucket) for key, bucket in sorted(buckets.items())}
    density_buckets = defaultdict(list)
    for row in rows:
        upper = next(bound for bound in (0.1, 0.2, 0.3, 0.4, 0.6, 1.0) if row["density"] <= bound)
        lower = {0.1: 0.0, 0.2: 0.1, 0.3: 0.2, 0.4: 0.3, 0.6: 0.4, 1.0: 0.6}[upper]
        density_buckets[f"{lower:.1f}–{upper:.1f}"].append(row)
    grouped["density"] = {key: aggregate_graphs(bucket) for key, bucket in sorted(density_buckets.items())}
    target_groups = {}
    for feature in ("hops", "in_degree"):
        buckets = defaultdict(list)
        for row in rows:
            for target in row["targets"]:
                buckets[str(target[feature])].append(target)
        target_groups[feature] = {
            key: dict(targets=len(bucket), pred_acc=sum(item["correct"] for item in bucket) / len(bucket),
                      valid_path_acc=sum(item["valid_path"] for item in bucket) / len(bucket),
                      optimal_path_acc=sum(item["optimal_path"] for item in bucket) / len(bucket),
                      **target_cost_summary(bucket))
            for key, bucket in sorted(buckets.items())}
    return dict(overall=aggregate_graphs(rows), by_graph_feature=grouped, by_target_feature=target_groups,
                notes=["Failure categories overlap; counts are failed graphs, not percentages.",
                       "Feature groups report associations and may confound size, density, and reachability.",
                       "All evaluated graphs belong to the supplied dataset; current generated data is ER.",
                       "Reference accuracy is exact; path optimality uses abs/rel tolerance 1e-5.",
                       "Reference accuracy includes the source; path-excess metrics exclude it and unreachable targets.",
                       "Path-excess means condition on valid paths; relative excess additionally requires positive reference distance."])
