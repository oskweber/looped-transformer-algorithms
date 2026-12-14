"""Ablation study, part 1: how much each attention head contributes.

Three kinds of intervention, all through HookedGraphFPRM hooks:

  A. Knock-outs (hook_pattern): replace a head's attention with the uniform
     distribution over the real vertices; one head at a time, the "global" heads
     together, and all heads together.
  B. Oracle (hook_pattern): set the predecessor head's attention to 1 on the true
     predecessor in every iteration. Tests whether a perfect pointer would help.
  C. Output patching (hook_z) on paired graphs: a training-size graph G, and the same
     G with extra vertices that cannot change its shortest paths ("island": no edges
     between the parts; "downstream": edges only from G into the extras). On G's
     vertices, the head outputs of the big run are replaced by those of the G-alone
     run. Measures how much of the size effect flows through each head.
     C2 does the same on real large ER graphs: the small graph is the --prefix
     vertices nearest the source (closed under predecessors, so same dist and pred).

A and B run on in-distribution ER graphs (8-16 vertices) and on large ER graphs.
Metrics (interpretability/analysis.py): predecessor accuracy, MAE / MSE of the path
error (cost of the predicted path - dist) and of the one-step error, invalid rate,
iterations and share converged. By default every section is reported twice: with
threshold halting (residual < --fp-thresh, default 0.1 as in the FPRM paper) and with
the model's fixed training budget (--halting / --budget / --hard-cut to choose).
--model NAME runs another model (default run4591).

    python -m interpretability.ablate_attention
    python -m interpretability.ablate_attention --graphs 50 --large-n 64 --hard-cut 16

Outlook: what graph structure should modulate these effects (next ablations)
  - size n at fixed density p: in-degree grows ~ p n, so more near ties per vertex,
    and the global heads average over more vertices (dilution).
  - density p at fixed n: separates "more candidates" (in-degree) from "more vertices".
  - hop depth: the predecessor head's front stalls at ~6-10 hops (line graphs), so
    deep shortest-path trees should depend more on the global heads' calibration.
  - share of unreachable vertices: island extras are unreachable but still receive
    global attention, downstream extras are reachable; compare the two rows of C.
  - margin distribution: see attention_groups.py (tie-free vs many-ties groups).
  - weight scale / variance: shifts the distance range the code has to cover.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.analysis import (add_halting_arguments, describe_halting, evaluate,  # noqa: E402
                                       format_table, halting_modes, oracle_predecessor,
                                       patch_head_outputs, records_from, predecessor_heads, run, summarize,
                                       uniform_attention, vertex_metrics, z_hook)
from interpretability.plots import load_model  # noqa: E402
from sssp_model.registry import add_model_argument  # noqa: E402
from sssp_data.dataset import collate_padded  # noqa: E402
from sssp_data.labels import dijkstra, make_example  # noqa: E402
from sssp_data.probe_graphs import add_extra_vertices, er_records_spec, order_by_distance  # noqa: E402


def knockout_and_oracle(model, records, parents, run_kwargs, batch_size):
    """parents: the predecessor heads. Rows for groups of several heads only appear
    when the group differs from a single head and from all heads."""
    heads = list(range(model.config.num_heads))
    others = [h for h in heads if h not in parents]
    conditions = {"baseline": None}
    for h in heads:
        conditions[f"uniform head {h}" + (" (pred.)" if h in parents else "")] = [h]
    if len(parents) > 1 and others:
        conditions[f"uniform heads {','.join(map(str, parents))} (pred.)"] = parents
    if others and len(others) < len(heads):
        conditions[f"uniform heads {','.join(map(str, others))} (global)"] = others
    conditions["uniform all heads"] = heads
    results = {}
    for name, ablated in conditions.items():
        hooks = None if ablated is None else (
            lambda chunk, _, ablated=ablated: uniform_attention(ablated, collate_padded(chunk)["node_mask"]))
        results[name] = evaluate(model, records, batch_size, hooks, **run_kwargs)
    oracles = [[p] for p in parents] + ([parents] if len(parents) > 1 else [])
    for group in oracles:
        label = f"oracle head {group[0]}" if len(group) == 1 else f"oracle heads {','.join(map(str, group))}"
        results[label] = evaluate(
            model, records, batch_size,
            lambda chunk, _, group=group: oracle_predecessor(group, collate_padded(chunk)["pred"]), **run_kwargs)
    return results


def island_or_downstream_pairs(specs, extra, mode, rng):
    """(G, G + extra vertices, n of G): the extras cannot change G's shortest paths."""
    return [(make_example(a, w, s), make_example(*add_extra_vertices(a, w, extra, p, rng, mode), s), a.shape[0])
            for a, w, s, p in specs]


def prefix_pairs(specs, m):
    """(prefix, whole graph, m) for large graphs: vertices relabelled by distance from
    the source; the m nearest form a subgraph with exactly the same dist and pred, so
    the big graph is "the same graph plus everything further away"."""
    pairs = []
    for a, w, s, _ in specs:
        big_a, big_w, _ = order_by_distance(a, w, s)
        k = min(m, int(np.isfinite(dijkstra(big_w, big_a, 0)[0]).sum()))   # reachable vertices only
        pairs.append((make_example(big_a[:k, :k], big_w[:k, :k], 0), make_example(big_a, big_w, 0), k))
    return pairs


def output_patching(model, pairs, big_label, parents, run_kwargs, batch_size):
    """pairs: (small record, big record, n_small); the first n_small vertices of the big
    graph are the small graph with identical labels. Scores those vertices only."""
    heads = list(range(model.config.num_heads))
    others = [h for h in heads if h not in parents]
    conditions = {"small alone": None, big_label: []}
    for h in heads:
        conditions[f"patch head {h}"] = [h]
    if len(parents) > 1 and others:
        conditions[f"patch heads {','.join(map(str, parents))} (pred.)"] = parents
    if others and len(others) < len(heads):
        conditions[f"patch heads {','.join(map(str, others))} (global)"] = others
    conditions["patch all heads"] = heads
    rows = {name: [] for name in conditions}
    meta = {name: ([], []) for name in conditions}
    for i in range(0, len(pairs), batch_size):
        small, big, n_small = map(list, zip(*pairs[i:i + batch_size]))
        batch, output, cache = run(model, small, names=[z_hook()], **run_kwargs)
        for name, patched in conditions.items():
            if patched is None:
                b, o, first = batch, output, None
            else:
                hooks = patch_head_outputs(patched, cache[z_hook()], n_small) if patched else ()
                b, o, _ = run(model, big, fwd_hooks=hooks, **run_kwargs)
                first = n_small                       # score the small graph's vertices only
            rows[name].append(vertex_metrics(b, o, first))
            meta[name][0].extend(o["steps"].tolist())
            meta[name][1].extend(o["converged"].tolist())
    return {name: summarize(rows[name], *meta[name]) for name in conditions}


def report(model, args, run_kwargs, parents):
    """Sections A-C for one halting mode. Graphs come from args.seed, so every mode
    sees the same graphs."""
    rng = np.random.default_rng(args.seed)
    small_specs = er_records_spec(args.graphs, 8, 16, rng)
    large_specs = er_records_spec(args.graphs, args.large_n, args.large_n, rng)

    for label, specs in (("in distribution (8-16)", small_specs), (f"large ER (n = {args.large_n})", large_specs)):
        records = records_from([(a, w, s) for a, w, s, _ in specs])
        print(f"== A + B. Knock-outs and oracle, {label} ==")
        print(format_table(knockout_and_oracle(model, records, parents, run_kwargs, args.batch_size)), "\n")
    for mode in ("island", "downstream"):
        print(f"== C1. Output patching, G (8-16) + {args.extra} {mode} vertices; metrics on G's vertices ==")
        pairs = island_or_downstream_pairs(small_specs, args.extra, mode, rng)
        print(format_table(output_patching(model, pairs, f"G + {args.extra} {mode}", parents, run_kwargs,
                                           args.batch_size)), "\n")
    print(f"== C2. Output patching, large ER (n = {args.large_n}) vs its {args.prefix} vertices nearest "
          f"the source; metrics on those {args.prefix} ==")
    print(format_table(output_patching(model, prefix_pairs(large_specs, args.prefix), f"whole graph (n = {args.large_n})",
                                       parents, run_kwargs, args.batch_size)), "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--graphs", type=int, default=150, help="graphs per family")
    parser.add_argument("--large-n", type=int, default=48)
    parser.add_argument("--extra", type=int, default=52, help="extra vertices for output patching")
    parser.add_argument("--prefix", type=int, default=16,
                        help="C2: nearest vertices kept as the small graph of a large ER graph")
    add_halting_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--head", type=int, nargs="+", default=None,
                        help="predecessor head(s) (default: every head with >= 0.5 attention on the "
                             "true predecessor; warns when a head is unclear)")
    args = parser.parse_args()

    model = load_model(args.model)
    print(f"model: {args.model}")
    specs = er_records_spec(args.graphs, 8, 16, np.random.default_rng(args.seed))
    parents = predecessor_heads(model, records_from([(a, w, s) for a, w, s, _ in specs[:50]]),
                                "ablate_attention", args.head)
    print(f"predecessor head{'s' if len(parents) > 1 else ''}: {', '.join(map(str, parents))} "
          f"(most attention on the true predecessor)")
    for label, run_kwargs in halting_modes(args, model):
        print(f"\n######## {label}: {describe_halting(label, run_kwargs)}\n")
        report(model, args, run_kwargs, parents)


if __name__ == "__main__":
    main()
