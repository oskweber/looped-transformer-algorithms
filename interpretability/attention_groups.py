"""Compare what each head attends to, and how well the model does, across groups of graphs.

Groups (each a list of graphs with a source):
  in-dist ER          training distribution, 8-16 vertices
  in-dist margin >= 0.1   the same graphs, competing in-edges removed until every
                          margin >= --delta (enforce_min_margin)
  in-dist margin < 0.02   the same graphs, every vertex's best competitor reweighted to
                          a margin below --max-margin (add_small_margins)
  large ER            same p, --large-n vertices; plus its two margin-controlled versions
  G (small)           in-distribution graphs G ...
  G + island          ... with --extra unreachable extra vertices (no edges to G)
  G + downstream      ... with extra vertices that only receive edges from G
  line 8 / line 32    path graphs (one graph each)

"Margin" of a vertex: how much longer its best path through a non-parent in-neighbour
is than its shortest path. The margin transformations (sssp_data/probe_graphs.py) keep
the shortest-path tree, so labels stay the same; only the competition changes.

Printed / written:
  1. attention of the final iteration per head (interpretability.analysis.head_statistics):
       parent    mass on the true predecessor     in_edges  mass on actual in-neighbours
       source    mass on the source               farthest  mass on the farthest reachable vertex
       entropy   entropy / log n (1 = uniform)    dist_corr corr(attention, sender distance)
     Uniform attention puts 1/n on any single vertex: compare with the "1/n" value.
  2. model metrics per group, plus the share of targets with margin < 0.03
  3. accuracy by margin bucket per group
Files in --out: attention_groups.png, head_stats.csv, metrics.csv; with --halting both
(default: the training budget only) one subfolder per mode (budget<T>/, threshold/), and for a --model
other than run4591 everything goes into a subfolder named after the model.

Model metrics cover all reachable non-source vertices of a group, so "G + downstream"
includes the (reachable) extras; ablate_attention.py scores G's vertices only.

    python -m interpretability.attention_groups
    python -m interpretability.attention_groups --graphs 50 --fp-thresh 1e-3
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.analysis import (MARGIN_BUCKETS, METRIC_COLUMNS, accuracy_by_margin,  # noqa: E402
                                       add_halting_arguments, describe_halting, format_table,
                                       halting_modes, mode_dir,
                                       head_statistics, keep_last, pattern_hook, records_from, run,
                                       summarize, target_margins, vertex_metrics)
from interpretability.plots import ROOT, load_model  # noqa: E402
from sssp_model.registry import add_model_argument, output_dir  # noqa: E402
from sssp_data.probe_graphs import (add_small_margins, add_extra_vertices, er_records_spec,  # noqa: E402
                                    line_graph, enforce_min_margin)

STATS = ("parent", "in_edges", "source", "farthest", "entropy", "dist_corr")


def build_groups(args, rng):
    small = er_records_spec(args.graphs, 8, 16, rng)
    large = er_records_spec(args.graphs, args.large_n, args.large_n, rng)
    pairs = er_records_spec(args.graphs, 8, 16, rng)

    def plain(specs):
        return [(a, w, s) for a, w, s, _ in specs]

    def min_margin(specs):
        return [(*enforce_min_margin(a, w, s, args.delta), s) for a, w, s, _ in specs]

    def small_margins(specs):
        return [(*add_small_margins(a, w, s, rng, args.max_margin), s) for a, w, s, _ in specs]

    big = f"large ER ({args.large_n})"
    return {
        "in-dist ER": plain(small),
        "in-dist margin >= 0.1": min_margin(small),
        "in-dist margin < 0.02": small_margins(small),
        big: plain(large),
        f"{big} margin >= 0.1": min_margin(large),
        f"{big} margin < 0.02": small_margins(large),
        "G (small)": plain(pairs),
        f"G + {args.extra} island": [(*add_extra_vertices(a, w, args.extra, p, rng, "island"), s)
                                     for a, w, s, p in pairs],
        f"G + {args.extra} downstream": [(*add_extra_vertices(a, w, args.extra, p, rng, "downstream"), s)
                                         for a, w, s, p in pairs],
        "line 8": [(*line_graph(8), 0)],
        "line 32": [(*line_graph(32), 0)],
    }


def analyse(model, graphs, run_kwargs, batch_size):
    name = pattern_hook(model.config.num_layers - 1)
    records = records_from(graphs)
    per_batch, sizes, rows, steps, converged = [], [], [], [], []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        hooks, store = keep_last([name])
        batch, output, _ = run(model, chunk, fwd_hooks=hooks, **run_kwargs)
        per_batch.append(head_statistics(batch, store[name]))
        sizes.append(len(chunk))
        rows.append(vertex_metrics(batch, output))
        steps += output["steps"].tolist()
        converged += output["converged"].tolist()
    stats = {k: np.average([b[k] for b in per_batch], axis=0, weights=sizes) for k in STATS}
    metrics = summarize(rows, steps, converged)
    margins = target_margins(graphs)
    correct = np.concatenate([r["correct"] for r in rows])
    metrics["margin_lt_0.03"] = float(np.mean(margins < 0.03))          # nan (one candidate) counts as >= 0.03
    metrics["inv_n"] = float(np.mean([1 / r["n"] for r in records]))
    return stats, metrics, accuracy_by_margin(correct, margins)


def plot(groups, stats, metrics, heads, path):
    fig, axes = plt.subplots(2, 3, figsize=(19, 8.5), constrained_layout=True)
    x = np.arange(len(groups))
    width = 0.8 / heads
    for ax, stat in zip(axes.flat, STATS):
        for h in range(heads):
            ax.bar(x + (h - (heads - 1) / 2) * width, [stats[g][stat][h] for g in groups], width,
                   label=f"head {h}")
        if stat in ("parent", "source", "farthest"):
            ax.scatter(x, [metrics[g]["inv_n"] for g in groups], marker="_", s=300, color="black",
                       zorder=3, label="uniform (1/n)")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xticks(x, list(groups), rotation=35, ha="right", fontsize=8)
        ax.set_title(stat, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("What each head attends to in the final iteration, per group of graphs")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs", type=int, default=100, help="graphs per ER group")
    parser.add_argument("--large-n", type=int, default=48)
    parser.add_argument("--extra", type=int, default=40)
    parser.add_argument("--delta", type=float, default=0.1, help="minimum margin of the margin >= delta groups")
    parser.add_argument("--max-margin", type=float, default=0.02, help="margin bound of the small-margin groups")
    add_halting_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/attention_groups")
    add_model_argument(parser)
    args = parser.parse_args()

    model = load_model(args.model)
    groups = build_groups(args, np.random.default_rng(args.seed))
    out = output_dir(args.out, args.model)
    modes = halting_modes(args, model)
    for label, run_kwargs in modes:
        print(f"\n######## model {args.model}, {label}: {describe_halting(label, run_kwargs)}\n")
        report(model, args, groups, run_kwargs, mode_dir(out, label, modes))


def report(model, args, groups, run_kwargs, out):
    """Print the three tables and write the files for one halting mode into `out`."""
    stats, metrics, by_margin = {}, {}, {}
    for group, graphs in groups.items():
        stats[group], metrics[group], by_margin[group] = analyse(model, graphs, run_kwargs, args.batch_size)

    heads = model.config.num_heads
    width = max(len(g) for g in groups) + 2
    print("1. Final-iteration attention per head (mean over reachable non-source receivers)")
    for stat in STATS:
        print(f"-- {stat}")
        for group in groups:
            print(f"   {group:<{width}}" + "".join(f"  h{h} {stats[group][stat][h]:6.3f}" for h in range(heads))
                  + (f"   (1/n = {metrics[group]['inv_n']:.3f})" if stat in ("parent", "source", "farthest") else ""))
    print("\n2. Model metrics per group (margin_lt_0.03 = share of targets with margin < 0.03)")
    print(format_table(metrics, METRIC_COLUMNS + ("margin_lt_0.03",)))
    print("\n3. Accuracy by margin (count in brackets); vertices with one candidate parent left out")
    edges = [f"({lo:g}, {hi:g}]" for lo, hi in zip(MARGIN_BUCKETS, MARGIN_BUCKETS[1:])]
    print(" " * width + "".join(f"{e:>17}" for e in edges))
    for group, cells in by_margin.items():
        print(f"{group:<{width}}" + "".join(f"{a:9.3f} ({c:5d})" if c else f"{'-':>17}" for a, c in cells))

    out.mkdir(parents=True, exist_ok=True)
    plot(groups, stats, metrics, heads, out / "attention_groups.png")
    with (out / "head_stats.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "stat"] + [f"head{h}" for h in range(heads)])
        for group in groups:
            for stat in STATS:
                writer.writerow([group, stat] + [f"{v:.6g}" for v in stats[group][stat]])
    with (out / "metrics.csv").open("w", newline="") as handle:
        columns = METRIC_COLUMNS + ("margin_lt_0.03",)
        writer = csv.writer(handle)
        writer.writerow(("graph",) + columns + tuple(f"acc_margin_{e}" for e in edges))
        for group in groups:
            writer.writerow([group] + [metrics[group].get(c) for c in columns]
                            + [a for a, _ in by_margin[group]])
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
