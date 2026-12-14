"""Attention maps of every head at the first, middle and last iteration, for a set of graphs.

Graph set (source 0 everywhere):
    line8, line32, line64     path graphs; 8 is inside the training range (8-16 vertices)
    parallel3, parallel8      two strands to a target, strand B 0.05 longer (8 / 18 vertices)
    near_tie                  in-distribution graph, vertex 6 has two paths 0.006 apart
    trap8                     hand-made traps, see sssp_data/probe_graphs.py
    er12, er48                random ER graphs, p = 0.2: in distribution / 3x larger

Halting: by default exactly the model's training budget (or --budget T), as in
training. --halting threshold runs until residual < --fp-thresh (default 0.1 as in the
FPRM paper, or damped step size < 1e-3; --max-steps is an optional cap) and gives the
old output of this script; --halting both makes both, one subfolder each (budget<T>/,
threshold/); --hard-cut 16 a fixed budget of 16; --model NAME another model (default run4591); --fp-thresh 1e-3 runs
closer to the actual fixed point (the threshold used in training). "Last" is the iteration where the graph halted.

For each graph one figure (rows: first / middle / last iteration; columns: prediction,
then one attention map per head) and one row in metrics.csv:
    accuracy   predicted predecessor == true predecessor (reachable non-source vertices)
    path_*     error of the path rebuilt from the predicted pointers: cost - dist(v)
    step_*     dist(u_hat) + w(u_hat -> v) - dist(v) for the predicted predecessor u_hat
    *_invalid  share of targets where that path / edge does not exist

    python -m interpretability.attention_maps
    python -m interpretability.attention_maps --graphs line32 er48 --hard-cut 16
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.analysis import (METRIC_COLUMNS, add_halting_arguments, describe_halting,  # noqa: E402
                                       format_table, halting_modes, mode_dir, pattern_hook,
                                       records_from, run, summarize, vertex_metrics)
from interpretability.plots import ROOT, load_model, plot_attention_rows, stablemax  # noqa: E402
from sssp_model.registry import add_model_argument, output_dir  # noqa: E402
from sssp_data.graphs import sample_er_graph  # noqa: E402
from sssp_data.probe_graphs import line_graph, near_tie_graph, parallel_graph, probe_graph  # noqa: E402


def er(n, seed, p=0.2):
    return sample_er_graph(n, p, np.random.default_rng(seed))


GRAPHS = {
    "line8": lambda: line_graph(8),
    "line32": lambda: line_graph(32),
    "line64": lambda: line_graph(64),
    "parallel3": lambda: parallel_graph(3),
    "parallel8": lambda: parallel_graph(8),
    "near_tie": near_tie_graph,
    "trap8": lambda: probe_graph("trap8"),
    "er12": lambda: er(12, seed=1),
    "er48": lambda: er(48, seed=1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs", nargs="+", choices=GRAPHS, default=list(GRAPHS))
    add_halting_arguments(parser)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/attention_maps")
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--show", action="store_true", help="also open the figures")
    add_model_argument(parser)
    args = parser.parse_args()

    model = load_model(args.model)
    out = output_dir(args.out, args.model)
    modes = halting_modes(args, model)
    for label, halting in modes:
        print(f"\n######## model {args.model}, {label}: {describe_halting(label, halting)}\n")
        report(model, args, halting, mode_dir(out, label, modes))
    if args.show:
        plt.show()


def report(model, args, halting, out):
    """Figures and metrics.csv for one halting mode, written into `out`."""
    layer = model.config.num_layers - 1
    limit = halting["max_steps"]
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.graphs:
        adj, weight = GRAPHS[name]()
        batch, output, cache = run(model, records_from([(adj, weight)]), **halting,
                                   names=[pattern_hook(layer)], trace=True)
        steps = int(output["steps"][0])
        patterns = cache[pattern_hook(layer)][:steps, 0]                       # (steps, h, N, N)
        probs = stablemax(torch.stack([s["logits"][0] for s in output["trace"][:steps]]))
        shown = sorted({1, (steps + 1) // 2, steps})
        status = "converged" if bool(output["converged"][0]) else f"stopped at the cap ({limit})"
        fig = plot_attention_rows(patterns, probs, weight, adj, 0, shown,
                                  title=f"{name}: n = {adj.shape[0]}, {steps} iterations, {status}")
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        if not args.show:
            plt.close(fig)
        results[name] = summarize([vertex_metrics(batch, output)],
                                  output["steps"].tolist(), output["converged"].tolist())
        results[name].update(n=adj.shape[0], residual=float(output["residual"][0]))

    print(format_table(results, METRIC_COLUMNS + ("residual",)))
    with (out / "metrics.csv").open("w", newline="") as handle:
        columns = ("graph", "n") + METRIC_COLUMNS + ("residual",)
        writer = csv.writer(handle)
        writer.writerow(columns)
        for name, metrics in results.items():
            writer.writerow([name] + [metrics[c] for c in columns[1:]])
    print(f"\nFigures and metrics.csv in {out}")


if __name__ == "__main__":
    main()
