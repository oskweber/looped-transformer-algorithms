"""Near ties: does the predecessor head (or its softmax) fail, or the information in the states?

For every target v with a competing in-neighbour, p = true parent, r = strongest
competitor (smallest margin, see sssp_data.probe_graphs.parent_margins). Two runs of
the same graphs:

  learned   the model as trained
  oracle    the predecessor head's attention set to 1 on the true predecessor in every iteration,
            from iteration 1 (hook_pattern, analysis.oracle_predecessor)

Per iteration and margin bucket:
  att p / att r   the predecessor head's attention on p and on r (learned run)
  gap             median log(att p / att r) = logit gap of p over r (same softmax row)
  hard max        argmax of that head == p: what a hard max instead of the softmax would pick
  acc learned     decoder prediction == p, learned run
  acc oracle      decoder prediction == p, oracle run
Graphs that have halted keep their last state. By default the model runs its training budget;
--halting threshold for threshold halting, --halting both for both (one subfolder each); --model NAME
runs another model, and --head defaults to that model's predecessor head.

    python -m interpretability.near_ties
    python -m interpretability.near_ties --n 64 --graphs 50
    python -m interpretability.near_ties --n-range 8 16 --graphs 500   # in distribution
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.analysis import (add_halting_arguments, describe_halting, halting_modes,  # noqa: E402
                                       mode_dir, oracle_predecessor, pattern_hook,
                                       records_from, predecessor_heads, run)
from interpretability.plots import load_model  # noqa: E402
from sssp_model.registry import add_model_argument, output_dir  # noqa: E402
from sssp_data.dataset import collate_padded  # noqa: E402
from sssp_data.probe_graphs import er_records_spec, parent_margins  # noqa: E402

BUCKETS = (("< 0.01", 0, 0.01), ("0.01-0.03", 0.01, 0.03), ("0.03-0.1", 0.03, 0.1), (">= 0.1", 0.1, np.inf))
ITERATIONS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, "final")


def collect(model, specs, heads, batch_size, run_kwargs):
    """{head: rows} with one row per (target, iteration): margin bucket, attention of that
    head on p / r, hard max, decoder correct (learned, and with that head's oracle)."""
    rows = {head: [] for head in heads}
    for i in range(0, len(specs), batch_size):
        graphs = [(a, w, s) for a, w, s, _ in specs[i:i + batch_size]]
        records = records_from(graphs)
        batch, out, cache = run(model, records, names=[pattern_hook()], trace=True, **run_kwargs)
        logits = np.stack([t["logits"].numpy() for t in out["trace"]])            # (T, B, N, N)
        for head in heads:
            oracle = oracle_predecessor(head, collate_padded(records)["pred"])
            _, out_or, _ = run(model, records, fwd_hooks=oracle, trace=True, **run_kwargs)
            pattern = cache[pattern_hook()][:, :, head].numpy()                   # (T, B, N, N)
            logits_or = np.stack([t["logits"].numpy() for t in out_or["trace"]])
            for g, (adj, weight, source) in enumerate(graphs):
                margin, runner = parent_margins(adj, weight, source)
                pred = batch["pred"][g].numpy()
                last = (int(out["steps"][g]), int(out_or["steps"][g]))
                for v in np.flatnonzero(runner >= 0):
                    p, r = pred[v], runner[v]
                    bucket = next(name for name, lo, hi in BUCKETS if lo <= margin[v] < hi)
                    for it in ITERATIONS:
                        t = last[0] if it == "final" else min(it, last[0])
                        t_or = last[1] if it == "final" else min(it, last[1])
                        att = pattern[t - 1, g, v]
                        rows[head].append(dict(bucket=bucket, iteration=it, att_p=att[p], att_r=att[r],
                                               gap=np.log(att[p] + 1e-12) - np.log(att[r] + 1e-12),
                                               hard_max=att.argmax() == p,
                                               acc_learned=logits[t - 1, g, v].argmax() == p,
                                               acc_oracle=logits_or[t_or - 1, g, v].argmax() == p,
                                               chose_r=logits[t - 1, g, v].argmax() == r))
    return rows


def summarize(rows):
    table = []
    for name, *_ in BUCKETS:
        for it in ITERATIONS:
            sel = [r for r in rows if r["bucket"] == name and r["iteration"] == it]
            if not sel:
                continue
            col = lambda k: np.array([r[k] for r in sel], dtype=float)   # noqa: E731
            wrong = col("acc_learned") == 0
            table.append(dict(margin=name, iteration=it, targets=len(sel),
                              att_p=col("att_p").mean(), att_r=col("att_r").mean(),
                              gap=float(np.median(col("gap"))), hard_max=col("hard_max").mean(),
                              acc_learned=col("acc_learned").mean(), acc_oracle=col("acc_oracle").mean(),
                              errors_on_r=col("chose_r")[wrong].mean() if wrong.any() else np.nan))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--graphs", type=int, default=100)
    parser.add_argument("--n", type=int, default=48, help="vertices per graph")
    parser.add_argument("--n-range", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="n uniform in MIN..MAX instead of --n (in distribution: 8 16)")
    parser.add_argument("--head", type=int, nargs="+", default=None,
                        help="predecessor head(s) (default: every head with >= 0.5 attention on the true "
                             "predecessor, one table each; 3 for run4591)")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("outputs/near_ties"))
    add_halting_arguments(parser)
    args = parser.parse_args()

    model = load_model(args.model)
    n_min, n_max = args.n_range or (args.n, args.n)
    size = f"{n_min}" if n_min == n_max else f"{n_min}-{n_max}"
    specs = er_records_spec(args.graphs, n_min, n_max, np.random.default_rng(args.seed))
    heads = predecessor_heads(model, records_from([(a, w, s) for a, w, s, _ in specs[:50]]), "near_ties", args.head)
    out = output_dir(args.out, args.model)
    modes = halting_modes(args, model)
    for label, run_kwargs in modes:
        print(f"\n######## model {args.model}, {label}: {describe_halting(label, run_kwargs)}\n")
        rows = collect(model, specs, heads, args.batch_size, run_kwargs)
        for head in heads:
            # one predecessor head keeps the old file name; several get one file each
            suffix = "" if len(heads) == 1 else f"_head{head}"
            report(summarize(rows[head]), size, args, head, mode_dir(out, label, modes), suffix)


def report(table, size, args, head, out, suffix=""):
    """Print the per-bucket tables and write near_ties_n<size>.csv into `out`."""
    print(f"n = {size}, {args.graphs} graphs, head {head}, fp_thresh {args.fp_thresh}")
    header = (f"{'iter':>6} {'targets':>7} {'att p':>6} {'att r':>6} {'gap':>6} {'hard max':>9} "
              f"{'acc learned':>12} {'acc oracle':>11} {'err on r':>9}")
    for name, *_ in BUCKETS:
        print(f"\nmargin {name}\n{header}")
        for row in (r for r in table if r["margin"] == name):
            print(f"{row['iteration']!s:>6} {row['targets']:7d} {row['att_p']:6.3f} {row['att_r']:6.3f} "
                  f"{row['gap']:6.2f} {row['hard_max']:9.3f} {row['acc_learned']:12.3f} "
                  f"{row['acc_oracle']:11.3f} {row['errors_on_r']:9.2f}")

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"near_ties_n{size}{suffix}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
