"""Analyze predecessor failures and graph properties without updating weights.

--halting budget (default for now, the behaviour before the merge): exactly --max-iter
iterations (default 16) with the checkpoint's own threshold, as in training.
--halting threshold (as in the FPRM paper): run until residual < --fp-thresh (default
0.1), --max-iter an optional cap.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model.evaluation import NO_CAP, PAPER_FP_THRESH, default_device, iteration_cap, to_device  # noqa: E402
from sssp_model.registry import load_checkpoint, model_path  # noqa: E402
from sssp_model.diagnostics import diagnose_graph, summarize_diagnostics  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="model name (e.g. run4591) or trusted best.pt / last.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--split", choices=("val", "test", "test_ood"), default="val")
    parser.add_argument("--halting", choices=("threshold", "budget"), default="budget",
                        help="budget (default for now): fixed --max-iter as in training; "
                             "threshold: halt at residual < --fp-thresh (FPRM paper)")
    parser.add_argument("--max-iter", type=iteration_cap, default=None,
                        help="threshold: iteration cap, 'none' = no cap (default); budget: iterations (default 16)")
    parser.add_argument("--fp-thresh", type=float, default=None,
                        help="residual threshold (default: 0.1 for threshold, the checkpoint's for budget)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples", type=int, default=10, help="failed graphs to export with edges")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    if args.halting == "budget":
        args.max_iter = args.max_iter or 16
    elif args.fp_thresh is None:
        args.fp_thresh = PAPER_FP_THRESH
    if (args.max_iter is not None and args.max_iter < 1) or args.batch_size < 1 or args.examples < 0 \
            or (args.fp_thresh is not None and args.fp_thresh <= 0):
        parser.error("max-iter, batch-size and fp-thresh must be positive; examples must be nonnegative")
    if args.out.exists():
        parser.error("--out already exists; choose a new results directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu or a CUDA-enabled environment")
    started = time.perf_counter()
    model, checkpoint = load_checkpoint(args.checkpoint, device, full_checkpoint=True)
    if args.fp_thresh is None:                           # budget mode: the checkpoint's threshold
        args.fp_thresh = model.config.fp_thresh
    dataset = ShortestPathDataset(args.data / f"{args.split}.pt")
    if not len(dataset):
        parser.error("dataset must contain at least one graph")
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_padded)
    rows = []
    with torch.no_grad():
        for batch in loader:
            output = model(to_device(batch, device), max_steps=args.max_iter or NO_CAP,
                           fp_thresh=args.fp_thresh)
            predictions = output["logits"].argmax(-1).cpu()
            residuals, steps = output["residual"].cpu(), output["steps"].cpu()
            converged = output["converged"].cpu()
            offset = len(rows)
            for i, prediction in enumerate(predictions):
                row = diagnose_graph(dataset[offset + i], prediction, offset + i)
                row.update(residual=float(residuals[i]), steps=int(steps[i]), converged=bool(converged[i]))
                rows.append(row)
    report = summarize_diagnostics(rows)
    report.update(checkpoint=str(model_path(args.checkpoint).resolve()), checkpoint_epoch=checkpoint["epoch"],
                  data=str(args.data.resolve()), split=args.split, max_iter=args.max_iter,
                  halting=args.halting, fp_thresh=args.fp_thresh,
                  config=checkpoint["config"], seconds=time.perf_counter() - started)
    examples = []
    for row in (row for row in rows if not row["correct"]):
        if len(examples) >= args.examples:
            break
        record = dataset[row["index"]]
        edges = [[u, v, float(record["weight"][u, v])] for u, v in record["adj"].nonzero().tolist()]
        examples.append(dict(row, edges=edges))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "graphs.jsonl").open("w") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "failed_examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")

    print(f"checkpoint={args.checkpoint} split={args.split} max_iter={args.max_iter or 'none'} "
          f"fp_thresh={args.fp_thresh}", flush=True)
    print(json.dumps(report["overall"], indent=2))
    def number(value):
        return f"{value:.4g}" if value is not None else "n/a"

    for feature, buckets in report["by_graph_feature"].items():
        print(f"\nBy {feature}: value graphs failed graph_acc mean_excess mean_relative_excess")
        for value, metrics in buckets.items():
            print(f"{value:>10} {metrics['graphs']:6d} {metrics['failed_graphs']:6d} {metrics['graph_acc']:.4f} "
                  f"{number(metrics['mean_path_excess'])} {number(metrics['mean_relative_path_excess'])}")
    for feature, buckets in report["by_target_feature"].items():
        print(f"\nBy target {feature}: value targets pred_acc optimal_path_acc mean_excess mean_relative_excess")
        for value, metrics in buckets.items():
            print(f"{value:>10} {metrics['targets']:7d} {metrics['pred_acc']:.4f} {metrics['optimal_path_acc']:.4f} "
                  f"{number(metrics['mean_path_excess'])} {number(metrics['mean_relative_path_excess'])}")
    print(f"\nResults: {args.out.resolve()} seconds={report['seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
