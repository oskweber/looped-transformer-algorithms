"""Analyze predecessor failures and graph properties without updating weights."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_fprm import NO_CAP, PAPER_FP_THRESH, default_device, iteration_cap, to_device  # noqa: E402
from sssp_data import ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402
from sssp_model.diagnostics import diagnose_graph, summarize_diagnostics  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--split", choices=("val", "test", "test_ood"), default="val")
    parser.add_argument("--max-iter", type=iteration_cap, default=None,
                        help="iteration cap; 'none' = halting rule only (default)")
    parser.add_argument("--fp-thresh", type=float, default=PAPER_FP_THRESH,
                        help="residual threshold for halting (default 0.1, FPRM paper)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples", type=int, default=10, help="failed graphs to export with edges")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    if (args.max_iter is not None and args.max_iter < 1) or args.batch_size < 1 or args.examples < 0 \
            or args.fp_thresh <= 0:
        parser.error("max-iter, batch-size and fp-thresh must be positive; examples must be nonnegative")
    if args.out.exists():
        parser.error("--out already exists; choose a new results directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu or a CUDA-enabled environment")
    started = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GraphFPRM(FPRMConfig(**checkpoint["config"])).to(device).eval()
    model.load_state_dict(checkpoint["model"])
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
    report.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_epoch=checkpoint["epoch"],
                  data=str(args.data.resolve()), split=args.split, max_iter=args.max_iter,
                  fp_thresh=args.fp_thresh,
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
