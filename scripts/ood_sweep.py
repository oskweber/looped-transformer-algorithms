"""Compare checkpoints on fresh graphs of increasing size (size-generalisation sweep).

Every checkpoint is evaluated with the same fixed loop budget on --graphs fresh
directed ER graphs per size range (p in {0.1, 0.2, 0.3}) and, optionally, on a
dataset split. Checkpoints are ranked by mean graph accuracy over the ranges
above --train-n-max, i.e. sizes no model saw during training.

Example (all runs below checkpoints/, plus the published export):
    python scripts/ood_sweep.py models/size_variants/base/seed2/best.pt checkpoints/improved*/seed*/best.pt \\
        --test datasets/er_5000_eval1000_8-16_seed0/test.pt --out checkpoints/comparison/ood_sweep.json

best.pt, epoch_NNN.pt and exports hold evaluated weights under "model"; for
last.pt the EMA weights are used when present. Results are cached by checkpoint
path in --out, so an interrupted or extended sweep only evaluates new files.
Use fresh graphs (a --seed not used for selection) when choosing a model.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_model.evaluation import evaluate  # noqa: E402
from sssp_data import ShortestPathDataset, collate_padded, generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402
from sssp_model.monitor import parse_sizes  # noqa: E402

DEFAULT_SIZES = "20-24,25-32,33-40,41-48,49-56,57-64,65-80,81-100"
METRICS = ("graph_acc", "pred_acc", "optimal_path_rate", "valid_path_rate",
           "converged", "mean_steps", "mean_residual")


def load_weights(path):
    """Trusted checkpoint -> (model state, config, epoch); last.pt uses its EMA weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    use_ema = path.name == "last.pt" and checkpoint.get("ema") is not None
    return checkpoint["ema" if use_ema else "model"], checkpoint["config"], checkpoint.get("epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="trusted checkpoints or exports")
    parser.add_argument("--out", type=Path, required=True, help="JSON results file (also the cache)")
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help=f"node ranges (default {DEFAULT_SIZES})")
    parser.add_argument("--graphs", type=int, default=2000, help="graphs per size range")
    parser.add_argument("--seed", type=int, default=2026, help="graph generator seed")
    parser.add_argument("--train-n-max", type=int, default=24,
                        help="ranges starting above this size count towards the OOD mean")
    parser.add_argument("--test", type=Path, help="optional dataset split, e.g. .../test.pt")
    parser.add_argument("--max-iter", type=int, default=16, help="loop budget for every model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sizes = parse_sizes(args.sizes)
    ood_names = [f"n{low}-{high}" for low, high in sizes if low > args.train_n_max]
    if min(args.graphs, args.max_iter, args.batch_size) < 1 or not ood_names:
        parser.error("graphs, max-iter and batch-size must be positive and one range must exceed --train-n-max")
    if any(path.resolve() == args.out.resolve() for path in args.checkpoints):
        parser.error("--out must not overwrite a checkpoint")

    settings = dict(sizes=args.sizes, graphs=args.graphs, seed=args.seed, max_iter=args.max_iter,
                    train_n_max=args.train_n_max,
                    test=str(args.test) if args.test else None)
    results = {}
    if args.out.exists():
        saved = json.loads(args.out.read_text())
        if saved.get("settings") != settings:
            parser.error(f"{args.out} was written with other settings: {saved.get('settings')}")
        results = saved["results"]

    started = time.time()
    sets = {f"n{low}-{high}": generate_examples(args.graphs, low, high, [0.1, 0.2, 0.3], directed=True,
                                                 seed=args.seed + 1000 * low + high) for low, high in sizes}
    if args.test is not None:
        sets["test"] = ShortestPathDataset(args.test)
    print(f"{args.graphs} graphs x {len(sizes)} size ranges ready in {time.time() - started:.0f}s", flush=True)

    for path in args.checkpoints:
        key = str(path)
        if key not in results:
            state, config, epoch = load_weights(path)
            model = GraphFPRM(FPRMConfig(**config)).to(args.device)
            model.load_state_dict(state)
            model.eval()
            row = dict(epoch=epoch)
            with torch.no_grad():
                for name, records in sets.items():
                    loader = DataLoader(records, batch_size=args.batch_size, collate_fn=collate_padded)
                    metrics = evaluate(model, loader, args.device, args.max_iter)
                    row[name] = {metric: metrics[metric] for metric in METRICS}
            row["ood_mean"] = sum(row[name]["graph_acc"] for name in ood_names) / len(ood_names)
            results[key] = row
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(dict(settings=settings, results=results), indent=1) + "\n")
        print(f"{key}: ood_mean={results[key]['ood_mean']:.3f}", flush=True)

    columns = (["test"] if args.test is not None else []) + list(sets)[:len(sizes)]
    print(f"\ngraph accuracy at {args.max_iter} iterations; ood_mean over {', '.join(ood_names)}")
    print(f"{'checkpoint':58} {'epoch':>5} " + " ".join(f"{name:>7}" for name in columns) + "  ood_mean")
    for key, row in sorted(results.items(), key=lambda item: -item[1]["ood_mean"]):
        if Path(key) in args.checkpoints:
            print(f"{key[-58:]:58} {str(row['epoch']):>5} "
                  + " ".join(f"{row[name]['graph_acc']:7.3f}" for name in columns) + f"  {row['ood_mean']:.3f}")


if __name__ == "__main__":
    main()
