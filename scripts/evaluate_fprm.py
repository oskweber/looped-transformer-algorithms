"""Evaluate a saved model with the FPRM halting rule, optionally under several iteration caps.

Default: no cap, halting at residual < 0.1 (the FPRM paper's threshold). Pass
--max-iters 8 16 32 64 to compare budgets, --fp-thresh 1e-3 for the training threshold.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_fprm import (NO_CAP, PAPER_FP_THRESH, default_device, evaluate,  # noqa: E402
                               format_metrics, iteration_cap)
from sssp_data import ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted best.pt or last.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test", "test_ood"), default="val")
    parser.add_argument("--max-iters", type=iteration_cap, nargs="+", default=[None],
                        help="iteration caps to compare; 'none' = halting rule only (default)")
    parser.add_argument("--fp-thresh", type=float, default=PAPER_FP_THRESH,
                        help="residual threshold for halting (default 0.1, FPRM paper)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", type=Path, help="optional new JSON results file")
    args = parser.parse_args()
    if args.batch_size < 1 or any(cap is not None and cap < 1 for cap in args.max_iters) or args.fp_thresh <= 0:
        parser.error("batch-size and iteration budgets must be positive")
    if args.out is not None:
        if args.out.resolve() == args.checkpoint.resolve():
            parser.error("--out must not overwrite the checkpoint")
        if args.out.exists():
            parser.error("--out already exists; choose a new results file")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use a CUDA-enabled environment or --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable; use --device cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GraphFPRM(FPRMConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    loader = DataLoader(ShortestPathDataset(args.data / f"{args.split}.pt"),
                        batch_size=args.batch_size, collate_fn=collate_padded)
    print(f"checkpoint={args.checkpoint} epoch={checkpoint['epoch']} "
          f"trained_max_iter={model.config.max_iter} trained_fp_thresh={model.config.fp_thresh} "
          f"eval_fp_thresh={args.fp_thresh}", flush=True)
    rows = []
    for limit in args.max_iters:
        synchronize(device)
        started = time.perf_counter()
        metrics = evaluate(model, loader, device, NO_CAP if limit is None else limit, args.fp_thresh)
        synchronize(device)
        seconds = time.perf_counter() - started
        row = dict(max_iter=limit, fp_thresh=args.fp_thresh, seconds=seconds, **metrics)
        rows.append(row)
        print(f"split={args.split} max_iter={limit if limit is not None else 'none'} "
              f"{format_metrics(metrics)} seconds={seconds:.2f}", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as output:
            json.dump(dict(checkpoint=str(args.checkpoint.resolve()), epoch=checkpoint["epoch"],
                           split=args.split, config=checkpoint["config"], results=rows), output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
