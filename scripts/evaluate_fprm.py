"""Evaluate a saved model under one of two halting modes.

--halting budget (default for now; the behaviour before the merge): run each of
    --max-iters iterations (default 8 16 32 64) with the checkpoint's own threshold (1e-3
    for all published models, which practically never stops a run early), i.e. a fixed
    budget, as in training, model selection and the OOD sweeps.
--halting threshold (as in the FPRM paper): run until residual < --fp-thresh (default
    0.1). --max-iters are optional caps; default none. This is how FPRM is meant to run,
    but our models are not contractions yet (docs/integration.md, "Halting").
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
from sssp_model.evaluation import (NO_CAP, PAPER_FP_THRESH, default_device, evaluate,  # noqa: E402
                                   format_metrics, iteration_cap, synchronize)
from sssp_model.registry import load_checkpoint, model_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="model name (e.g. run4591) or trusted best.pt / last.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test", "test_ood"), default="val")
    parser.add_argument("--halting", choices=("threshold", "budget"), default="budget",
                        help="budget (default for now): fixed --max-iters as in training; "
                             "threshold: halt at residual < --fp-thresh (FPRM paper)")
    parser.add_argument("--max-iters", type=iteration_cap, nargs="+", default=None,
                        help="threshold: iteration caps, 'none' = no cap (default); "
                             "budget: the budgets to compare (default 8 16 32 64)")
    parser.add_argument("--fp-thresh", type=float, default=None,
                        help="residual threshold (default: 0.1 for threshold, the checkpoint's for budget)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", type=Path, help="optional new JSON results file")
    args = parser.parse_args()
    if args.max_iters is None:
        args.max_iters = [None] if args.halting == "threshold" else [8, 16, 32, 64]
    if args.halting == "budget" and None in args.max_iters:
        parser.error("--halting budget needs a number of iterations for every --max-iters entry")
    if args.fp_thresh is None and args.halting == "threshold":
        args.fp_thresh = PAPER_FP_THRESH
    if args.batch_size < 1 or any(cap is not None and cap < 1 for cap in args.max_iters) or (args.fp_thresh is not None and args.fp_thresh <= 0):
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
    model, checkpoint = load_checkpoint(args.checkpoint, device, full_checkpoint=True)
    if args.fp_thresh is None:                           # budget mode: the checkpoint's threshold
        args.fp_thresh = model.config.fp_thresh
    loader = DataLoader(ShortestPathDataset(args.data / f"{args.split}.pt"),
                        batch_size=args.batch_size, collate_fn=collate_padded)
    print(f"checkpoint={args.checkpoint} epoch={checkpoint['epoch']} "
          f"trained_max_iter={model.config.max_iter} trained_fp_thresh={model.config.fp_thresh} "
          f"halting={args.halting} eval_fp_thresh={args.fp_thresh}", flush=True)
    rows = []
    for limit in args.max_iters:
        synchronize(device)
        started = time.perf_counter()
        metrics = evaluate(model, loader, device, NO_CAP if limit is None else limit, args.fp_thresh)
        synchronize(device)
        seconds = time.perf_counter() - started
        row = dict(halting=args.halting, max_iter=limit, fp_thresh=args.fp_thresh, seconds=seconds, **metrics)
        rows.append(row)
        print(f"split={args.split} max_iter={limit if limit is not None else 'none'} "
              f"{format_metrics(metrics)} seconds={seconds:.2f}", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as output:
            json.dump(dict(checkpoint=str(model_path(args.checkpoint).resolve()), epoch=checkpoint["epoch"],
                           split=args.split, config=checkpoint["config"], results=rows), output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
