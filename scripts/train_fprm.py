"""Train the graph FPRM on existing SSSP records (see docs/fprm.md)."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM, predecessor_loss  # noqa: E402
from sssp_model.path_metrics import PathCostMetrics, batch_path_metrics  # noqa: E402


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


# Evaluation without an iteration cap: the FPRM halting always ends a run, at the
# latest when the damped step size drops below 1e-3 (decay 0.99 every 5
# non-improving iterations: at most ~3,400 iterations). The cap is only a guard.
NO_CAP = 10_000
PAPER_FP_THRESH = 0.1   # FPRM paper (arXiv 2606.18206, App. D.3) and upstream configs


def default_device():
    """cuda if available, else Apple-silicon mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def iteration_cap(text):
    """argparse type: a positive int, or 'none' for no cap."""
    return None if text.lower() == "none" else int(text)


@torch.no_grad()
def evaluate(model, loader, device, max_steps=None, fp_thresh=None):
    """max_steps None: config.max_iter. fp_thresh None: the checkpoint's threshold."""
    model.eval()
    correct = total = exact = graphs = converged = steps = 0
    residual_sum = max_residual = 0.0
    paths = PathCostMetrics()
    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch, max_steps=max_steps, fp_thresh=fp_thresh)
        valid = batch["node_mask"] & batch["reachable"]
        prediction = output["logits"].argmax(dim=-1)
        matches = prediction == batch["pred"]
        costs, path_valid, path_targets = batch_path_metrics(batch, prediction)
        paths.update(costs, batch["dist"], path_targets, path_valid)
        correct += (matches & valid).sum().item()
        total += valid.sum().item()
        exact += (matches | ~valid).all(dim=1).sum().item()
        graphs += valid.shape[0]
        converged += output["converged"].sum().item()
        steps += output["steps"].sum().item()
        residual_sum += output["residual"].detach().cpu().double().sum().item()
        max_residual = max(max_residual, output["residual"].max().item())
    if graphs == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return dict(pred_acc=correct / total, graph_acc=exact / graphs,
                converged=converged / graphs, mean_steps=steps / graphs,
                mean_residual=residual_sum / graphs, max_residual=max_residual, **paths.summary())


def format_metrics(metrics):
    text = (f"pred_acc={metrics['pred_acc']:.3f} graph_acc={metrics['graph_acc']:.3f} "
            f"converged={metrics['converged']:.3f} mean_steps={metrics['mean_steps']:.1f} "
            f"mean_residual={metrics['mean_residual']:.3e} max_residual={metrics['max_residual']:.3e}")
    for key in ("valid_path_rate", "optimal_path_rate", "mean_path_excess", "mean_relative_path_excess",
                "mean_path_excess_nonoptimal", "max_path_excess"):
        if key in metrics:
            value = metrics[key]
            text += f" {key}={value:.4g}" if value is not None else f" {key}=n/a"
    return text


def validation_score(metrics):
    """Prefer complete trees, then predecessor accuracy; retain earlier exact ties."""
    return metrics["graph_acc"], metrics["pred_acc"]


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    process_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder containing train.pt and val.pt")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/fprm"), help="new, empty run folder")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--pair-dim", type=int, default=16)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=32)
    parser.add_argument("--n-backwards", type=int, default=4)
    parser.add_argument("--fp-thresh", type=float, default=1e-3)
    parser.add_argument("--eval-max-iter", type=int, default=None, help="optional larger evaluation budget")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--lr-factor", type=float, default=0.5, help="plateau learning-rate multiplier")
    parser.add_argument("--lr-patience", type=int, default=1, help="allowed epochs without improved val graph_acc")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--degree-normalize", action="store_true")
    parser.add_argument("--loss", choices=("stablemax", "softmax"), default="stablemax")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="resume an epoch checkpoint; restores saved training options")
    args = parser.parse_args()
    checkpoint = None
    if args.resume is not None:
        # Checkpoints contain optimiser state and argparse Paths; load trusted files only.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        runtime_options = {"data", "out", "epochs", "device", "eval_max_iter", "resume"}
        for key, value in checkpoint["args"].items():
            if key not in runtime_options:
                setattr(args, key, value)
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive")
    if args.eval_max_iter is not None and args.eval_max_iter < 1:
        parser.error("eval-max-iter must be positive")
    if args.lr_scheduler == "plateau" and (
        not 0 < args.lr_factor < 1 or args.lr_patience < 0 or not 0 < args.min_lr <= args.lr
    ):
        parser.error("require 0 < lr-factor < 1, lr-patience >= 0, and 0 < min-lr <= lr")
    if args.out.exists() and any(args.out.iterdir()):
        if args.resume is None or args.resume.resolve() != (args.out / "last.pt").resolve():
            parser.error(f"{args.out} is not empty; choose a new --out folder or resume its last.pt")
    if checkpoint is not None and args.epochs <= checkpoint["epoch"]:
        parser.error("--epochs must exceed the checkpoint epoch (it is the total target epoch count)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install a CUDA-enabled PyTorch build or use --device cpu")

    torch.manual_seed(args.seed)
    config = FPRMConfig(
        dim=args.dim, pair_dim=args.pair_dim, num_heads=args.num_heads,
        num_layers=args.num_layers, max_iter=args.max_iter,
        n_backwards=args.n_backwards, fp_thresh=args.fp_thresh,
    )
    if checkpoint is not None:
        config = FPRMConfig(**checkpoint["config"])
    model = GraphFPRM(config).to(args.device)
    # Upstream excludes the learned residual scales from weight decay.
    scales = [p for name, p in model.named_parameters() if "alpha" in name]
    weights = [p for name, p in model.named_parameters() if "alpha" not in name]
    optimizer = torch.optim.AdamW([
        {"params": weights, "weight_decay": 0.01},
        {"params": scales, "weight_decay": 0.0},
    ], lr=args.lr)
    scheduler = None
    if args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience,
            threshold=0.0, threshold_mode="abs", min_lr=args.min_lr,
        )
    start_epoch = 1
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            previous_budget = checkpoint["args"].get("eval_max_iter") or checkpoint["config"]["max_iter"]
            if previous_budget == (args.eval_max_iter or config.max_iter):
                scheduler.load_state_dict(checkpoint["scheduler"])
            else:
                print("Evaluation budget changed: resetting plateau history, keeping optimizer learning rate.", flush=True)
        start_epoch = checkpoint["epoch"] + 1
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    train = ShortestPathDataset(args.data / "train.pt")
    val = ShortestPathDataset(args.data / "val.pt")
    if len(train) == 0 or len(val) == 0:
        parser.error("train.pt and val.pt must contain at least one graph")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_padded)
    val_loader = DataLoader(val, batch_size=args.batch_size, collate_fn=collate_padded)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.json").write_text(json.dumps(
        {"args": vars(args), "config": asdict(config), "torch_version": torch.__version__},
        indent=2, default=str,
    ) + "\n")
    print(f"device={args.device} parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"checkpoint after each completed epoch: {(args.out / 'last.pt').resolve()}", flush=True)
    eval_limit = args.eval_max_iter or config.max_iter
    best_validation = None
    if checkpoint is not None:
        candidates = [checkpoint]
        source = args.resume.parent / "best.pt"
        recorded_best = checkpoint.get("best_validation")
        if recorded_best is not None and source.exists():
            earlier = torch.load(source, map_location="cpu", weights_only=False)
            if (earlier["epoch"] == recorded_best["epoch"]
                    and earlier.get("best_validation") == recorded_best
                    and earlier["config"] == checkpoint["config"]):
                candidates.append(earlier)
        # Re-evaluate available candidates under the current evaluation budget.
        # DataLoader iteration consumes RNG even without shuffle: preserve it so
        # resume reproduces uninterrupted training.
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            for candidate in sorted(candidates, key=lambda item: item["epoch"]):
                model.load_state_dict(candidate["model"])
                metrics = evaluate(model, val_loader, args.device, eval_limit)
                if best_validation is None or validation_score(metrics) > validation_score(best_validation):
                    best_validation = dict(epoch=candidate["epoch"], max_iter=eval_limit, **metrics)
                    save_checkpoint(dict(candidate, validation=metrics, best_validation=best_validation), args.out / "best.pt")
            model.load_state_dict(checkpoint["model"])
        print(f"resume best available epoch={best_validation['epoch']} val: {format_metrics(best_validation)}", flush=True)
    training_seconds = validation_seconds = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_started = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        model.train()
        loss_sum = updates = 0
        for batch in train_loader:
            batch = to_device(batch, args.device)
            for output in model.training_steps(batch):
                optimizer.zero_grad(set_to_none=True)
                loss = predecessor_loss(output["logits"], batch, output["active"],
                                        degree_normalize=args.degree_normalize, loss_type=args.loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += loss.item()
                updates += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        metrics = evaluate(model, val_loader, args.device, args.eval_max_iter)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_seconds = time.perf_counter() - validation_started
        training_seconds += train_seconds
        validation_seconds += val_seconds
        mean_loss = loss_sum / max(updates, 1)
        if scheduler is not None:
            scheduler.step(metrics["graph_acc"])
        next_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch={epoch} loss={mean_loss:.4f} val: {format_metrics(metrics)} "
              f"lr={epoch_lr:.3e} next_lr={next_lr:.3e} "
              f"train_seconds={train_seconds:.2f} val_seconds={val_seconds:.2f}", flush=True)
        improved = best_validation is None or validation_score(metrics) > validation_score(best_validation)
        if improved:
            best_validation = dict(epoch=epoch, max_iter=eval_limit, **metrics)
        checkpoint = dict(model=model.state_dict(), config=asdict(config),
                          optimizer=optimizer.state_dict(), epoch=epoch, args=vars(args),
                          rng_state=torch.get_rng_state(), validation=metrics,
                          best_validation=best_validation,
                          scheduler=scheduler.state_dict() if scheduler is not None else None)
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        if improved:
            save_checkpoint(checkpoint, args.out / "best.pt")
            print(f"best.pt updated: epoch={epoch}", flush=True)
        # Keep previous checkpoints intact if saving is interrupted.
        save_checkpoint(checkpoint, args.out / "last.pt")
        with (args.out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps({"epoch": epoch, "loss": mean_loss, "val": format_metrics(metrics),
                                  "val_metrics": metrics, "is_best": improved,
                                  "lr": epoch_lr, "next_lr": next_lr,
                                  "train_seconds": train_seconds, "val_seconds": val_seconds}) + "\n")

    # Evaluate held-out splits once, after training. They never select parameters.
    best = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    print(f"final evaluation: best.pt epoch={best['epoch']} max_iter={eval_limit}", flush=True)
    for split in ("test", "test_ood"):
        path = args.data / f"{split}.pt"
        if path.exists():
            loader = DataLoader(ShortestPathDataset(path), batch_size=args.batch_size, collate_fn=collate_padded)
            metrics = evaluate(model, loader, args.device, args.eval_max_iter)
            print(f"{split}: {format_metrics(metrics)}", flush=True)
            with (args.out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps({"epoch": best["epoch"], "checkpoint": "best.pt", "split": split,
                                      "metrics": format_metrics(metrics), "eval_metrics": metrics}) + "\n")
    print(f"checkpoint: {args.out / 'last.pt'}")
    print(f"best checkpoint: {args.out / 'best.pt'} (epoch {best['epoch']})")
    timing = {"start_epoch": start_epoch, "end_epoch": args.epochs,
              "training_seconds": training_seconds, "validation_seconds": validation_seconds,
              "total_seconds": time.perf_counter() - process_started}
    with (args.out / "timing.jsonl").open("a") as log:
        log.write(json.dumps(timing) + "\n")
    print(f"timing: train={training_seconds:.2f}s validation={validation_seconds:.2f}s "
          f"total={timing['total_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
