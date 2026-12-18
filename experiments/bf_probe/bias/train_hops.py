"""Copy of the repo's scripts/train_fprm.py for the 'hop budget' variant (bf_probe/bias).

Changes, all active with --fresh-train:
  * fresh graphs each epoch come from bigvar.py (n up to --train-n-max, e.g. 200; per-graph weight distribution),
  * batches hold graphs of similar hop depth (pools of 256 sorted by hop depth, then batches shuffled),
  * every batch runs exactly max(hop depth in the batch) loop iterations, in training and in validation
    (--max-iter / --iter-jitter / --eval-max-iter are ignored for the loop length).
"""

import argparse
import copy
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

REPO = Path("C:/Users/oskwe/Desktop/Looped Transformers")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from bigvar import generate_bigvar  # noqa: E402
from sssp_data import RandomShortestPathDataset, ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM, predecessor_loss  # noqa: E402
from sssp_model.path_metrics import PathCostMetrics, batch_path_metrics  # noqa: E402
from sssp_model.monitor import StepLogger, make_probe_sets, parse_sizes, run_probe  # noqa: E402


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, max_steps=None):
    model.eval()
    correct = total = exact = graphs = converged = steps = 0
    residual_sum = max_residual = 0.0
    paths = PathCostMetrics()
    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch, max_steps=hop_budget(batch))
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
        residual_sum += output["residual"].double().sum().item()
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


def warmup_cosine(total_steps, warmup_steps, min_ratio):
    """LR multiplier: linear warmup to 1, then cosine decay to min_ratio at total_steps."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


@torch.no_grad()
def update_ema(ema, model, decay):
    for averaged, current in zip(ema.parameters(), model.parameters()):
        averaged.lerp_(current, 1 - decay)
    for averaged, current in zip(ema.buffers(), model.buffers()):
        averaged.copy_(current)


def training_data(args, train, epoch):
    """The fixed train.pt, or fresh reproducible graphs for this epoch (--fresh-train)."""
    if not args.fresh_train:
        return train
    # Distinct, reproducible graphs per (seed, epoch); unaffected by resume.
    return generate_bigvar(args.graphs_per_epoch, args.train_n_min, args.train_n_max,
                           seed=args.seed * 1_000_003 + epoch)


def depth_batches(records, batch_size, seed, pool=256):
    """Lists of indices: shuffle, sort each pool of `pool` graphs by (hop depth, n), cut into batches, shuffle them."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    batches = []
    for start in range(0, len(idx), pool):
        chunk = sorted(idx[start:start + pool], key=lambda i: (records[i]["hop_depth"], records[i]["n"]))
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def hop_budget(batch):
    return max(int(batch["hop_depth"].max()), 1)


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
    parser.add_argument("--lr-scheduler", choices=("none", "plateau", "cosine"), default="none",
                        help="cosine: linear warmup then cosine decay to min-lr, stepped once per batch")
    parser.add_argument("--warmup-frac", type=float, default=0.1, help="cosine warmup share of all batches")
    parser.add_argument("--schedule-epochs", type=int, default=None,
                        help="cosine horizon in epochs (default --epochs); fixed at the first run, kept on resume")
    parser.add_argument("--restart-lr", type=float, default=None,
                        help="cosine + --resume only: warm restart with a new warmup (--warmup-frac) and cosine "
                             "decay from this peak to min-lr until --schedule-epochs (default --epochs); "
                             "kept on later resumes")
    parser.add_argument("--lr-factor", type=float, default=0.5, help="plateau learning-rate multiplier")
    parser.add_argument("--lr-patience", type=int, default=1, help="allowed epochs without improved val graph_acc")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--ema", type=float, default=0.0,
                        help="EMA decay of the weights per optimizer update (e.g. 0.999); 0 disables. "
                             "Validation, best.pt and final evaluation use the EMA weights")
    parser.add_argument("--iter-jitter", type=int, default=0,
                        help="train each batch with a loop length drawn from max-iter +/- this value")
    parser.add_argument("--fresh-train", action="store_true",
                        help="generate new training graphs every epoch instead of reusing train.pt")
    parser.add_argument("--graphs-per-epoch", type=int, default=None, help="--fresh-train only; default len(train.pt)")
    parser.add_argument("--train-n-min", type=int, default=None, help="--fresh-train only; default from config.json")
    parser.add_argument("--train-n-max", type=int, default=None, help="--fresh-train only; default from config.json")
    parser.add_argument("--degree-normalize", action="store_true")
    parser.add_argument("--loss", choices=("stablemax", "softmax"), default="stablemax")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="resume an epoch checkpoint; restores saved training options")
    parser.add_argument("--save-every", type=int, default=0,
                        help="also keep epoch_NNN.pt every N epochs (evaluated/EMA weights under 'model', "
                             "like best.pt); 0 disables")
    monitor = parser.add_argument_group("live monitoring (scripts/dashboard.py)")
    monitor.add_argument("--log-every", type=int, default=20,
                         help="write a steps.jsonl row every N optimizer updates; 0 disables")
    monitor.add_argument("--probe-every", type=int, default=1,
                         help="per-iteration probe every N epochs into probe.jsonl; 0 disables")
    monitor.add_argument("--probe-sizes", default=None,
                         help="comma-separated node ranges, e.g. 8-16,20-24,28-32,40-48 "
                              "(default: validation range plus 20-24,28-32,40-48)")
    monitor.add_argument("--probe-graphs", type=int, default=64, help="graphs per probe size range")
    monitor.add_argument("--probe-max-iter", type=int, default=None,
                         help="probe loop length (default: twice the evaluation budget)")
    args = parser.parse_args()
    checkpoint = None
    if args.resume is not None:
        # Checkpoints contain optimiser state and argparse Paths; load trusted files only.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        runtime_options = {"data", "out", "epochs", "device", "eval_max_iter", "resume", "log_every",
                           "probe_every", "probe_sizes", "probe_graphs", "probe_max_iter", "save_every"}
        requested_restart, requested_horizon = args.restart_lr, args.schedule_epochs
        for key, value in checkpoint["args"].items():
            if key not in runtime_options:
                setattr(args, key, value)
        if requested_restart is not None and requested_restart != checkpoint["args"].get("restart_lr"):
            # A new warm restart from this checkpoint replaces any earlier one.
            args.restart_lr, args.restart_epoch = requested_restart, None
            args.restart_until = requested_horizon  # optional --schedule-epochs: restart horizon
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive")
    if args.eval_max_iter is not None and args.eval_max_iter < 1:
        parser.error("eval-max-iter must be positive")
    if args.lr_scheduler == "plateau" and (
        not 0 < args.lr_factor < 1 or args.lr_patience < 0 or not 0 < args.min_lr <= args.lr
    ):
        parser.error("require 0 < lr-factor < 1, lr-patience >= 0, and 0 < min-lr <= lr")
    if args.lr_scheduler == "cosine" and (not 0 <= args.warmup_frac < 1 or not 0 < args.min_lr <= args.lr):
        parser.error("require 0 <= warmup-frac < 1 and 0 < min-lr <= lr")
    if args.schedule_epochs is None:
        args.schedule_epochs = args.epochs
    if args.restart_lr is not None:
        if checkpoint is None or args.lr_scheduler != "cosine" or not 0 < args.min_lr <= args.restart_lr:
            parser.error("--restart-lr requires --resume, --lr-scheduler cosine and 0 < min-lr <= restart-lr")
        if getattr(args, "restart_epoch", None) is None:  # first restart; later resumes keep its span
            args.restart_epoch = checkpoint["epoch"]
            args.restart_until = getattr(args, "restart_until", None) or args.epochs
            if args.restart_until <= args.restart_epoch:
                parser.error("restart horizon (--schedule-epochs or --epochs) must exceed the checkpoint epoch")
    if args.schedule_epochs < 1:
        parser.error("schedule-epochs must be positive")
    if min(args.log_every, args.probe_every, args.save_every) < 0 or args.probe_graphs < 1:
        parser.error("require log-every >= 0, probe-every >= 0, save-every >= 0 and probe-graphs >= 1")
    if args.probe_max_iter is not None and args.probe_max_iter < 1:
        parser.error("probe-max-iter must be positive")
    if not 0 <= args.ema < 1:
        parser.error("ema must lie in [0, 1)")
    if not 0 <= args.iter_jitter < args.max_iter:
        parser.error("require 0 <= iter-jitter < max-iter")
    if args.out.exists() and any(args.out.iterdir()):
        if args.resume is None or args.resume.resolve() != (args.out / "last.pt").resolve():
            parser.error(f"{args.out} is not empty; choose a new --out folder or resume its last.pt")
    if checkpoint is not None and args.epochs <= checkpoint["epoch"]:
        parser.error("--epochs must exceed the checkpoint epoch (it is the total target epoch count)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install a CUDA-enabled PyTorch build or use --device cpu")

    train = ShortestPathDataset(args.data / "train.pt")
    val = ShortestPathDataset(args.data / "val.pt")
    if len(train) == 0 or len(val) == 0:
        parser.error("train.pt and val.pt must contain at least one graph")
    if args.fresh_train:
        config_path = args.data / "config.json"
        data_config = json.loads(config_path.read_text()) if config_path.exists() else {}
        sizes = [record["n"] for record in train.records]
        args.graphs_per_epoch = args.graphs_per_epoch or len(train)
        args.train_n_min = args.train_n_min or data_config.get("n_min", min(sizes))
        args.train_n_max = args.train_n_max or data_config.get("n_max", max(sizes))
        args.train_p = data_config.get("p", [0.1, 0.2, 0.3])

        if args.graphs_per_epoch < 1 or not 1 <= args.train_n_min <= args.train_n_max:
            parser.error("require graphs-per-epoch >= 1 and 1 <= train-n-min <= train-n-max")
    batches_per_epoch = math.ceil((args.graphs_per_epoch if args.fresh_train else len(train)) / args.batch_size)
    val_loader = DataLoader(val, batch_size=args.batch_size, collate_fn=collate_padded)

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
    elif args.lr_scheduler == "cosine":
        total_steps = args.schedule_epochs * batches_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(
            total_steps, round(args.warmup_frac * total_steps), args.min_lr / args.lr))
    ema = copy.deepcopy(model).eval() if args.ema > 0 else None
    start_epoch = 1
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if ema is not None:
            ema.load_state_dict(checkpoint.get("ema", checkpoint["model"]))
        if args.restart_lr is not None:
            # Warm restart: fresh warmup + cosine from restart_lr over the epochs after restart_epoch.
            saved_lrs = [group["lr"] for group in optimizer.param_groups]
            for group in optimizer.param_groups:
                group["initial_lr"] = args.restart_lr
            total_steps = (args.restart_until - args.restart_epoch) * batches_per_epoch
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(
                total_steps, round(args.warmup_frac * total_steps), args.min_lr / args.restart_lr))
            if checkpoint["epoch"] > args.restart_epoch and checkpoint.get("scheduler") is not None:
                scheduler.load_state_dict(checkpoint["scheduler"])
                for group, lr in zip(optimizer.param_groups, saved_lrs):
                    group["lr"] = lr  # mid-restart resume: keep the saved schedule position
            else:
                print(f"warm restart: lr {args.restart_lr:g} -> {args.min_lr:g} over epochs "
                      f"{args.restart_epoch + 1}-{args.restart_until}", flush=True)
        elif args.lr_scheduler == "cosine" and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        elif scheduler is not None and checkpoint.get("scheduler") is not None:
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
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.json").write_text(json.dumps(
        {"args": vars(args), "config": asdict(config), "torch_version": torch.__version__},
        indent=2, default=str,
    ) + "\n")
    print(f"device={args.device} parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"checkpoint after each completed epoch: {(args.out / 'last.pt').resolve()}", flush=True)
    eval_limit = args.eval_max_iter or config.max_iter
    step_logger = probe_sets = None
    if args.log_every:
        step_logger = StepLogger(args.out / "steps.jsonl", args.log_every, batches_per_epoch, args.device)
    if args.probe_every:
        config_path = args.data / "config.json"
        data_config = json.loads(config_path.read_text()) if config_path.exists() else {}
        val_sizes = [record["n"] for record in val.records]
        sizes = args.probe_sizes or f"{min(val_sizes)}-{max(val_sizes)},20-24,28-32,40-48"
        try:
            sizes = parse_sizes(sizes)
        except ValueError as error:
            parser.error(f"--probe-sizes: {error}")
        probe_sets = make_probe_sets(sizes, args.probe_graphs, data_config.get("p", [0.1, 0.2, 0.3]),
                                     directed=not data_config.get("undirected", False))
        probe_limit = args.probe_max_iter or 2 * eval_limit
        print(f"probe: {', '.join(probe_sets)} x {args.probe_graphs} graphs, {probe_limit} iterations "
              f"-> {args.out / 'probe.jsonl'}", flush=True)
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
                weights = candidate.get("ema") or candidate["model"]
                model.load_state_dict(weights)
                metrics = evaluate(model, val_loader, args.device, eval_limit)
                if best_validation is None or validation_score(metrics) > validation_score(best_validation):
                    best_validation = dict(epoch=candidate["epoch"], max_iter=eval_limit, **metrics)
                    save_checkpoint(dict(candidate, model=weights, validation=metrics,
                                         best_validation=best_validation), args.out / "best.pt")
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
        epoch_records = training_data(args, train, epoch)
        train_loader = DataLoader(epoch_records, collate_fn=collate_padded,
                                  batch_sampler=depth_batches(epoch_records, args.batch_size,
                                                              args.seed * 1_000_003 + epoch))
        for batch_index, batch in enumerate(train_loader, start=1):
            batch = to_device(batch, args.device)
            loop_length = hop_budget(batch)
            for chunk, output in enumerate(model.training_steps(batch, max_iter=loop_length)):
                optimizer.zero_grad(set_to_none=True)
                loss = predecessor_loss(output["logits"], batch, output["active"],
                                        degree_normalize=args.degree_normalize, loss_type=args.loss)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if ema is not None:
                    update_ema(ema, model, args.ema)
                loss_sum += loss.item()
                updates += 1
                if step_logger is not None:
                    step_logger.update(loss.item(), grad_norm.item(), chunk)
            if step_logger is not None:
                step_logger.end_batch(epoch, batch_index, batch["source"].shape[0],
                                      (epoch - 1) * batches_per_epoch + batch_index,
                                      optimizer.param_groups[0]["lr"])
            if args.lr_scheduler == "cosine":
                scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        evaluated = ema if ema is not None else model
        metrics = evaluate(evaluated, val_loader, args.device, args.eval_max_iter)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_seconds = time.perf_counter() - validation_started
        training_seconds += train_seconds
        validation_seconds += val_seconds
        mean_loss = loss_sum / max(updates, 1)
        if args.lr_scheduler == "plateau":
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
        if ema is not None:
            checkpoint["ema"] = ema.state_dict()
        if improved:
            # best.pt's "model" holds the evaluated (EMA) weights for evaluate/export scripts.
            save_checkpoint(dict(checkpoint, model=evaluated.state_dict()), args.out / "best.pt")
            print(f"best.pt updated: epoch={epoch}", flush=True)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(dict(checkpoint, model=evaluated.state_dict()), args.out / f"epoch_{epoch:03d}.pt")
        # Keep previous checkpoints intact if saving is interrupted.
        save_checkpoint(checkpoint, args.out / "last.pt")
        with (args.out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps({"epoch": epoch, "loss": mean_loss, "val": format_metrics(metrics),
                                  "val_metrics": metrics, "is_best": improved,
                                  "lr": epoch_lr, "next_lr": next_lr,
                                  "train_seconds": train_seconds, "val_seconds": val_seconds}) + "\n")
        if probe_sets is not None and (epoch % args.probe_every == 0 or epoch == args.epochs):
            run_probe(evaluated, probe_sets, args.device, probe_limit, epoch, args.out / "probe.jsonl",
                      train_iters=config.max_iter)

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
