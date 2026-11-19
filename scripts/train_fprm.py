"""Train the graph FPRM on existing SSSP records (see docs/fprm.md)."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import ShortestPathDataset, collate_padded  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM, predecessor_loss  # noqa: E402


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, max_steps=None):
    model.eval()
    correct = total = exact = graphs = converged = steps = 0
    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch, max_steps=max_steps)
        valid = batch["node_mask"] & batch["reachable"]
        matches = output["logits"].argmax(dim=-1) == batch["pred"]
        correct += (matches & valid).sum().item()
        total += valid.sum().item()
        exact += (matches | ~valid).all(dim=1).sum().item()
        graphs += valid.shape[0]
        converged += output["converged"].sum().item()
        steps += output["steps"].sum().item()
    return (f"pred_acc={correct / max(total, 1):.3f} "
            f"graph_acc={exact / max(graphs, 1):.3f} "
            f"converged={converged / max(graphs, 1):.3f} "
            f"mean_steps={steps / max(graphs, 1):.1f}")


def main():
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
    start_epoch = 1
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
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
    for epoch in range(start_epoch, args.epochs + 1):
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
        metrics = evaluate(model, val_loader, args.device, args.eval_max_iter)
        mean_loss = loss_sum / max(updates, 1)
        print(f"epoch={epoch} loss={mean_loss:.4f} val: {metrics}", flush=True)
        checkpoint = dict(model=model.state_dict(), config=asdict(config),
                          optimizer=optimizer.state_dict(), epoch=epoch, args=vars(args),
                          rng_state=torch.get_rng_state())
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        # Keep the previous checkpoint intact if saving is interrupted.
        temporary = args.out / "last.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.out / "last.pt")
        with (args.out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps({"epoch": epoch, "loss": mean_loss, "val": metrics}) + "\n")

    # Evaluate held-out splits once, after training. They never select parameters.
    for split in ("test", "test_ood"):
        path = args.data / f"{split}.pt"
        if path.exists():
            loader = DataLoader(ShortestPathDataset(path), batch_size=args.batch_size, collate_fn=collate_padded)
            metrics = evaluate(model, loader, args.device, args.eval_max_iter)
            print(f"{split}: {metrics}", flush=True)
            with (args.out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps({"epoch": args.epochs, "split": split, "metrics": metrics}) + "\n")
    print(f"checkpoint: {args.out / 'last.pt'}")


if __name__ == "__main__":
    main()
