"""Train the graph FPRM on existing SSSP records (see docs/fprm.md)."""

import argparse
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
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive")
    if args.eval_max_iter is not None and args.eval_max_iter < 1:
        parser.error("eval-max-iter must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; choose a new --out folder")

    torch.manual_seed(args.seed)
    config = FPRMConfig(
        dim=args.dim, pair_dim=args.pair_dim, num_heads=args.num_heads,
        num_layers=args.num_layers, max_iter=args.max_iter,
        n_backwards=args.n_backwards, fp_thresh=args.fp_thresh,
    )
    model = GraphFPRM(config).to(args.device)
    # Upstream excludes the learned residual scales from weight decay.
    scales = [p for name, p in model.named_parameters() if "alpha" in name]
    weights = [p for name, p in model.named_parameters() if "alpha" not in name]
    optimizer = torch.optim.AdamW([
        {"params": weights, "weight_decay": 0.01},
        {"params": scales, "weight_decay": 0.0},
    ], lr=args.lr)
    train = ShortestPathDataset(args.data / "train.pt")
    val = ShortestPathDataset(args.data / "val.pt")
    if len(train) == 0 or len(val) == 0:
        parser.error("train.pt and val.pt must contain at least one graph")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_padded)
    val_loader = DataLoader(val, batch_size=args.batch_size, collate_fn=collate_padded)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device={args.device} parameters={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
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
        print(f"epoch={epoch} loss={loss_sum / max(updates, 1):.4f} val: {metrics}")
        checkpoint = dict(model=model.state_dict(), config=asdict(config),
                          optimizer=optimizer.state_dict(), epoch=epoch, args=vars(args))
        torch.save(checkpoint, args.out / "last.pt")

    # Evaluate held-out splits once, after training. They never select parameters.
    for split in ("test", "test_ood"):
        path = args.data / f"{split}.pt"
        if path.exists():
            loader = DataLoader(ShortestPathDataset(path), batch_size=args.batch_size, collate_fn=collate_padded)
            print(f"{split}: {evaluate(model, loader, args.device, args.eval_max_iter)}")
    print(f"checkpoint: {args.out / 'last.pt'}")


if __name__ == "__main__":
    main()
