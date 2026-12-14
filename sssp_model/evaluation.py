"""Evaluation helpers shared by training, the evaluation scripts and the analyses.

Moved unchanged from scripts/train_fprm.py (which still re-exports them) and
scripts/evaluate_fprm.py, so that library code no longer lives in a script.

Halting (see docs/integration.md): a run stops at residual < fp_thresh, when the
damped step size drops below 1e-3, or after max_steps iterations. Every model was
trained with fp_thresh 1e-3, which almost never triggers within the training budget,
so in practice training and model selection use a fixed number of iterations.
PAPER_FP_THRESH with max_steps=NO_CAP is threshold halting as in the FPRM paper.
"""

import torch

from .path_metrics import PathCostMetrics, batch_path_metrics

# Evaluation without an iteration cap: the FPRM halting always ends a run, at the
# latest when the damped step size drops below 1e-3 (decay 0.99 every 5
# non-improving iterations: at most ~3,400 iterations). The cap is only a guard.
NO_CAP = 10_000
PAPER_FP_THRESH = 0.1   # FPRM paper (arXiv 2606.18206, App. D.3) and upstream configs


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def default_device():
    """cuda if available, else Apple-silicon mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device):
    """Wait for queued GPU work, so timings are correct (no-op on the CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def iteration_cap(text):
    """argparse type: a positive int, or 'none' for no cap."""
    return None if text.lower() == "none" else int(text)


@torch.no_grad()
def evaluate(model, loader, device, max_steps=None, fp_thresh=None):
    """Accuracy, convergence and path-cost metrics over a DataLoader.

    max_steps None: config.max_iter. fp_thresh None: the checkpoint's threshold.
    pred_acc counts every reachable vertex, the source included (its target is
    itself); interpretability.analysis.vertex_metrics leaves the source out.
    """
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
