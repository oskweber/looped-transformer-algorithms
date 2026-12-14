"""Final-target supervision. No Bellman-Ford or Dijkstra trace enters the loss."""

import torch
from torch.nn import functional as F


def stablemax(logits):
    """Stablemax probabilities over the last dimension, e.g. P(u is v's parent) from
    (B, N, N) logits: s(x) = x + 1 for x >= 0, else 1 / (1 - x), normalised.
    predecessor_loss computes the same in log space; this is for reading out the model."""
    scores = torch.where(logits >= 0, logits + 1, 1/(1-logits))
    return scores/scores.sum(dim=-1,keepdim=True)


def predecessor_loss(logits, batch, graph_mask=None, degree_normalize=False, loss_type="stablemax"):
    """Mean per-graph predecessor loss over reachable, non-padded vertices.

    stablemax follows upstream FPRM; softmax is available for comparison.
    Optional degree normalisation divides by incoming degree (clamped to one),
    then sums over vertices, as proposed in the project proposal.
    graph_mask selects graphs still active in a truncated training chunk.
    """
    valid = batch["node_mask"] & batch["reachable"] & (batch["pred"] >= 0)
    if graph_mask is not None:
        valid = valid & graph_mask[:, None]
    if not valid.any():
        # Padded candidate logits can be -inf; summing them would produce NaN.
        return logits.masked_fill(~torch.isfinite(logits), 0).sum() * 0
    scores, targets = logits[valid], batch["pred"][valid]
    if loss_type == "stablemax":
        # s(x) = x+1 for x>=0, else 1/(1-x). Work in log space and keep
        # both torch.where branches valid, including masked -inf candidates.
        scores = scores.to(torch.float64)
        log_s = torch.where(scores >= 0, scores.clamp_min(0).log1p(),
                            -(-scores).clamp_min(0).log1p())
        log_probs = log_s - log_s.logsumexp(dim=-1, keepdim=True)
        losses = -log_probs.gather(-1, targets[:, None]).squeeze(-1)
    elif loss_type == "softmax":
        losses = F.cross_entropy(scores, targets, reduction="none")
    else:
        raise ValueError("loss_type must be 'stablemax' or 'softmax'.")
    per_node = logits.new_zeros(valid.shape, dtype=losses.dtype)
    per_node[valid] = losses
    if degree_normalize:
        per_node = per_node / batch["adj"].sum(dim=1).clamp_min(1)
        per_graph = per_node.sum(dim=1)
    else:
        per_graph = per_node.sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return per_graph[valid.any(dim=1)].mean()
