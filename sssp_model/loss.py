"""Final-target supervision. No Bellman-Ford or Dijkstra trace enters the loss."""

import torch
from torch.nn import functional as F


def close_call_weights(batch, strength, scale=0.05):
    """Per-vertex loss weights 1 + strength * exp(-margin / scale).

    margin[v] is the gap between the shortest and second-shortest candidate
    dist[u] + w(u, v) over in-neighbours u, so vertices whose predecessor is a
    close call weigh up to (1 + strength) times more. Uses only the final
    shortest-path distances, never an algorithm trace.
    """
    adj, n = batch["adj"], batch["adj"].shape[-1]
    if n < 2:
        return torch.ones(batch["node_mask"].shape, dtype=torch.float64, device=adj.device)
    big = torch.finfo(torch.float64).max / 4
    dist = batch["dist"].to(torch.float64)
    dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, big))
    candidates = torch.where(adj, dist[:, :, None] + batch["weight"].to(torch.float64),
                             torch.full_like(adj, big, dtype=torch.float64))  # [b, u, v]
    best_two = candidates.topk(2, dim=1, largest=False).values
    margin = (best_two[:, 1] - best_two[:, 0]).clamp(max=100 * scale)
    return 1 + strength * torch.exp(-margin / scale)


def predecessor_loss(logits, batch, graph_mask=None, degree_normalize=False, loss_type="stablemax",
                     node_weight=None):
    """Mean per-graph predecessor loss over reachable, non-padded vertices.

    stablemax follows upstream FPRM; softmax is available for comparison.
    Optional degree normalisation divides by incoming degree (clamped to one),
    then sums over vertices, as proposed in the project proposal.
    graph_mask selects graphs still active in a truncated training chunk.
    node_weight (B, N), e.g. from close_call_weights, turns the per-graph mean
    into a weighted mean (or scales each term of the degree-normalised sum).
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
    weight = valid.to(losses.dtype)
    if node_weight is not None:
        weight = weight * node_weight.to(losses.dtype)
        per_node = per_node * weight
    if degree_normalize:
        per_node = per_node / batch["adj"].sum(dim=1).clamp_min(1)
        per_graph = per_node.sum(dim=1)
    else:
        per_graph = per_node.sum(dim=1) / weight.sum(dim=1).clamp_min(1e-12)
    return per_graph[valid.any(dim=1)].mean()
