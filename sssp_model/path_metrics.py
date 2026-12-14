"""Weighted costs of paths reconstructed from predicted predecessor pointers."""

import torch


def predicted_path_costs(batch, prediction):
    """Return (costs, valid) for every padded target, on the batch device.

    Only chains of actual edges reaching the source are valid. Cycles and chains
    into padding remain invalid. The source has its zero-length path, irrespective
    of its predicted pointer (source-pointer accuracy is measured separately).
    """
    node_mask = batch["node_mask"]
    _, n = prediction.shape
    # float64 for exact sums; MPS has no float64, so path costs fall back to float32 there.
    cost_dtype = torch.float32 if prediction.device.type == "mps" else torch.float64
    in_range = (prediction >= 0) & (prediction < n)
    parent = prediction.clamp(0, n - 1)
    incoming = batch["adj"].transpose(1, 2).gather(2, parent.unsqueeze(-1)).squeeze(-1)
    edge_cost = batch["weight"].to(cost_dtype).transpose(1, 2).gather(2, parent.unsqueeze(-1)).squeeze(-1)
    source = torch.arange(n, device=prediction.device)[None] == batch["source"][:, None]
    valid = source & node_mask
    costs = torch.zeros_like(batch["weight"][:, 0], dtype=cost_dtype)
    for _ in range(n - 1):
        next_valid = node_mask & in_range & incoming & valid.gather(1, parent)
        next_costs = edge_cost + costs.gather(1, parent)
        valid = source | next_valid
        costs = torch.where(source, 0.0, torch.where(next_valid, next_costs, 0.0))
    return costs, valid


class PathCostMetrics:
    """Target-weighted excess costs; exclude source and unreachable targets.

    Cost means/quantiles condition on valid paths. Relative excess additionally
    requires a positive reference distance. Undefined summaries are None.
    """

    def __init__(self):
        self.targets = 0
        self.excess = []
        self.relative = []
        self.nonoptimal_excess = []
        self.nonoptimal_relative = []

    def update(self, costs, reference, eligible, valid):
        self.targets += int(eligible.sum().item())
        selected = eligible & valid
        costs = costs[selected].detach().cpu().double()           # collect on the CPU (works for mps)
        reference = reference[selected].detach().cpu().double()
        gap = (costs - reference).clamp_min(0)
        # Stored distances are float32; do not count rounding as an error.
        gap = torch.where(torch.isclose(costs, reference, rtol=1e-5, atol=1e-5), 0.0, gap)
        self.excess.extend(gap.detach().cpu().tolist())
        self.nonoptimal_excess.extend(gap[gap > 0].detach().cpu().tolist())
        positive = reference > 0
        relative = gap[positive] / reference[positive]
        self.relative.extend(relative.detach().cpu().tolist())
        self.nonoptimal_relative.extend(relative[relative > 0].detach().cpu().tolist())

    def summary(self):
        def mean(values):
            return sum(values) / len(values) if values else None

        return dict(path_targets=self.targets, valid_paths=len(self.excess),
                    invalid_paths=self.targets - len(self.excess),
                    valid_path_rate=len(self.excess) / self.targets if self.targets else None,
                    optimal_path_rate=(len(self.excess) - len(self.nonoptimal_excess)) / self.targets if self.targets else None,
                    mean_path_excess=mean(self.excess),
                    p95_path_excess=float(torch.tensor(self.excess, dtype=torch.float64).quantile(0.95)) if self.excess else None,
                    max_path_excess=max(self.excess) if self.excess else None,
                    mean_relative_path_excess=mean(self.relative), relative_paths=len(self.relative),
                    zero_distance_valid_paths=len(self.excess) - len(self.relative),
                    nonoptimal_paths=len(self.nonoptimal_excess),
                    mean_path_excess_nonoptimal=mean(self.nonoptimal_excess),
                    mean_relative_path_excess_nonoptimal=mean(self.nonoptimal_relative))


def batch_path_metrics(batch, prediction):
    costs, valid = predicted_path_costs(batch, prediction)
    n = prediction.shape[1]
    non_source = torch.arange(n, device=prediction.device)[None] != batch["source"][:, None]
    eligible = batch["node_mask"] & batch["reachable"] & non_source
    return costs, valid, eligible
