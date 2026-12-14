"""PyTorch datasets and a padding collate function for variable-size graphs."""

import numpy as np
import torch
from torch.utils.data import Dataset

from .graphs import GRAPH_FAMILIES

FAMILY_NAMES = tuple(GRAPH_FAMILIES)      # record["family"] is an index into this tuple
from .labels import make_example

IGNORE_INDEX = -100  # used as `pred` target for padded vertices (default ignore_index of F.cross_entropy)


def sample_example(rng, n_min, n_max, ps, directed=True, family="er"):
    """Sample one graph (n ~ U{n_min..n_max}, p ~ U(ps), source ~ U{0..n-1}) and label it.

    family: a name from GRAPH_FAMILIES, or a mixture {name: share} (shares sum to 1);
    one family is drawn per graph. A single family draws nothing extra, so ER graphs are
    the same as before. Families that fix their own source return it with the graph.
    """
    if isinstance(family, dict):
        names = list(family)
        family = names[0] if len(names) == 1 else str(rng.choice(names, p=[family[k] for k in names]))
    n = int(rng.integers(n_min, n_max + 1))
    p = float(rng.choice(ps))
    graph = GRAPH_FAMILIES[family](n, p, rng, directed=directed)
    if len(graph) == 3:
        adj, weight, s = graph
    else:
        adj, weight = graph
        s = int(rng.integers(n))
    record = make_example(adj, weight, s, p=p, directed=directed)
    record["family"] = FAMILY_NAMES.index(family)
    return record


def generate_examples(num, n_min, n_max, ps, directed=True, seed=0, family="er"):
    rng = np.random.default_rng(seed)
    return [sample_example(rng, n_min, n_max, ps, directed, family) for _ in range(num)]


class ShortestPathDataset(Dataset):
    """Fixed dataset: a list of records, or a path to a `.pt` file written by scripts/make_dataset.py."""

    def __init__(self, records):
        if not isinstance(records, list):
            records = torch.load(records, weights_only=False)
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


class RandomShortestPathDataset(Dataset):
    """On-the-fly dataset: example `idx` is generated from seed (seed, idx), so it is reproducible
    without storing anything. Use a large `length` to get (practically) fresh graphs every epoch."""

    def __init__(self, length, n_min, n_max, ps, directed=True, seed=0, family="er"):
        self.length = length
        self.kwargs = dict(n_min=n_min, n_max=n_max, ps=ps, directed=directed, family=family)
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, idx])
        return sample_example(rng, **self.kwargs)


def collate_padded(batch):
    """Pad a list of records to the largest n (and longest Bellman-Ford trace) in the batch.

    Returns a dict with
        node_mask      (B, N) bool, True for real vertices
        adj            (B, N, N) bool      weight (B, N, N) float
        source         (B,) long           n, hop_depth (B,) long
        family         (B,) long, index into FAMILY_NAMES (0 = er for records without one)
        pred           (B, N) long, IGNORE_INDEX on padded vertices
        dist           (B, N) float, inf if unreachable, 0 on padding
        reachable      (B, N) bool, False on padding
        hops, dijkstra_order (B, N) long, -1 on padding
        bf_dist        (B, K, N) float, K = max(hop_depth) + 1; shorter traces repeat their final
                       (converged) row, padded vertices are 0
        bf_pred        (B, K, N) long, same padding rule, IGNORE_INDEX on padded vertices
    """
    B = len(batch)
    N = max(r["n"] for r in batch)
    K = max(r["bf_dist"].shape[0] for r in batch)

    out = {
        "node_mask": torch.zeros(B, N, dtype=torch.bool),
        "adj": torch.zeros(B, N, N, dtype=torch.bool),
        "weight": torch.zeros(B, N, N),
        "source": torch.tensor([r["source"] for r in batch]),
        "n": torch.tensor([r["n"] for r in batch]),
        "hop_depth": torch.tensor([r["hop_depth"] for r in batch]),
        "family": torch.tensor([r.get("family", 0) for r in batch]),
        "pred": torch.full((B, N), IGNORE_INDEX, dtype=torch.long),
        "dist": torch.zeros(B, N),
        "reachable": torch.zeros(B, N, dtype=torch.bool),
        "hops": torch.full((B, N), -1, dtype=torch.long),
        "dijkstra_order": torch.full((B, N), -1, dtype=torch.long),
        "bf_dist": torch.zeros(B, K, N),
        "bf_pred": torch.full((B, K, N), IGNORE_INDEX, dtype=torch.long),
    }
    for b, r in enumerate(batch):
        n, k = r["n"], r["bf_dist"].shape[0]
        out["node_mask"][b, :n] = True
        out["adj"][b, :n, :n] = r["adj"]
        out["weight"][b, :n, :n] = r["weight"]
        for key in ("pred", "dist", "reachable", "hops", "dijkstra_order"):
            out[key][b, :n] = r[key]
        out["bf_dist"][b, :k, :n] = r["bf_dist"]
        out["bf_dist"][b, k:, :n] = r["bf_dist"][-1]
        out["bf_pred"][b, :k, :n] = r["bf_pred"]
        out["bf_pred"][b, k:, :n] = r["bf_pred"][-1]
    return out
