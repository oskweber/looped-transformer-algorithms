"""Run the model on random graphs and save the node state of every vertex after every iteration.

    python -m probes.collect                     # 3000 graphs -> probes/data/activations.pt
    python -m probes.collect --graphs 500 --out probes/data/small.pt

Saved dict (V = number of real vertices over all graphs, T = iterations, D = node dim):
    states     (T, V, D) float32   states[t - 1] = node state after iteration t
    dist       (V,) float32        true distance from the source (inf if unreachable)
    hops       (V,) long           edges on the true shortest path (-1 if unreachable)
    reachable  (V,) bool
    is_source  (V,) bool
    bf_dist    (T, V) float32      bf_dist[t - 1] = shortest distance using at most t edges
                                   (Bellman-Ford after t steps; inf if no such path)
    graph      (V,) long           index of the vertex's graph, for splitting by graph
    correct    (V,) bool           final prediction (after T iterations) is the true parent
    config     dict                the arguments used
"""

import argparse
from pathlib import Path

import torch

from interpretability.plots import load_model
from sssp_model.registry import ANALYSIS_DEFAULT, add_model_argument, model_slug
from sssp_data.dataset import collate_padded, generate_examples


def data_path(model):
    """Default activations file of a model: probes/data/activations.pt for run4591 (as
    before --model existed), probes/data/activations_<model>.pt for the others."""
    if model_slug(model) == model_slug(ANALYSIS_DEFAULT):
        return Path("probes/data/activations.pt")
    return Path(f"probes/data/activations_{model_slug(model)}.pt")


def load_data(path, model):
    """Saved activations, checked to come from `model`. Files written before --model
    existed have no model entry; they come from run4591."""
    path = path or data_path(model)
    data = torch.load(path, weights_only=False)
    recorded = data.get("config", {}).get("model", ANALYSIS_DEFAULT)
    if model_slug(recorded) != model_slug(model):
        raise SystemExit(f"{path} holds activations of {recorded}, not {model}; "
                         f"run python -m probes.collect --model {model} first")
    return data


def collect(model, examples, iterations=16, batch_size=100):
    """Node states after each of the first `iterations` iterations, plus per-vertex labels."""
    parts = {key: [] for key in ("states", "dist", "hops", "reachable", "is_source", "bf_dist",
                                 "graph", "correct")}
    for start in range(0, len(examples), batch_size):
        records = examples[start:start + batch_size]
        batch = collate_padded(records)
        with torch.no_grad():
            out = model(batch, max_steps=iterations, early_stop=False, return_trace=True)
        mask = batch["node_mask"]                                    # (B, N)
        # (T, B, N, D) -> (T, V_batch, D), keeping only real vertices
        states = torch.stack([step["node_states"] for step in out["trace"]])
        parts["states"].append(states[:, mask])

        # bf_dist from the record itself: its trace has hop_depth + 1 rows (k = 0 .. hop_depth),
        # and after hop_depth steps Bellman-Ford has converged, so later steps repeat the last row.
        for r in records:
            k = torch.arange(1, iterations + 1).clamp(max=r["bf_dist"].shape[0] - 1)
            parts["bf_dist"].append(r["bf_dist"][k])                # (T, n)

        parts["dist"].append(batch["dist"][mask])
        parts["hops"].append(batch["hops"][mask])
        parts["reachable"].append(batch["reachable"][mask])
        is_source = torch.zeros_like(mask)
        is_source[torch.arange(len(records)), batch["source"]] = True
        parts["is_source"].append(is_source[mask])
        graph = torch.arange(start, start + len(records))[:, None].expand_as(mask)
        parts["graph"].append(graph[mask])
        correct = out["logits"].argmax(-1) == batch["pred"]
        parts["correct"].append(correct[mask])
        print(f"  {start + len(records)}/{len(examples)} graphs")

    data = {key: torch.cat(value, dim=1 if key in ("states", "bf_dist") else 0)
            for key, value in parts.items()}
    # Unreachable vertices have dist = inf; make bf_dist inf for them too.
    data["bf_dist"][:, ~data["reachable"]] = float("inf")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", type=int, default=3000)
    ap.add_argument("--n-min", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=16)
    ap.add_argument("--p", type=float, nargs="+", default=[0.1, 0.2, 0.3], help="ER edge probabilities")
    ap.add_argument("--iterations", type=int, default=None,
                    help="default: the model's training budget, config.max_iter (16 for run4591)")
    ap.add_argument("--seed", type=int, default=12345, help="different from the dataset seeds")
    ap.add_argument("--out", type=Path, default=None,
                    help="default probes/data/activations.pt (run4591) or activations_<model>.pt")
    add_model_argument(ap)
    args = ap.parse_args()
    args.out = args.out or data_path(args.model)

    model = load_model(args.model)
    args.iterations = args.iterations or model.config.max_iter
    print(f"generating {args.graphs} graphs, n in {args.n_min}..{args.n_max}, p in {args.p}")
    examples = generate_examples(args.graphs, args.n_min, args.n_max, args.p, seed=args.seed)
    data = collect(model, examples, args.iterations)
    data["config"] = vars(args) | {"out": str(args.out)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    T, V, D = data["states"].shape
    print(f"saved {V} vertices x {T} iterations x {D} dims to {args.out}"
          f"  ({data['reachable'].float().mean():.0%} reachable,"
          f" final prediction correct for {data['correct'][data['reachable'] & ~data['is_source']].float().mean():.1%}"
          f" of reachable non-source vertices)")


if __name__ == "__main__":
    main()
