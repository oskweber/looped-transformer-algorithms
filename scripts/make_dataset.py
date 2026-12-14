"""Generate train/val/test (+ out-of-distribution test) shortest-path datasets.

Example:
    python scripts/make_dataset.py --num 10000 --out datasets/er_8-32
writes datasets/er_8-32/{train,val,test,test_ood}.pt and config.json.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import generate_examples  # noqa: E402
from sssp_data.dataset import FAMILY_NAMES  # noqa: E402
from sssp_data.graphs import parse_families  # noqa: E402


def summarize(name, records):
    n = np.array([r["n"] for r in records])
    reach = np.array([r["reachable"].float().mean().item() for r in records])
    h = Counter(r["hop_depth"] for r in records)
    families = Counter(FAMILY_NAMES[r.get("family", 0)] for r in records)
    print(f"[{name}] {len(records)} graphs | n in [{n.min()}, {n.max()}] | "
          f"mean fraction reachable {reach.mean():.3f} | all reachable {np.mean(reach == 1):.3f} | "
          f"families {dict(families)}")
    print(f"    hop depth histogram: {dict(sorted(h.items()))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("datasets/default"))
    ap.add_argument("--num", type=int, default=10000, help="number of training graphs")
    ap.add_argument("--num-eval", type=int, default=None, help="graphs per val/test/ood split (default num // 10)")
    ap.add_argument("--n-min", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--ood-n-min", type=int, default=48)
    ap.add_argument("--ood-n-max", type=int, default=64)
    ap.add_argument("--p", type=float, nargs="+", default=[0.1, 0.2, 0.3], help="ER edge probabilities")
    ap.add_argument("--undirected", action="store_true", help="generate undirected graphs (default: directed)")
    ap.add_argument("--family", default="er",
                    help="graph family or mixture, e.g. er or er:0.5,deep_chain:0.5 (one family drawn per graph)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        family = parse_families(args.family)
    except ValueError as error:
        ap.error(str(error))
    num_eval = args.num_eval if args.num_eval is not None else max(1, args.num // 10)
    directed = not args.undirected
    seeds = np.random.SeedSequence(args.seed).spawn(4)
    splits = {
        "train": (args.num, args.n_min, args.n_max, seeds[0]),
        "val": (num_eval, args.n_min, args.n_max, seeds[1]),
        "test": (num_eval, args.n_min, args.n_max, seeds[2]),
        "test_ood": (num_eval, args.ood_n_min, args.ood_n_max, seeds[3]),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    for name, (num, n_min, n_max, seed) in splits.items():
        records = generate_examples(num, n_min, n_max, args.p, directed=directed, seed=seed, family=family)
        torch.save(records, args.out / f"{name}.pt")
        summarize(name, records)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["num_eval"] = num_eval
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
