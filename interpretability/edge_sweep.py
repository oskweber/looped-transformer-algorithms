"""Vary one edge weight and watch the predicted parent; optionally change it only late.

Default: trap at vertex 2, whose true parent flips from 0 to 3 when w(0 -> 2)
exceeds 0.80. Left panel: the graph itself changes. Right panel: same change, but
re-injected only from iteration 8 on (tests for several fixed points).

    python -m interpretability.edge_sweep --graph trap8 --edge 0 2 --starts none 1 4 8
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.plots import edge_weight_sweep, load_model  # noqa: E402
from sssp_model.registry import add_model_argument  # noqa: E402
from sssp_data.probe_graphs import PROBE_GRAPHS, probe_graph  # noqa: E402


def start(text):
    return None if text.lower() == "none" else int(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", choices=PROBE_GRAPHS, default="trap5")
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--edge", type=int, nargs=2, default=(0, 2), metavar=("U", "V"))
    parser.add_argument("--range", type=float, nargs=3, default=(0.5, 1.0, 26),
                        metavar=("LOW", "HIGH", "COUNT"), help="weights to try (linspace)")
    parser.add_argument("--starts", type=start, nargs="+", default=[None, 8],
                        help="'none' = change the graph; t = re-inject from iteration t on")
    add_model_argument(parser)
    args = parser.parse_args()

    model = load_model(args.model)
    adj, weight = probe_graph(args.graph)
    low, high, count = args.range
    values = np.round(np.linspace(low, high, int(count)), 3)
    u, v = args.edge
    edge_weight_sweep(model, adj, weight, u, v, values, source=args.source,
                      starts=tuple(args.starts), title=f"{args.graph}: edge-weight sweep {u} → {v}")
    plt.show()


if __name__ == "__main__":
    main()