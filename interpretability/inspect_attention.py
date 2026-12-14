"""Attention per head and iteration on one probe graph, next to the prediction.

    python -m interpretability.inspect_attention --graph trap8 --iterations 1 2 16
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.plots import inspect_graph, load_model  # noqa: E402
from sssp_model.registry import add_model_argument  # noqa: E402
from sssp_data.probe_graphs import PROBE_GRAPHS, probe_graph  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", choices=PROBE_GRAPHS, default="trap5")
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--iterations", type=int, nargs="+", default=None,
                        help="1-based iterations to show in detail (default: first and last)")
    add_model_argument(parser)
    args = parser.parse_args()

    model = load_model(args.model)      # shows the last layer's attention
    adj, weight = probe_graph(args.graph)
    iterations = (1, None) if args.iterations is None else args.iterations
    inspect_graph(model, adj, weight, source=args.source, iterations=iterations, label=args.graph)
    plt.show()


if __name__ == "__main__":
    main()