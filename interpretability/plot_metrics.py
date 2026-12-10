"""Plot one or more metrics.csv files (attention_maps.py, attention_groups.py) side by side.

Each CSV becomes one bar per graph, so runs can be compared, e.g. the converged run
against the 16-iteration cut. One panel per metric; every panel has its own axis.

    python -m interpretability.plot_metrics \
        converged=outputs/attention_maps/metrics.csv \
        "16 iterations"=outputs/attention_maps_16steps/metrics.csv \
        --out outputs/attention_maps/metrics.png
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also works as a plain script
from interpretability.plots import ROOT  # noqa: E402

PANELS = (("accuracy", "predecessor accuracy", (0, 1.02)),
          ("path_mae", "path error MAE (cost - dist)", None),
          ("path_mse", "path error MSE", None),
          ("mean_steps", "iterations run", None))


def read(path):
    with open(path, newline="") as handle:
        return {row["graph"]: row for row in csv.DictReader(handle)}


def labelled(text):
    label, sep, path = text.partition("=")
    return (label, Path(path)) if sep else (Path(text).parent.name, Path(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csvs", type=labelled, nargs="+", metavar="LABEL=PATH",
                        help="metrics.csv files; the label defaults to the folder name")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/attention_maps/metrics.png")
    args = parser.parse_args()

    runs = {label: read(path) for label, path in args.csvs}
    graphs = list(dict.fromkeys(g for rows in runs.values() for g in rows))   # first-seen order
    x = np.arange(len(graphs))
    width = 0.8 / len(runs)

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(max(8, 0.9 * len(graphs) + 3), 2.6 * len(PANELS)),
                             sharex=True, constrained_layout=True)
    for ax, (key, title, limits) in zip(axes, PANELS):
        for k, (label, rows) in enumerate(runs.items()):
            values = [float(rows[g][key]) if g in rows else np.nan for g in graphs]
            bars = ax.bar(x + (k - (len(runs) - 1) / 2) * width, values, width * 0.92, label=label)
            if key == "accuracy":                     # label only the bars below 1
                for bar, value in zip(bars, values):
                    if value < 0.9995:
                        ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value),
                                    ha="center", va="bottom", fontsize=7, color="0.2")
        ax.set_title(title, loc="left", fontsize=10)
        if limits:
            ax.set_ylim(*limits)
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, ncol=len(runs), loc="lower left")
    axes[-1].set_xticks(x, graphs, rotation=30, ha="right")
    n = {g: next((rows[g].get("n") for rows in runs.values() if g in rows), None) for g in graphs}
    if all(n.values()):                                   # attention_maps.py CSVs carry n
        axes[-1].set_xticklabels([f"{g}\n(n={n[g]})" for g in graphs], rotation=0, fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"Figure: {args.out}")


if __name__ == "__main__":
    main()
