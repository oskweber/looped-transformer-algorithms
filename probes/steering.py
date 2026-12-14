"""Is the probes' distance direction causal? Steer one vertex's node state along it.

    python -m probes.steering                                  # vertex 6 of cost_gap_graph(7, 1), from iteration 4
    python -m probes.steering --vertex 10 --start 4 --shifts -0.3 0.3
    python -m probes.steering --save probes/results

From iteration `start` on, every iteration's end state of `vertex` (hook_state_x) gets
    x += shift * w_t / |w_t|^2
where w_t is the 'dist' probe of iteration t (the iteration-16 probe after 16). This moves
the probe's reading of that vertex by exactly `shift` and leaves every direction orthogonal
to w_t alone. Negative shift = "you are closer to the source".

Control: a random direction with the same norm as the largest shift, so any effect of the
probe direction can be compared with the effect of an equally large nudge.

Default graph: cost_gap_graph(7, 1) from sssp_data/probe_graphs.py, where the model wrongly
picks path B (end vertex 11's parent 10) over path A (parent 6, the true one). Needs
probes/data/activations.pt (python -m probes.collect).

Result for the defaults: the steered vertex's reading moves as intended, but the end vertex's
reading and parent probabilities do not change, for any start iteration 1-4 and shifts up
to -10, no more than for a random direction of the same size.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from interpretability.patching import batch_for, parent_probs
from interpretability.plots import load_model
from probes.collect import load_data
from sssp_model.registry import add_model_argument, output_dir
from probes.linear import fit_all, predict
from sssp_data.probe_graphs import cost_gap_graph


def steer(model, batch, vertex, start, directions, iterations=32):
    """Run with x[:, vertex] += directions[t - 1] at every iteration t >= start.
    directions: (iterations, D) tensor (rows before start are ignored)."""
    def fn(x, hook):
        t = hook.iteration + 1
        if t < start:
            return None
        x = x.clone()
        x[:, vertex] += directions[t - 1].to(x.dtype)
        return x

    with torch.no_grad(), model.hooks([("hook_state_x", fn)]):
        return model(batch, max_steps=iterations, early_stop=False, return_trace=True)


def readings(out, probes, vertex):
    """The 'dist' probe's reading of vertex after each iteration."""
    return np.array([predict(step["node_states"][0, vertex], probes[min(t, len(probes)) - 1]["w"],
                             probes[min(t, len(probes)) - 1]["b"]).item()
                     for t, step in enumerate(out["trace"], 1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="default: the --model's file from probes.collect")
    add_model_argument(ap)
    ap.add_argument("--L", type=int, default=7)
    ap.add_argument("--c", type=float, default=1.0, help="path B costs 0.1 (L + c); model fails for c < ~5.2 at L=7")
    ap.add_argument("--vertex", type=int, default=None, help="vertex to steer (default: last vertex of path A)")
    ap.add_argument("--start", type=int, default=4, help="first iteration to steer (counted from 1)")
    ap.add_argument("--shifts", type=float, nargs="+", default=[-0.6, -0.3, -0.15, 0.3],
                    help="change in the probe's distance reading")
    ap.add_argument("--iterations", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0, help="for the random control direction")
    ap.add_argument("--save", type=Path, help="directory to save the plot as PNG instead of showing it")
    args = ap.parse_args()

    L = args.L
    n = 2 * L - 2
    end, a_last, b_last = n - 1, L - 1, n - 2
    vertex = a_last if args.vertex is None else args.vertex

    probes = fit_all(load_data(args.data, args.model), ["dist"])["dist"]
    model = load_model(args.model)
    if args.save:
        args.save = output_dir(args.save, args.model)
    batch = batch_for(*cost_gap_graph(L, args.c))

    W = torch.stack([probes[min(t, len(probes)) - 1]["w"] for t in range(1, args.iterations + 1)]).float()
    unit_shift = W / (W ** 2).sum(1, keepdim=True)          # moving x by this changes the reading by +1
    runs = {f"shift {s:+g}": steer(model, batch, vertex, args.start, s * unit_shift, args.iterations)
            for s in [0.0] + args.shifts}
    big = max(args.shifts, key=abs)
    rand = torch.randn(W.shape, generator=torch.Generator().manual_seed(args.seed))
    rand = rand / rand.norm(dim=1, keepdim=True) * (big * unit_shift).norm(dim=1, keepdim=True)
    runs[f"random, size of {big:+g}"] = steer(model, batch, vertex, args.start, rand, args.iterations)

    print(f"cost_gap_graph({L}, {args.c}): steering vertex {vertex} from iteration {args.start}; "
          f"end vertex {end}, true parent {a_last}, wrong parent {b_last}")
    print(f"{'run':>22s}   reading of {vertex} (t=8, 32)   reading of {end} (t=8, 32)   "
          f"P(parent of {end} = {a_last}) at t = 4, 6, 8, 16, 32")
    results = {}
    for name, out in runs.items():
        rv, re_ = readings(out, probes, vertex), readings(out, probes, end)
        pa = parent_probs(out, end)[:, a_last]
        results[name] = (rv, re_, pa)
        print(f"{name:>22s}   {rv[7]:7.3f} {rv[-1]:7.3f}            {re_[7]:7.3f} {re_[-1]:7.3f}            "
              + "  ".join(f"{pa[t - 1]:.3g}" for t in (4, 6, 8, 16, 32)))

    ts = np.arange(1, args.iterations + 1)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    colours = plt.cm.coolwarm(np.linspace(0, 1, len(args.shifts) + 1))
    order = sorted([0.0] + args.shifts)
    for name, (rv, re_, pa) in results.items():
        if name.startswith("random"):
            style = dict(color="0.5", ls="--")
        else:
            s = float(name.split()[1])
            style = dict(color=colours[order.index(s)], lw=2.5 if s == 0 else 1.5)
        axes[0].plot(ts, rv, label=name, **style)
        axes[1].plot(ts, re_, label=name, **style)
        axes[2].plot(ts, pa, marker="o", ms=2, label=name, **style)
    for ax, title in zip(axes, (f"probe reading of steered vertex {vertex}",
                                f"probe reading of end vertex {end}",
                                f"P(parent of {end} = {a_last}, true)")):
        ax.axvline(args.start - 0.5, color="0.7", ls=":")
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].legend(fontsize=7)
    fig.suptitle(f"cost_gap_graph({L}, {args.c}): steering vertex {vertex} along the distance-probe direction "
                 f"from iteration {args.start} (dotted line)")
    fig.tight_layout()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        path = args.save / f"steer_L{L}_c{args.c:g}_v{vertex}_from{args.start}.png"
        fig.savefig(path, dpi=100)
        print(f"saved {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
