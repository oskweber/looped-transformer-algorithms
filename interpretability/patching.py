"""Run from the repo root:

    python -m interpretability.patching                         # patch vertex 10 once, at iteration 10
    python -m interpretability.patching --vertex 11 --at 8 --mode onward
    python -m interpretability.patching --vertex 6 10 --at 10 --mode onward   # several vertices
    python -m interpretability.patching --pair-row 11 --at 10                 # all pair states p[11, :]
    python -m interpretability.patching --pair 11,6 11,10 --at 10             # single pair states
    python -m interpretability.patching --save probes/results   # save the plot instead of showing it

Explanation:    
Activation patching of node and pair states on the two-path graphs where the model fails.
Patching means that you take the activations from one run and transplant them into another run

cost_gap_graph(L, c) is defined in sssp_data/probe_graphs.py: path A has L edges of weight
0.1 (cost 0.1 L), path B has L - 2 edges (cost 0.1 (L + c)); both end at vertex n - 1, n = 2L - 2.
The model fails on this graph for L>5 if c is big enough. 


Recipient: cost_gap_graph(L, c_recipient), where the model picks the wrong path B. 
Donor:     cost_gap_graph(L, c_donor), same graph with path B much more expensive, where the
           model picks the right path A. Only path B's edge weights differ.
The recipient is re-run with some node states (hook_state_x) and/or pair states
(hook_state_p), the states at the end of an iteration, replaced by the donor's for the
same vertices / pairs and iteration. Pair (v, u) is p[v, u]: receiver v, sender u, i.e. the
state of edge u -> v, which the decoder reads when scoring u as v's parent.




Output: P(end vertex's parent is the true one) after each iteration for the recipient, the
donor and the patched recipient, printed and plotted, plus how different the recipient's and
donor's states are at the patch iteration.

Result for the defaults (L = 7): patching node states (of 6, 10, 11, alone or together,
once or every iteration) after iteration 8 changes nothing; patching only the pair state p[11, 6] once at
iteration 10 fixes the prediction for good. 
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from interpretability.plots import load_model, stablemax
from sssp_model.registry import add_model_argument, output_dir
from sssp_data.dataset import collate_padded
from sssp_data.labels import make_example
from sssp_data.probe_graphs import cost_gap_graph


def batch_for(adj, weight, source=0):
    """A batch of one labelled graph, ready for the model."""
    return collate_padded([make_example(adj, weight, source)])


def states(model, batch, iterations):
    """Node and pair states after each iteration, as seen by hook_state_x / hook_state_p:
    (iterations, B, N, D) and (iterations, B, N, N, P)."""
    _, cache = model.run_with_cache(batch, names=["hook_state_x", "hook_state_p"],
                                    max_steps=iterations, early_stop=False)
    return cache["hook_state_x"], cache["hook_state_p"]


def patch(model, batch, donor, at, vertices=(), pairs=(), mode="once", iterations=32):
    """Run `batch` with the node states of `vertices` and the pair states of `pairs`
    ((v, u) = p[v, u]) replaced by the donor's (donor = states(model, donor_batch, ...)),
    at iteration `at` (mode 'once') or at every iteration from `at` on (mode 'onward').
    Iterations count from 1."""
    donor_x, donor_p = donor
    vertices = list(vertices)
    rows = torch.tensor([v for v, _ in pairs], dtype=torch.long)
    cols = torch.tensor([u for _, u in pairs], dtype=torch.long)

    def active(hook):
        t = hook.iteration + 1
        return t == at or (mode == "onward" and t > at)

    def fn_x(x, hook):
        if not vertices or not active(hook):
            return None
        x = x.clone()
        x[:, vertices] = donor_x[hook.iteration][:, vertices]
        return x

    def fn_p(p, hook):
        if not len(rows) or not active(hook):
            return None
        p = p.clone()
        p[:, rows, cols] = donor_p[hook.iteration][:, rows, cols]
        return p

    with torch.no_grad(), model.hooks([("hook_state_x", fn_x), ("hook_state_p", fn_p)]):
        return model(batch, max_steps=iterations, early_stop=False, return_trace=True)


def parent_probs(out, vertex):
    """(iterations, N): P(u is vertex's parent) after each iteration."""
    return np.stack([stablemax(step["logits"][0].double())[vertex].numpy() for step in out["trace"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=7)
    ap.add_argument("--c-recipient", type=float, default=1.0, help="model is wrong here (cutoff at L=7 is ~5.2)")
    ap.add_argument("--c-donor", type=float, default=8.0, help="model is right here")
    ap.add_argument("--vertex", type=int, nargs="+", default=[],
                    help="vertices whose node state to patch (default, if no --pair/--pair-row: last vertex of path B)")
    ap.add_argument("--pair", nargs="+", default=[], metavar="V,U",
                    help="pair states p[V, U] to patch (edge U -> V)")
    ap.add_argument("--pair-row", type=int, nargs="+", default=[], metavar="V",
                    help="patch every pair state p[V, :], i.e. everything V receives")
    ap.add_argument("--at", type=int, default=10, help="iteration to patch (counted from 1)")
    ap.add_argument("--mode", choices=("once", "onward"), default="once")
    ap.add_argument("--iterations", type=int, default=32)
    ap.add_argument("--save", type=Path, help="directory to save the plot as PNG instead of showing it")
    add_model_argument(ap)
    args = ap.parse_args()

    model = load_model(args.model)
    if args.save:
        args.save = output_dir(args.save, args.model)
    L = args.L
    n = 2 * L - 2
    end, a_last, b_last = n - 1, L - 1, n - 2
    vertices = list(args.vertex)
    pairs = [tuple(int(k) for k in s.split(",")) for s in args.pair]
    pairs += [(v, u) for v in args.pair_row for u in range(n)]
    if not vertices and not pairs:
        vertices = [b_last]
    parts = [f"x[{'+'.join(map(str, vertices))}]"] if vertices else []
    parts += [f"p[{v},:]" for v in args.pair_row]
    parts += [f"p[{s}]" for s in args.pair]
    patch_name = " ".join(parts)

    recipient = batch_for(*cost_gap_graph(L, args.c_recipient))
    donor_batch = batch_for(*cost_gap_graph(L, args.c_donor))
    with torch.no_grad():
        clean = model(recipient, max_steps=args.iterations, early_stop=False, return_trace=True)
        donor_out = model(donor_batch, max_steps=args.iterations, early_stop=False, return_trace=True)
        donor = states(model, donor_batch, args.iterations)

    # The trace's states should be exactly what hook_state_x / hook_state_p see.
    for key, cached in zip(("node_states", "pair_states"), donor):
        traced = torch.stack([step[key] for step in donor_out["trace"]])
        assert torch.equal(traced, cached), f"trace {key} differ from the hook_state values"

    patched = patch(model, recipient, donor, args.at, vertices, pairs, args.mode, args.iterations)

    # How different are recipient and donor states at the patch iteration?
    rec_x, rec_p = states(model, recipient, args.iterations)
    t = args.at
    diff = (rec_x[t - 1, 0] - donor[0][t - 1, 0]).norm(dim=-1) / donor[0][t - 1, 0].norm(dim=-1)
    print(f"L={L}: recipient c={args.c_recipient} (B costs {0.1 * (L + args.c_recipient):.2f}),"
          f" donor c={args.c_donor} (B costs {0.1 * (L + args.c_donor):.2f}); A costs {0.1 * L:.2f}")
    print(f"relative state difference |recipient - donor| / |donor| at iteration {t}:")
    print("  node states:  " + "  ".join(f"{v}:{diff[v]:.2f}" for v in range(n)))
    pdiff = (rec_p[t - 1, 0, end] - donor[1][t - 1, 0, end]).norm(dim=-1) / donor[1][t - 1, 0, end].norm(dim=-1)
    print(f"  pair states p[{end}, u]:  " + "  ".join(f"{u}:{pdiff[u]:.2f}" for u in range(n)))

    probs = {"recipient (clean)": parent_probs(clean, end), "donor": parent_probs(donor_out, end),
             f"recipient, {patch_name} patched {args.mode} at {args.at}": parent_probs(patched, end)}
    print(f"\nP(parent of {end} = {a_last}, the true parent on path A):")
    print("   t  " + "  ".join(f"{name[-30:]:>30s}" for name in probs))
    for k in list(range(min(args.iterations, 16))) + [args.iterations - 1]:
        print(f"  {k + 1:2d}  " + "  ".join(f"{p[k, a_last]:30.3g}" for p in probs.values()))

    ts = np.arange(1, args.iterations + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    styles = (dict(color="red", lw=1.5), dict(color="green", lw=1, ls="--"), dict(color="black", lw=2))
    for (name, p), style in zip(probs.items(), styles):
        ax.plot(ts, p[:, a_last], marker="o", ms=3, label=name, **style)
    ax.axvline(args.at, color="0.6", ls=":", label=f"patch at iteration {args.at}")
    if args.mode == "onward":
        ax.axvspan(args.at, args.iterations, color="0.95", zorder=0)
    ax.set_xlabel("iteration")
    ax.set_ylabel(f"P(parent of {end} = {a_last}, true)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"L={L}: patching {patch_name} from the donor graph ({args.mode})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        slug = patch_name.replace("[", "").replace("]", "").replace(":", "all").replace(",", "-").replace(" ", "_")
        path = args.save / f"patch_L{L}_{slug}_{args.mode}_t{args.at}.png"
        fig.savefig(path, dpi=100)
        print(f"saved {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
