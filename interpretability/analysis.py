"""Shared helpers for the attention scripts: running to convergence, metrics, hook factories.

Everything goes through HookedGraphFPRM: interventions are (hook name, fn) pairs for
`model.hooks(...)` / `run_with_cache(fwd_hooks=...)`, and per-iteration activations
come from `run_with_cache`.

Halting: by default the model runs until the FPRM criterion stops it (residual
< fp_thresh, or the damped step size < 1e-3); max_steps is only an optional cap. A halted graph
is frozen, so its cache entries after halting repeat its final state; output["steps"]
says how many iterations each graph really ran.
"""

import numpy as np
import torch

from sssp_data.dataset import collate_padded
from sssp_data.labels import make_example
from sssp_model.path_metrics import predicted_path_costs


# FPRM paper threshold (tau = 0.1; training used 1e-3) and "no iteration cap": the halting
# rule always ends the run first. Defined once in sssp_model/evaluation.py.
from sssp_model.evaluation import NO_CAP, PAPER_FP_THRESH as EVAL_FP_THRESH  # noqa: E402


def pattern_hook(layer=0):
    return f"layers.{layer}.attn.hook_pattern"


def z_hook(layer=0):
    return f"layers.{layer}.attn.hook_z"


def run(model, records, max_steps=NO_CAP, converge=True, names=(), fwd_hooks=(), trace=False,
        fp_thresh=None):
    """Run a batch of records. converge=True: FPRM halting (residual < fp_thresh,
    default the checkpoint's value), at most max_steps iterations. converge=False:
    exactly max_steps iterations (the old hard cut). Returns (batch, output, cache)."""
    batch = collate_padded(records)
    with torch.no_grad():
        output, cache = model.run_with_cache(batch, names=list(names), fwd_hooks=list(fwd_hooks),
                                             max_steps=max_steps, early_stop=converge,
                                             return_trace=trace, fp_thresh=fp_thresh)
    return batch, output, cache


def records_from(graphs, source=0):
    """make_example for a list of (adj, weight) or (adj, weight, source)."""
    return [make_example(g[0], g[1], g[2] if len(g) > 2 else source) for g in graphs]


# ----- metrics ---------------------------------------------------------------------

def vertex_metrics(batch, output, only_first=None):
    """Per-target arrays over reachable non-source vertices of the batch.
    only_first: optional list, score only the first only_first[b] vertices of graph b
    (used for paired graphs, where only the original vertices are compared).

    correct:    predicted predecessor == true predecessor
    path_error: cost of the path reconstructed from the predicted pointers minus dist(v)
                (nan where the pointers do not lead back to the source)
    step_error: dist(u_hat) + w(u_hat -> v) - dist(v) for the predicted predecessor
                u_hat alone (nan if u_hat -> v is no edge or u_hat is unreachable)
    """
    prediction = output["logits"].argmax(-1)
    costs, valid = predicted_path_costs(batch, prediction)
    n = prediction.shape[1]
    target = batch["reachable"] & (torch.arange(n)[None] != batch["source"][:, None])
    if only_first is not None:
        target = target & (torch.arange(n)[None] < torch.tensor(only_first)[:, None])
    dist = batch["dist"].double()
    parent_dist = dist.gather(1, prediction)
    parent_ok = batch["reachable"].gather(1, prediction)
    edge = batch["adj"].transpose(1, 2).gather(2, prediction[..., None]).squeeze(-1)
    w = batch["weight"].double().transpose(1, 2).gather(2, prediction[..., None]).squeeze(-1)
    step = torch.where(edge & parent_ok, parent_dist + w - dist, torch.nan)
    path = torch.where(valid, costs - dist, torch.nan)
    return dict(correct=(prediction == batch["pred"])[target].numpy(),
                path_error=path[target].numpy(), step_error=step[target].numpy())


def summarize(rows, steps=None, converged=None):
    """Accuracy, MAE / MSE of the path and step errors, invalid-path rate."""
    correct = np.concatenate([r["correct"] for r in rows])
    out = dict(targets=len(correct), accuracy=correct.mean() if len(correct) else np.nan)
    for key, label in (("path_error", "path"), ("step_error", "step")):
        e = np.concatenate([r[key] for r in rows])
        ok = np.isfinite(e)
        out[f"{label}_mae"] = np.abs(e[ok]).mean() if ok.any() else np.nan
        out[f"{label}_mse"] = (e[ok] ** 2).mean() if ok.any() else np.nan
        out[f"{label}_invalid"] = 1 - ok.mean() if len(e) else np.nan
    if steps is not None:
        out["mean_steps"] = float(np.mean(steps))
    if converged is not None:
        out["converged"] = float(np.mean(converged))
    return out


def evaluate(model, records, batch_size=32, fwd_hooks_for=None, **run_kwargs):
    """Metrics over a list of records. fwd_hooks_for(batch_records, batch_index) may
    return a list of hooks per batch (needed for patches that depend on the graphs)."""
    rows, steps, converged = [], [], []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        hooks = fwd_hooks_for(chunk, i // batch_size) if fwd_hooks_for else ()
        batch, output, _ = run(model, chunk, fwd_hooks=hooks, **run_kwargs)
        rows.append(vertex_metrics(batch, output))
        steps.extend(output["steps"].tolist())
        converged.extend(output["converged"].tolist())
    return summarize(rows, steps, converged)


METRIC_COLUMNS = ("accuracy", "path_mae", "path_mse", "path_invalid", "step_mae", "step_mse",
                  "mean_steps", "converged")


def format_table(results, columns=METRIC_COLUMNS):
    """results: {row name: summary dict} -> aligned text table."""
    width = max(len(name) for name in results) + 2
    lines = [" " * width + "".join(f"{c:>13}" for c in columns)]
    for name, metrics in results.items():
        lines.append(f"{name:<{width}}" + "".join(f"{metrics.get(c, np.nan):13.4f}" for c in columns))
    return "\n".join(lines)


# ----- hook factories (interventions) -------------------------------------------------

def uniform_attention(heads, node_mask, layer=0):
    """Knock out heads by replacing their attention with the uniform distribution
    over the real vertices (keeps the output on the scale the model expects)."""
    heads = list(heads)
    uniform = (node_mask.float() / node_mask.sum(-1, keepdim=True))[:, None, None, :]

    def fn(pattern, hook):
        pattern = pattern.clone()
        pattern[:, heads] = uniform.expand(-1, len(heads), pattern.shape[2], -1)
        return pattern
    return [(pattern_hook(layer), fn)]


def oracle_predecessor(head, pred, layer=0):
    """Attention of `head` (one head or a list) = 1 on the true predecessor (the source
    on itself), in every iteration. pred: (B, N) true predecessors from the collated batch."""
    heads = [int(head)] if np.ndim(head) == 0 else [int(h) for h in head]   # also numpy ints
    onehot = torch.nn.functional.one_hot(pred.clamp_min(0), pred.shape[1]).float()

    def fn(pattern, hook):
        pattern = pattern.clone()
        pattern[:, heads] = onehot[:, None].expand(-1, len(heads), -1, -1)
        return pattern
    return [(pattern_hook(layer), fn)]


def patch_head_outputs(heads, source_z, n_small, layer=0):
    """Output patching: on the first n_small[b] vertices of graph b, replace the head
    outputs z of `heads` by those of another run (source_z: cache[z_hook] of that run,
    shape (T, B, h, N_small, d)). The other run may have halted earlier; after halting
    its z is frozen, so the last entry is reused."""
    heads = list(heads)

    def fn(z, hook):
        z = z.clone()
        src = source_z[min(hook.iteration, len(source_z) - 1)]
        for b, n in enumerate(n_small):
            z[b, heads, :n] = src[b, heads, :n]
        return z
    return [(z_hook(layer), fn)]


def parent_head(model, records, layer=0, max_steps=16):
    """Index of the head that puts most attention on the true predecessor."""
    batch, _, cache = run(model, records, max_steps=max_steps, converge=False, names=[pattern_hook(layer)])
    pattern = cache[pattern_hook(layer)][-1]                      # (B, h, N, N)
    n = batch["pred"].shape[1]
    target = batch["reachable"] & (torch.arange(n)[None] != batch["source"][:, None])
    mass = pattern.gather(3, batch["pred"].clamp_min(0)[:, None, :, None].expand(-1, pattern.shape[1], -1, 1))
    return int(mass.squeeze(-1).permute(1, 0, 2)[:, target].mean(-1).argmax())


def parent_mass_table(model, records, max_steps=16):
    """(layers, heads) array: mean attention on the true predecessor after max_steps
    iterations, over reachable non-source receivers. parent_head picks the maximum of
    one layer; with several layers the pointer may sit in any layer or be shared."""
    names = [pattern_hook(layer) for layer in range(model.config.num_layers)]
    batch, _, cache = run(model, records, max_steps=max_steps, converge=False, names=names)
    n = batch["pred"].shape[1]
    target = batch["reachable"] & (torch.arange(n)[None] != batch["source"][:, None])
    rows = []
    for name in names:
        pattern = cache[name][-1]                                      # (B, h, N, N)
        mass = pattern.gather(3, batch["pred"].clamp_min(0)[:, None, :, None].expand(-1, pattern.shape[1], -1, 1))
        rows.append(mass.squeeze(-1).permute(1, 0, 2)[:, target].mean(-1).numpy())
    return np.stack(rows)


# Attention on the true predecessor (iteration 16, mean over targets) that makes a head a
# "predecessor head", and the band in which that call is unclear. Both are rough choices
# (looked at the models we have, not derived from anything): how the pointer is spread over
# heads differs between seeds, so it is largely an accident of the random initialisation.
PREDECESSOR_MASS = 0.5
UNCLEAR_MASS = (0.3, 0.7)


def predecessor_heads(model, records, script, heads=None):
    """Predecessor heads for the head-specific analyses (ablate_attention, near_ties):
    every head with at least PREDECESSOR_MASS attention on the true predecessor, most
    attention first. `heads` (from --head) overrides the detection.

    Stops for multi-layer models (not supported). Prints a warning, with the
    per-head table, if a head lies in the UNCLEAR_MASS band or no head reaches
    PREDECESSOR_MASS (then the best head is used): check the outputs in that case.
    """
    table = parent_mass_table(model, records)
    lines = "\n".join(f"  layer {layer}: " + "  ".join(f"h{h} {m:.3f}" for h, m in enumerate(row))
                      for layer, row in enumerate(table))
    where = "attention on the true predecessor (iteration 16, mean over targets):\n" + lines
    if model.config.num_layers > 1:
        raise SystemExit(f"{script} works on 1-layer models only; this model has "
                         f"{model.config.num_layers} layers. Per layer and head, {where}")
    if heads:
        return list(heads)
    mass = table[0]
    order = [int(h) for h in mass.argsort()[::-1]]
    found = [h for h in order if mass[h] >= PREDECESSOR_MASS]
    lo, hi = UNCLEAR_MASS
    unclear = [h for h in order if lo <= mass[h] < hi]
    if not found:
        found = order[:1]
        print(f"WARNING ({script}): no head has >= {PREDECESSOR_MASS} {where}\n"
              f"Using the best head {found[0]}; check the outputs.\n")
    elif unclear:
        print(f"WARNING ({script}): head(s) {', '.join(map(str, unclear))} between {lo} and {hi}, "
              f"so it is unclear whether they act as predecessor heads; {where}\n"
              f"Using predecessor heads {', '.join(map(str, found))}; check the outputs "
              f"(or choose with --head).\n")
    return found


def keep_last(names):
    """Hooks that only remember the latest value of each hook point (instead of one
    entry per iteration, as run_with_cache does). Returns (fwd_hooks, store).
    With halting, a frozen graph's latest value is the one from its last iteration."""
    store = {}

    def recorder(name):
        def fn(x, hook):
            store[name] = x.detach()
        return fn
    return [(name, recorder(name)) for name in names], store


def head_statistics(batch, pattern):
    """Per-head attention statistics over reachable non-source receivers.

    pattern: (B, h, N, N) final attention. Returns {stat: (h,) array}:
      parent    mass on the true predecessor
      in_edges  mass on in-neighbours (actual edges j -> i)
      source    mass on the source
      farthest  mass on the reachable vertex with the largest distance
      entropy   attention entropy / log n (1 = uniform over the real vertices)
      dist_corr correlation of the attention with the sender's distance (reachable senders)
    """
    pattern = pattern.numpy()
    stats = {k: [] for k in ("parent", "in_edges", "source", "farthest", "entropy", "dist_corr")}
    for b in range(pattern.shape[0]):
        n = int(batch["node_mask"][b].sum())
        s, dist = int(batch["source"][b]), batch["dist"][b, :n].numpy()
        reach = batch["reachable"][b, :n].numpy()
        adj_t = batch["adj"][b, :n, :n].numpy().T
        pred = batch["pred"][b, :n].numpy()
        far = int(np.argmax(np.where(reach, dist, -1)))
        for i in np.flatnonzero(reach):
            if i == s:
                continue
            a = pattern[b, :, i, :n]                                         # (h, n)
            stats["parent"].append(a[:, pred[i]])
            stats["in_edges"].append((a * adj_t[i]).sum(-1))
            stats["source"].append(a[:, s])
            stats["farthest"].append(a[:, far])
            stats["entropy"].append(-(a * np.log(a + 1e-12)).sum(-1) / np.log(n))
            if reach.sum() > 2:
                ar, dr = a[:, reach], dist[reach]
                ar_c, dr_c = ar - ar.mean(-1, keepdims=True), dr - dr.mean()
                denom = np.sqrt((ar_c ** 2).sum(-1) * (dr_c ** 2).sum()) + 1e-12
                stats["dist_corr"].append((ar_c * dr_c).sum(-1) / denom)
    return {k: np.nanmean(np.array(v), 0) if v else np.full(pattern.shape[1], np.nan)
            for k, v in stats.items()}


def add_halting_arguments(parser, default_thresh=EVAL_FP_THRESH):
    """--halting, --budget, --fp-thresh, --max-steps and --hard-cut, shared by the scripts.

    Default for now (docs/integration.md): the fixed budget the model was trained with,
    because the models are not contractions yet. Threshold halting as in the FPRM paper
    (--halting threshold) is how FPRM is meant to run; --halting both reports both.
    """
    parser.add_argument("--halting", choices=("both", "threshold", "budget"), default="budget",
                        help="budget (default for now): exactly --budget iterations, as in training; "
                             "threshold: run until residual < --fp-thresh (FPRM paper); both: one report per mode")
    parser.add_argument("--budget", type=int, default=None, metavar="T",
                        help="iterations of the budget mode (default: the model's training budget, config.max_iter)")
    parser.add_argument("--fp-thresh", type=float, default=default_thresh,
                        help=f"residual threshold for halting (default {default_thresh}: FPRM paper; "
                             "use 1e-3 for fixed-point analyses)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="optional iteration cap for the threshold mode (default: none)")
    parser.add_argument("--hard-cut", type=int, default=None, metavar="T",
                        help="only the budget mode, with T iterations (same as --halting budget --budget T)")


def halting_kwargs(args):
    """run() keyword arguments for one halting mode: --hard-cut T if given, else threshold
    halting. Scripts that report several modes use halting_modes instead."""
    if args.hard_cut is not None:
        return dict(max_steps=args.hard_cut, converge=False, fp_thresh=args.fp_thresh)
    return dict(max_steps=args.max_steps or NO_CAP, converge=True, fp_thresh=args.fp_thresh)


def halting_modes(args, model):
    """[(label, run() keyword arguments)] for the selected halting modes, in a fixed order:
    ("threshold", ...) and/or ("budget<T>", ...). --hard-cut T gives only ("budget<T>", ...)."""
    if args.hard_cut is not None:
        return [(f"budget{args.hard_cut}", halting_kwargs(args))]
    budget = args.budget or model.config.max_iter
    modes = []
    if args.halting in ("both", "threshold"):
        modes.append(("threshold", dict(max_steps=args.max_steps or NO_CAP, converge=True, fp_thresh=args.fp_thresh)))
    if args.halting in ("both", "budget"):
        modes.append((f"budget{budget}", dict(max_steps=budget, converge=False, fp_thresh=args.fp_thresh)))
    return modes


def describe_halting(label, run_kwargs):
    """One line for printed reports, e.g. 'halting: residual < 0.1, no cap'."""
    if run_kwargs["converge"]:
        cap = "no cap" if run_kwargs["max_steps"] >= NO_CAP else f"cap {run_kwargs['max_steps']}"
        return f"halting: residual < {run_kwargs['fp_thresh']:g}, {cap}"
    return f"halting: fixed {run_kwargs['max_steps']} iterations"


def mode_dir(out, label, modes):
    """Output folder of one halting mode: `out` itself if only one mode runs, else out/label."""
    return out if len(modes) == 1 else out / label


def target_margins(graphs):
    """Margins of the scored targets (reachable, non-source), in the same order as
    vertex_metrics returns them for a batch of these graphs. graphs: (adj, weight, source)."""
    from sssp_data.labels import dijkstra
    from sssp_data.probe_graphs import parent_margins
    out = []
    for adj, weight, source in graphs:
        margin, _ = parent_margins(adj, weight, source)
        keep = np.isfinite(dijkstra(weight, adj, source)[0]) & (np.arange(adj.shape[0]) != source)
        out.append(margin[keep])
    return np.concatenate(out) if out else np.array([])


MARGIN_BUCKETS = (0, 0.01, 0.03, 0.1, 0.3, np.inf)


def accuracy_by_margin(correct, margins, buckets=MARGIN_BUCKETS):
    """[(accuracy, count)] per margin bucket; vertices with one candidate parent (nan) are left out."""
    return [(correct[(margins > lo) & (margins <= hi)].mean() if ((margins > lo) & (margins <= hi)).any() else np.nan,
             int(((margins > lo) & (margins <= hi)).sum())) for lo, hi in zip(buckets, buckets[1:])]
