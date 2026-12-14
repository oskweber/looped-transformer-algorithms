"""Record reference outputs of the code, so a refactor can be checked against them.

    python tests/regression/capture.py OUT.json        # run from the repository root

tests/regression/reference_outputs.json was recorded with this script on the
branches before they were merged (main 7a7ec24, interpretability-analysis-ferdi
59c8aed, experiment/attention-heads 591f402, claude/project-thread-qmy2qg 480dd5d)
and combined. test_regression.py recomputes the same quantities with the current
code and compares. Only what a checkout supports is recorded (the models present,
probes/ from main, interpretability/analysis.py from the attention branch).

Models are keyed by a hash of their weights (weights_hash), not of the file, so a
model is recognised under any path and after a re-export with new metadata.

Halting: every model is recorded twice, with the fixed training budget (16
iterations, fp_thresh 1e-3, which never triggers) and with threshold halting
(fp_thresh 0.1 as in the FPRM paper, capped at 300 iterations).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(4)

from sssp_data import collate_padded, generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402

OUT = {"models": {}, "training": None, "probes": None, "patching": None, "attention": None}


def weights_hash(path):
    """SHA256 over the state dict tensors (names, shapes, values); ignores metadata."""
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def find_models(root):
    """{weights_hash: [paths]} for every models/**/best.pt under root."""
    found = {}
    for path in sorted((root / "models").rglob("best.pt")):
        found.setdefault(weights_hash(path), []).append(path)
    return found


def load(path):
    package = torch.load(path, map_location="cpu", weights_only=True)
    model = GraphFPRM(FPRMConfig(**package["config"])).eval()
    model.load_state_dict(package["model"])
    return model


def floats(t):
    return [float(v) for v in t.flatten().tolist()]


def model_outputs(model):
    """Predictions/residuals at the training budget (16) and with threshold halting (0.1, cap 300)."""
    sets = {"n8-16": generate_examples(24, 8, 16, [0.1, 0.2, 0.3], seed=2026),
            "n41-48": generate_examples(12, 41, 48, [0.1, 0.2, 0.3], seed=2027)}
    result = {}
    for name, records in sets.items():
        batch = collate_padded(records)
        model.config.fp_thresh = 1e-3                  # what every checkpoint was trained with
        with torch.no_grad():
            fixed = model(batch, max_steps=16)
        model.config.fp_thresh = 0.1                   # FPRM paper threshold (halting only)
        with torch.no_grad():
            halted = model(batch, max_steps=300)
        model.config.fp_thresh = 1e-3
        result[name] = dict(
            fixed16=dict(pred=fixed["logits"].argmax(-1).tolist(), steps=fixed["steps"].tolist(),
                         residual=floats(fixed["residual"]),
                         logit_abs_sum=float(fixed["logits"].nan_to_num(0, 0, 0).abs().sum())),
            threshold01_cap300=dict(pred=halted["logits"].argmax(-1).tolist(), steps=halted["steps"].tolist(),
                                    residual=floats(halted["residual"])))
    return result


def train_evaluate(model):
    """scripts/train_fprm.evaluate at 16 iterations (signature shared by all branches)."""
    from torch.utils.data import DataLoader
    from scripts.train_fprm import evaluate
    loader = DataLoader(generate_examples(40, 8, 16, [0.1, 0.2, 0.3], seed=2028),
                        batch_size=8, collate_fn=collate_padded)
    metrics = evaluate(model, loader, "cpu", 16)
    return {k: (float(v) if isinstance(v, (int, float)) and v is not None else v) for k, v in metrics.items()}


def training_run():
    """Losses of 3 batches of truncated training on a small fresh model, plus a weight checksum."""
    from sssp_model import predecessor_loss
    torch.manual_seed(0)
    model = GraphFPRM(FPRMConfig(dim=32, pair_dim=8, num_heads=4, num_layers=1, max_iter=8, n_backwards=2)).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    records = generate_examples(24, 8, 12, [0.2], seed=2029)
    losses = []
    for start in range(0, 24, 8):
        batch = collate_padded(records[start:start + 8])
        for output in model.training_steps(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = predecessor_loss(output["logits"], batch, output["active"])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return dict(losses=losses, weight_sum=float(sum(p.detach().double().sum() for p in model.parameters())))


def probes(model):
    from probes.collect import collect
    from probes.linear import fit_all, fit_shared
    data = collect(model, generate_examples(150, 8, 16, [0.1, 0.2, 0.3], seed=12345), iterations=16)
    per_t = fit_all(data)
    shared = fit_shared(data, "bf")
    return dict(r2={name: [r["r2"] for r in rows] for name, rows in per_t.items()},
                shared_bf_r2=[r["r2"] for r in shared["rows"]])


def patching(model):
    from interpretability.patching import batch_for, parent_probs, patch, states
    from sssp_data.probe_graphs import cost_gap_graph
    recipient, donor = batch_for(*cost_gap_graph(7, 1.0)), batch_for(*cost_gap_graph(7, 8.0))
    donor_states = states(model, donor, 32)
    out = {}
    for name, kwargs in {"node_10": dict(vertices=[10]), "pair_11_6": dict(pairs=[(11, 6)])}.items():
        patched = patch(model, recipient, donor_states, 10, iterations=32, **kwargs)
        out[name] = floats(torch.from_numpy(parent_probs(patched, 11)[:, 6]))
    return out


def attention(model):
    from interpretability import analysis as A
    from sssp_data.probe_graphs import er_records_spec, parent_margins
    rng = np.random.default_rng(2030)
    specs = er_records_spec(24, 8, 16, rng)
    records = A.records_from([(a, w, s) for a, w, s, _ in specs])
    result = {}
    for name, kwargs in {"threshold01": dict(max_steps=A.NO_CAP, converge=True, fp_thresh=0.1),
                         "hardcut16": dict(max_steps=16, converge=False, fp_thresh=0.1)}.items():
        summary = A.evaluate(model, records, batch_size=8, **kwargs)
        result[name] = {k: float(v) for k, v in summary.items()}
    batch, _, cache = A.run(model, records[:8], names=[A.pattern_hook(0)], max_steps=16, converge=False)
    stats = A.head_statistics(batch, cache[A.pattern_hook(0)][-1])
    result["head_statistics_hardcut16"] = {k: floats(torch.as_tensor(v)) for k, v in stats.items()}
    result["parent_head"] = A.parent_head(model, records[:8])
    result["margins"] = [floats(torch.as_tensor(np.nan_to_num(parent_margins(a, w, s)[0], nan=-1.0)))
                         for a, w, s, _ in specs[:4]]
    return result


def hooked(path):
    from sssp_model import HookedGraphFPRM
    return HookedGraphFPRM.from_checkpoint(path)


RUN_4591 = "211935d9b7005eef"   # weights_hash prefix of run 4591, the model probes/patching/attention use


def model_by_prefix(models, prefix):
    matches = [paths[0] for h, paths in models.items() if h.startswith(prefix)]
    return matches[0] if matches else None


def main():
    models = find_models(ROOT)
    for digest, paths in models.items():
        model = load(paths[0])
        OUT["models"][digest] = dict(paths=[str(p.relative_to(ROOT)) for p in paths],
                                     config=dict(vars(model.config)),
                                     outputs=model_outputs(model), train_evaluate=train_evaluate(model))
        print(f"recorded {paths[0].relative_to(ROOT)}", flush=True)
    OUT["training"] = training_run()
    run4591 = model_by_prefix(models, RUN_4591)
    if run4591 is not None and (ROOT / "probes/linear.py").exists():
        OUT["probes"] = probes(hooked(run4591))
        OUT["patching"] = patching(hooked(run4591))
    if run4591 is not None and (ROOT / "interpretability/analysis.py").exists():
        OUT["attention"] = attention(hooked(run4591))
    Path(sys.argv[1]).write_text(json.dumps(OUT, indent=1) + "\n")
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
