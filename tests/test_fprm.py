"""Graph semantics, fixed-point stopping and truncated training."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import collate_padded, generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM, close_call_weights, predecessor_loss  # noqa: E402


def small_model(**kwargs):
    torch.manual_seed(1)
    return GraphFPRM(FPRMConfig(dim=16, pair_dim=8, num_heads=2, num_layers=1,
                               max_iter=5, n_backwards=2, **kwargs))


def sample_batch():
    return collate_padded(generate_examples(3, 3, 7, [0.3], seed=12))


def test_input_uses_incoming_edges_and_no_labels():
    model = small_model()
    batch = sample_batch()
    with torch.no_grad():
        # Make the pair encoder expose its three inputs directly.
        model.pair_encoder.weight.zero_()
        model.pair_encoder.bias.zero_()
        model.pair_encoder.weight[:3] = torch.eye(3)
    _, p = model.encode(batch)
    assert torch.equal(p[..., 0], batch["adj"].transpose(1, 2).float())
    assert torch.equal(p[..., 1], batch["weight"].transpose(1, 2))
    minimal = {k: batch[k] for k in ("adj", "weight", "source", "node_mask")}
    output = model(minimal, early_stop=False)
    assert output["logits"].shape == batch["adj"].shape


@pytest.mark.parametrize("pair_dim", [8, 24])
def test_padding_and_permutation_equivariance(pair_dim):
    model = GraphFPRM(FPRMConfig(dim=16, pair_dim=pair_dim, num_heads=2, num_layers=1, max_iter=3)).eval()
    records = generate_examples(2, 3, 8, [0.4], seed=4)
    with torch.no_grad():
        alone = model(collate_padded(records[:1]), early_stop=False)
        batch = collate_padded(records)
        output = model(batch, early_stop=False)
        n = records[0]["n"]
        torch.testing.assert_close(alone["logits"][0], output["logits"][0, :n, :n], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(alone["residual"][0], output["residual"][0])

        N = batch["node_mask"].shape[1]
        permutation = torch.randperm(N)
        permuted = {
            "node_mask": batch["node_mask"][:, permutation],
            "source": torch.argsort(permutation)[batch["source"]],
            "adj": batch["adj"][:, permutation][:, :, permutation],
            "weight": batch["weight"][:, permutation][:, :, permutation],
        }
        result = model(permuted, early_stop=False)
        torch.testing.assert_close(result["logits"], output["logits"][:, permutation][:, :, permutation],
                                   atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(result["residual"], output["residual"])


@pytest.mark.parametrize("loss_type", ["stablemax", "softmax"])
def test_loss_masks_padding_unreachable_and_halted_graphs(loss_type):
    batch = sample_batch()
    B, N = batch["pred"].shape
    logits = torch.randn(B, N, N, requires_grad=True)
    scores = logits.masked_fill(~batch["node_mask"][:, None, :], float("-inf"))
    active = torch.tensor([True, False, True])
    loss = predecessor_loss(scores, batch, active, loss_type=loss_type)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    valid = batch["node_mask"] & batch["reachable"] & active[:, None]
    assert (logits.grad[~valid] == 0).all()
    assert logits.grad[valid].abs().sum() > 0


def test_stablemax_matches_direct_formula_and_degree_weighting():
    batch = sample_batch()
    logits = torch.randn(*batch["adj"].shape, dtype=torch.float64)
    logits = logits.masked_fill(~batch["node_mask"][:, None, :], float("-inf"))
    valid = batch["node_mask"] & batch["reachable"]
    selected = logits[valid]
    s = torch.where(selected < 0, 1 / (1 - selected), selected + 1)
    probabilities = s / s.sum(dim=-1, keepdim=True)
    losses = -probabilities.gather(1, batch["pred"][valid][:, None]).log().squeeze(1)
    per_node = torch.zeros_like(batch["dist"], dtype=torch.float64)
    per_node[valid] = losses
    expected = (per_node.sum(dim=1) / valid.sum(dim=1)).mean()
    torch.testing.assert_close(predecessor_loss(logits, batch), expected)
    expected_degree = (per_node / batch["adj"].sum(dim=1).clamp_min(1)).sum(dim=1).mean()
    torch.testing.assert_close(predecessor_loss(logits, batch, degree_normalize=True), expected_degree)


def test_close_call_weights_and_weighted_loss():
    # 0 -> 1 (0.5), 0 -> 2 (0.3), 2 -> 1 (0.21): vertex 1 has candidates 0.5 and 0.51.
    adj = torch.zeros(1, 4, 4, dtype=torch.bool)
    weight = torch.zeros(1, 4, 4)
    for u, v, w in ((0, 1, 0.5), (0, 2, 0.3), (2, 1, 0.21)):
        adj[0, u, v], weight[0, u, v] = True, w
    batch = dict(adj=adj, weight=weight, dist=torch.tensor([[0.0, 0.5, 0.3, float("inf")]]),
                 node_mask=torch.ones(1, 4, dtype=torch.bool),
                 reachable=torch.tensor([[True, True, True, False]]), pred=torch.tensor([[0, 0, 0, 3]]))
    weights = close_call_weights(batch, strength=3.0, scale=0.05)
    torch.testing.assert_close(weights[0, 1], torch.tensor(1 + 3 * math.exp(-0.01 / 0.05), dtype=torch.float64))
    assert abs(weights[0, 2].item() - 1) < 1e-12  # a single candidate is never a close call
    logits = torch.randn(1, 4, 4, dtype=torch.float64)
    torch.testing.assert_close(predecessor_loss(logits, batch, node_weight=torch.ones(1, 4)),
                               predecessor_loss(logits, batch))
    valid = batch["reachable"][0]
    per_node = torch.stack([predecessor_loss(logits, dict(batch, reachable=torch.eye(4, dtype=torch.bool)[v][None]))
                            for v in range(3)])
    expected = (per_node * weights[0, :3]).sum() / weights[0, :3].sum()
    assert valid[:3].all()
    torch.testing.assert_close(predecessor_loss(logits, batch, node_weight=weights), expected)


def test_truncated_training_updates_parameters_without_retaining_old_graph():
    model, batch = small_model(), sample_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    original = model.node_encoder.weight.detach().clone()
    counts = []
    for output in model.training_steps(batch):
        optimizer.zero_grad()
        loss = predecessor_loss(output["logits"], batch, output["active"])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        counts.append(output["steps"].max().item())
    assert counts == [2, 4, 5]  # max_iter counts actual iterations, not chunks
    assert not torch.equal(original, model.node_encoder.weight)


def test_fixed_point_halting_and_fixed_length_trace():
    model, batch = small_model(), sample_batch()
    # A constant zero map reaches its exact fixed point after one iteration.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        output = model(batch, return_trace=True)
        assert output["converged"].all()
        assert (output["steps"] == 1).all()
        assert len(output["trace"]) == 1
        output = model(batch, max_steps=7, return_trace=True, early_stop=False)
        assert (output["steps"] == 7).all()
        assert len(output["trace"]) == 7
        assert not output["trace"][-1]["node_states"].requires_grad


def test_halted_graphs_keep_their_states_and_step_counts():
    model, batch = small_model(), sample_batch()
    state = model.initial_state(batch)
    active = torch.tensor([True, False, True])
    result = model._step(state, model.encode(batch), batch["node_mask"], active)
    assert result["iter_idx"].tolist() == [1, 0, 1]
    assert torch.equal(result["y"][1], torch.zeros_like(result["y"][1]))


def test_solver_residual_is_measured_before_damping():
    model, batch = small_model(), sample_batch()
    state = model.initial_state(batch)
    state["stepsize"].fill_(0.25)
    new = torch.ones_like(state["y"])
    result = model.solver.step(state, new)
    torch.testing.assert_close(result["y"], new * 0.25)
    torch.testing.assert_close(result["residues"], torch.ones(new.shape[0]))


def test_single_node_graph_and_checkpoint_roundtrip(tmp_path):
    model = small_model().eval()
    batch = collate_padded(generate_examples(1, 1, 1, [0.0]))
    with torch.no_grad():
        output = model(batch)
        assert output["logits"].argmax(dim=-1).item() == 0
        assert predecessor_loss(output["logits"], batch).item() == 0
        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), path)
        restored = small_model().eval()
        restored.load_state_dict(torch.load(path, weights_only=True))
        torch.testing.assert_close(output["logits"], restored(batch)["logits"])
