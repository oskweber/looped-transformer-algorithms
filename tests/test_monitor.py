"""Live-monitoring logs (steps.jsonl, probe.jsonl) and the dashboard server."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import quote
from urllib.request import urlopen

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from sssp_data import generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402
from sssp_model.monitor import iteration_profile, make_probe_sets, parse_sizes  # noqa: E402
import dashboard  # noqa: E402


def test_parse_sizes():
    assert parse_sizes("8-16, 20-24,30") == [(8, 16), (20, 24), (30, 30)]
    with pytest.raises(ValueError):
        parse_sizes("9-3")


def test_iteration_profile_shapes_and_ranges():
    torch.manual_seed(0)
    model = GraphFPRM(FPRMConfig(dim=8, pair_dim=4, num_heads=2, num_layers=1, max_iter=3, n_backwards=1))
    sets = make_probe_sets([(3, 5), (6, 7)], 5, [0.4])
    assert list(sets) == ["n3-5", "n6-7"]
    assert all(3 <= record["n"] <= 5 for record in sets["n3-5"]["records"])
    profile = iteration_profile(model, sets["n3-5"]["records"], "cpu", max_iter=4, batch_size=2)
    assert profile["graphs"] == 5
    for key in ("graph_acc", "pred_acc", "mean_residual", "max_residual", "converged", "changed"):
        assert len(profile[key]) == 4
    assert all(0 <= value <= 1 for key in ("graph_acc", "pred_acc", "converged", "changed") for value in profile[key])
    assert profile["changed"][0] == 0
    assert model.training  # restored


def train(data, out, *extra):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/train_fprm.py"), "--data", str(data), "--out", str(out),
         "--epochs", "2", "--device", "cpu", "--batch-size", "2", "--dim", "8", "--pair-dim", "4",
         "--num-heads", "2", "--num-layers", "1", "--max-iter", "3", "--n-backwards", "1", *extra],
        cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, check=True,
    )


def test_training_logs_do_not_change_training(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for i, split in enumerate(("train", "val", "test", "test_ood")):
        torch.save(generate_examples(5, 3, 5, [0.4], seed=i), data / f"{split}.pt")
    train(data, tmp_path / "plain", "--log-every", "0", "--probe-every", "0")
    train(data, tmp_path / "logged", "--log-every", "2", "--probe-sizes", "3-5,6-7",
          "--probe-graphs", "3", "--probe-max-iter", "5")
    assert not (tmp_path / "plain" / "steps.jsonl").exists()
    assert not (tmp_path / "plain" / "probe.jsonl").exists()
    plain = torch.load(tmp_path / "plain" / "last.pt", weights_only=False)
    logged = torch.load(tmp_path / "logged" / "last.pt", weights_only=False)
    for name in plain["model"]:
        torch.testing.assert_close(logged["model"][name], plain["model"][name], rtol=0, atol=0)

    steps = [json.loads(line) for line in (tmp_path / "logged" / "steps.jsonl").read_text().splitlines()]
    assert {row["epoch"] for row in steps} == {1, 2}
    assert steps[-1]["batch"] == steps[-1]["batches_per_epoch"] == 3
    assert steps[-1]["epoch_progress"] == 2
    assert all(row["loss"] > 0 and row["grad_norm"] >= 0 and row["lr"] > 0 for row in steps)
    assert sum(row["updates"] for row in steps) > 0
    probe = [json.loads(line) for line in (tmp_path / "logged" / "probe.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in probe] == [1, 2]
    assert probe[0]["train_iters"] == 3 and probe[0]["max_iter"] == 5
    assert set(probe[0]["sets"]) == {"n3-5", "n6-7"}
    assert len(probe[0]["sets"]["n6-7"]["graph_acc"]) == 5

    # The dashboard lists the runs and serves their logs.
    dashboard.Handler.roots = (tmp_path,)
    server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert b"FPRM training monitor" in urlopen(base + "/").read()
        runs = json.loads(urlopen(base + "/api/runs").read())
        assert {run["name"] for run in runs} == {"plain", "logged"}
        run_id = next(run["id"] for run in runs if run["name"] == "logged")
        payload = json.loads(urlopen(base + "/api/run?id=" + quote(run_id)).read())
        assert len(payload["steps"]) == len(steps) and len(payload["probe"]) == 2
        assert payload["run"]["config"]["max_iter"] == 3
        assert any(row.get("split") == "test_ood" for row in payload["metrics"])
    finally:
        server.shutdown()


def test_read_jsonl_skips_partial_line(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text('{"a": 1}\n{"a": 2')
    assert dashboard.read_jsonl(path) == [{"a": 1}]
    assert dashboard.downsample(list(range(10)), 4)[-1] == 9
