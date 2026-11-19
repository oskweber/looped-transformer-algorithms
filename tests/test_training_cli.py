"""Exercise epoch-boundary resume against uninterrupted CPU training."""

import json
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import generate_examples  # noqa: E402


def test_resume_matches_uninterrupted_training(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    data.mkdir()
    for i, split in enumerate(("train", "val", "test", "test_ood")):
        torch.save(generate_examples(4, 3, 5, [0.4], seed=i), data / f"{split}.pt")

    def run(out, epochs, *extra, check=True):
        return subprocess.run(
            [sys.executable, str(root / "scripts/train_fprm.py"),
             "--data", str(data), "--out", str(out), "--epochs", str(epochs),
             "--device", "cpu", "--batch-size", "2", "--dim", "8",
             "--pair-dim", "4", "--num-heads", "2", "--num-layers", "1",
             "--max-iter", "2", "--n-backwards", "1", *map(str, extra)],
            cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True, check=check,
        )

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full, 2)
    run(resumed, 1)
    checkpoint = resumed / "last.pt"
    # Saved architecture must win over a conflicting CLI value.
    result = run(resumed, 2, "--resume", checkpoint, "--dim", "16")
    assert "epoch=2" in result.stdout and "epoch=1" not in result.stdout
    assert "test_ood:" in result.stdout
    expected = torch.load(full / "last.pt", weights_only=False)
    actual = torch.load(checkpoint, weights_only=False)
    assert actual["epoch"] == 2
    for name in expected["model"]:
        torch.testing.assert_close(actual["model"][name], expected["model"][name], rtol=0, atol=0)
    metadata = json.loads((resumed / "run.json").read_text())
    assert metadata["config"]["dim"] == 8
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows if "val" in row] == [1, 2]
    assert run(resumed, 3, check=False).returncode != 0  # protect existing runs
    assert run(resumed, 2, "--resume", checkpoint, check=False).returncode != 0
