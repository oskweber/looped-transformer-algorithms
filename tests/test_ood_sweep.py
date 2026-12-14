"""OOD sweep CLI: ranks checkpoints on fresh size ranges and caches results."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "models/size_variants/base/seed2/best.pt"   # the improved 8-24 model


def sweep(out, *extra, check=True):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/ood_sweep.py"), str(PUBLISHED), "--out", str(out),
         "--device", "cpu", "--graphs", "3", "--sizes", "3-5,6-8,9-10", "--train-n-max", "5", *extra],
        cwd=ROOT, capture_output=True, text=True, check=check,
    )


def test_sweep_scores_ood_ranges_and_reuses_cache(tmp_path):
    out = tmp_path / "sweep.json"
    sweep(out)
    saved = json.loads(out.read_text())
    assert saved['settings']['train_n_max'] == 5
    row = saved["results"][str(PUBLISHED)]
    assert row["epoch"] == json.loads((PUBLISHED.parent / "metadata.json").read_text())["epoch"]
    assert set(row) >= {"n3-5", "n6-8", "n9-10", "ood_mean"}
    assert row["ood_mean"] == (row["n6-8"]["graph_acc"] + row["n9-10"]["graph_acc"]) / 2
    assert "ood_mean" in sweep(out).stdout  # cached rerun
    assert json.loads(out.read_text()) == saved
    assert sweep(out, "--seed", "1", check=False).returncode != 0  # settings mismatch is refused
