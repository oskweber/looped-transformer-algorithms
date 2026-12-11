"""Check the head-comparison CLI with tiny synthetic checkpoint fixtures."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import torch

from sssp_data import generate_examples
from sssp_model import FPRMConfig, GraphFPRM


def test_head_comparison_and_config_guard(tmp_path):
    model = GraphFPRM(FPRMConfig(dim=32, pair_dim=8, num_layers=2))
    baseline = tmp_path / 'baseline.pt'
    package = dict(model=model.state_dict(), config=vars(model.config), epoch=1, args={'seed': 2})
    torch.save(package, baseline)
    for heads in (1, 2, 8):
        folder = tmp_path / f'heads{heads}_seed2'
        folder.mkdir()
        torch.save(dict(package, config=dict(package['config'], num_heads=heads)), folder / 'best.pt')
        torch.save({'epoch': 20}, folder / 'last.pt')
    test = tmp_path / 'test.pt'
    torch.save(generate_examples(2, 3, 4, [0.2], directed=True, seed=1), test)
    out = tmp_path / 'comparison'
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'scripts/compare_heads.py'),
               '--sweep-dir', str(tmp_path), '--baseline', str(baseline), '--out', str(out),
               '--test', str(test), '--graphs', '2', '--sizes', '25-25',
               '--max-iters', '1', '2', '--device', 'cpu', '--batch-size', '2']
    subprocess.run(command, check=True, capture_output=True, text=True)
    report = json.loads((out / 'comparison.json').read_text())
    assert len(report['results']) == 4 * 2 * 2
    assert {row['heads'] for row in report['results']} == {1, 2, 4, 8}
    assert all('converged' in row and 'mean_residual' in row for row in report['results'])
    with (out / 'summary.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 16
    # Refuse a superficially plausible baseline with the wrong depth.
    torch.save(dict(package, config=dict(package['config'], num_layers=1)), baseline)
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0
    assert 'baseline must be Deep' in failed.stderr
