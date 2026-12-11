"""Paired precision experiment: arithmetic dtype, directional changes and CLI outputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

from scripts.compare_precision import compare, default_dtype, disable_tf32
from sssp_data import collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM


def test_new_precision_api_is_configured_without_legacy_flags(monkeypatch):
    matmul = SimpleNamespace(fp32_precision='tf32')
    cudnn = SimpleNamespace(fp32_precision='tf32', benchmark=True)
    monkeypatch.setattr(torch.backends.cuda, 'matmul', matmul)
    monkeypatch.setattr(torch.backends, 'cudnn', cudnn)
    settings = disable_tf32()
    assert settings == dict(api='fp32_precision', matmul='ieee', cudnn='ieee')
    assert cudnn.benchmark is False
    assert not hasattr(matmul, 'allow_tf32')


def test_default_dtype_and_model_precision_are_restored():
    original = torch.get_default_dtype()
    with default_dtype(torch.float64):
        assert torch.ones(1).dtype == torch.float64
    assert torch.get_default_dtype() == original
    records = generate_examples(2, 3, 5, [0.4], seed=7)
    config = FPRMConfig(dim=8, pair_dim=4, num_heads=2, num_layers=1, max_iter=2)
    models = [GraphFPRM(config).to(dtype=d).eval() for d in (torch.float32, torch.float64)]
    models[1].load_state_dict(models[0].state_dict())
    for model in models:
        dtype = next(model.parameters()).dtype
        with default_dtype(dtype):
            batch = collate_padded(records)
            state = model.initial_state(batch)
            assert state['y'].dtype == dtype
            assert state['residues'].dtype == dtype
            assert state['stepsize'].dtype == dtype
    result = compare(models, records, torch.device('cpu'), max_iter=2, batch_size=2)
    assert torch.get_default_dtype() == original
    assert result['fp32']['mean_steps'] == result['fp64']['mean_steps'] == 2
    delta = result['paired']['corrected_graphs'] - result['paired']['regressed_graphs']
    assert abs(result['fp64']['graph_acc']-result['fp32']['graph_acc']-delta/2) < 1e-12


def test_paired_changes_ignore_unreachable_nodes_and_count_both_directions():
    records = generate_examples(2, 4, 4, [0.8], seed=12)

    class Predictor:
        def __init__(self, wrong_graph):
            self.wrong_graph = wrong_graph

        def __call__(self, batch, max_steps, early_stop):
            assert not early_stop
            pred = batch['pred'].clone()
            eligible = batch['node_mask'] & batch['reachable']
            node = eligible[self.wrong_graph].nonzero()[0, 0]
            pred[self.wrong_graph, node] = (pred[self.wrong_graph, node]+1) % pred.shape[1]
            b,n = pred.shape
            logits = torch.zeros(b,n,n,dtype=torch.get_default_dtype())
            logits.scatter_(-1,pred.clamp_min(0).unsqueeze(-1),1)
            return dict(logits=logits, residual=torch.ones(b), converged=torch.zeros(b,dtype=torch.bool),
                        steps=torch.full((b,),max_steps,dtype=torch.int32))

    result = compare([Predictor(0),Predictor(1)], records, torch.device('cpu'), batch_size=2)
    paired = result['paired']
    assert paired['corrected_nodes'] == paired['regressed_nodes'] == 1
    assert paired['corrected_graphs'] == paired['regressed_graphs'] == 1
    assert paired['changed_nodes'] == paired['changed_graphs'] == 2


def test_precision_cli_records_provenance_and_does_not_change_checkpoint(tmp_path):
    config = FPRMConfig(dim=8,pair_dim=4,num_heads=2,num_layers=1,max_iter=2)
    model = GraphFPRM(config)
    checkpoint = tmp_path/'best.pt'
    torch.save(dict(config=vars(config),model=model.state_dict(),epoch=1),checkpoint)
    original = checkpoint.read_bytes()
    test = tmp_path/'test.pt'
    torch.save(generate_examples(2,3,4,[0.4],seed=4),test)
    out = tmp_path/'results'
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/compare_precision.py'),
        '--checkpoint',str(checkpoint),'--test',str(test),'--out',str(out),'--device','cpu',
        '--graphs','2','--sizes','25-26','--max-iter','2','--batch-size','2'],check=True,
        capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    report = json.loads((out/'comparison.json').read_text())
    assert checkpoint.read_bytes() == original
    assert len(report['results']) == 2
    assert report['settings']['early_stop'] is False
    assert set(report['ood_mean']) == {'fp32','fp64'}
    assert report['precision']['autocast'] is False
    assert len(report['checkpoint']['sha256']) == 64
    assert (out/'summary.csv').exists()
