"""Paired FP32/FP64 inference on identical weights and graphs, with TF32 disabled."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import ShortestPathDataset, collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM
from sssp_model.monitor import parse_sizes
from sssp_model.path_metrics import PathCostMetrics, batch_path_metrics


@contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def disable_tf32():
    # Do not mix the newer fp32_precision API with the legacy allow_tf32 API.
    try:
        torch.backends.cuda.matmul.fp32_precision
        modern_api = True
    except (AttributeError, AssertionError):
        # Older PyTorch raises AssertionError rather than AttributeError here.
        modern_api = False
    if modern_api:
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
        if hasattr(torch.backends.cudnn, 'fp32_precision'):
            torch.backends.cudnn.fp32_precision = 'ieee'
        settings = dict(api='fp32_precision', matmul=torch.backends.cuda.matmul.fp32_precision,
                        cudnn=getattr(torch.backends.cudnn, 'fp32_precision', None))
    else:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        settings = dict(api='allow_tf32', matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    torch.backends.cudnn.benchmark = False
    return settings


class Metrics:
    def __init__(self):
        self.correct = self.nodes = self.exact = self.graphs = self.converged = self.steps = 0
        self.residual_sum = self.max_residual = 0.0
        self.paths = PathCostMetrics()

    def update(self, output, batch):
        eligible = batch['node_mask'] & batch['reachable']
        prediction = output['logits'].argmax(-1)
        matches = prediction == batch['pred']
        exact = (matches | ~eligible).all(1)
        self.correct += (matches & eligible).sum().item()
        self.nodes += eligible.sum().item()
        self.exact += exact.sum().item()
        self.graphs += len(prediction)
        self.converged += output['converged'].sum().item()
        self.steps += output['steps'].sum().item()
        self.residual_sum += output['residual'].double().sum().item()
        self.max_residual = max(self.max_residual, output['residual'].max().item())
        costs, valid, targets = batch_path_metrics(batch, prediction)
        self.paths.update(costs, batch['dist'], targets, valid)
        return prediction, matches, exact

    def summary(self):
        if not self.graphs:
            raise ValueError('Cannot compare an empty dataset')
        return dict(pred_acc=self.correct/self.nodes, graph_acc=self.exact/self.graphs,
                    converged=self.converged/self.graphs, mean_steps=self.steps/self.graphs,
                    mean_residual=self.residual_sum/self.graphs, max_residual=self.max_residual,
                    **self.paths.summary())


@torch.inference_mode()
def compare(models, records, device, max_iter=16, batch_size=8, early_stop=False):
    metrics = [Metrics(), Metrics()]
    paired = dict(graphs=0, eligible_nodes=0, changed_nodes=0, changed_graphs=0,
                  corrected_nodes=0, regressed_nodes=0, corrected_graphs=0, regressed_graphs=0,
                  different_step_counts=0, max_abs_logit_difference=0.0)
    seconds = [0.0, 0.0]
    examples = []
    loader = DataLoader(records, batch_size=batch_size, collate_fn=collate_padded)
    for batch in loader:
        outputs, predictions, matches, exact = [], [], [], []
        base = {k: v.to(device) for k, v in batch.items()}
        eligible = base['node_mask'] & base['reachable']
        for i, dtype in enumerate((torch.float32, torch.float64)):
            converted = {k: v.to(dtype) if v.is_floating_point() else v for k,v in base.items()}
            if device.type == 'cuda': torch.cuda.synchronize(device)
            started = time.perf_counter()
            # Also makes solver-created residual/control tensors use the requested precision.
            with default_dtype(dtype), torch.autocast(device_type=device.type, enabled=False):
                output = models[i](converted, max_steps=max_iter, early_stop=early_stop)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            seconds[i] += time.perf_counter()-started
            real_logits = output['logits'][base['node_mask'][:,:,None] & base['node_mask'][:,None,:]]
            if not torch.isfinite(real_logits).all() or not torch.isfinite(output['residual']).all():
                raise ValueError(f'Nonfinite outputs encountered for {dtype}')
            pred, match, whole = metrics[i].update(output, base)
            outputs.append(output); predictions.append(pred); matches.append(match); exact.append(whole)
        changed = (predictions[0] != predictions[1]) & eligible
        paired['graphs'] += len(eligible)
        paired['eligible_nodes'] += eligible.sum().item()
        paired['changed_nodes'] += changed.sum().item()
        paired['changed_graphs'] += changed.any(1).sum().item()
        paired['corrected_nodes'] += (~matches[0] & matches[1] & eligible).sum().item()
        paired['regressed_nodes'] += (matches[0] & ~matches[1] & eligible).sum().item()
        paired['corrected_graphs'] += (~exact[0] & exact[1]).sum().item()
        paired['regressed_graphs'] += (exact[0] & ~exact[1]).sum().item()
        paired['different_step_counts'] += (outputs[0]['steps'] != outputs[1]['steps']).sum().item()
        mask = eligible[:,:,None] & base['node_mask'][:,None,:]
        delta = (outputs[0]['logits'].double()[mask] - outputs[1]['logits'][mask]).abs().max().item()
        paired['max_abs_logit_difference'] = max(paired['max_abs_logit_difference'], delta)
        for b, node in changed.nonzero().tolist():
            if len(examples) >= 20: break
            examples.append(dict(graph_index=paired['graphs']-len(eligible)+b, node=node,
                                 true_parent=base['pred'][b,node].item(),
                                 fp32_parent=predictions[0][b,node].item(), fp64_parent=predictions[1][b,node].item()))
    paired['changed_node_rate'] = paired['changed_nodes']/paired['eligible_nodes']
    paired['changed_graph_rate'] = paired['changed_graphs']/paired['graphs']
    results = {name: dict(m.summary(), inference_seconds=seconds[i])
               for i,(name,m) in enumerate(zip(('fp32','fp64'),metrics))}
    return dict(**results, paired=paired, changed_examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='trusted best.pt; weights are never updated')
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new results directory')
    parser.add_argument('--graphs', type=int, default=2000)
    parser.add_argument('--sizes', default='20-24,25-32,33-40,41-48,49-56,57-64,65-80,81-100')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--max-iter', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--early-stop', action='store_true', help='optional original stopping rule; default uses exactly max-iter steps')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if min(args.graphs,args.max_iter,args.batch_size) < 1: parser.error('counts must be positive')
    sizes = parse_sizes(args.sizes)
    device = torch.device(args.device)
    if device.type not in ('cpu','cuda'): parser.error('use cpu or cuda for this precision comparison')
    if device.type=='cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable')
    settings = disable_tf32()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = FPRMConfig(**checkpoint['config'])
    if config.init_std != 0: parser.error('paired comparison requires deterministic zero initial states (init_std=0)')
    models = []
    for dtype in (torch.float32,torch.float64):
        model = GraphFPRM(config).to(device=device,dtype=dtype).eval()
        model.load_state_dict(checkpoint['model'],strict=True)
        models.append(model)
    for key,value in models[0].state_dict().items():
        if not torch.equal(value.double(),models[1].state_dict()[key]):
            parser.error(f'FP64 weights differ from exact widening of FP32 at {key}')
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(settings=vars(args), precision=dict(tf32=settings,autocast=False,
                  input_note='FP64 widens the same stored FP32 inputs and weights; it cannot undo training/input quantization.'),
                  checkpoint=dict(sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  config=asdict(config),epoch=checkpoint.get('epoch')),
                  environment=dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'),results=[])
    def save():
        tmp=args.out/'comparison.json.tmp'
        tmp.write_text(json.dumps(report,indent=2,default=str,allow_nan=False)+'\n')
        tmp.replace(args.out/'comparison.json')
    save()
    print(f'Paired FP32/FP64 inference; TF32 disabled; max_iter={args.max_iter}; early_stop={args.early_stop}',flush=True)
    sets=[('test_8-16',None,None)]+[(f'n{lo}-{hi}',lo,hi) for lo,hi in sizes]
    with (args.out/'summary.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['split','precision','graph_acc','pred_acc','valid_path_rate',
            'optimal_path_rate','converged','mean_steps','mean_residual','inference_seconds'],extrasaction='ignore')
        writer.writeheader()
        for name,lo,hi in sets:
            print(f'Preparing {name}...',flush=True)
            records=ShortestPathDataset(args.test) if lo is None else generate_examples(
                args.graphs,lo,hi,[0.1,0.2,0.3],directed=True,seed=args.seed+1000*lo+hi)
            result=compare(models,records,device,args.max_iter,args.batch_size,args.early_stop)
            report['results'].append(dict(split=name,**result))
            for precision in ('fp32','fp64'):
                writer.writerow(dict(split=name,precision=precision,**result[precision]))
            stream.flush(); save()
            print(f'{name}: FP32 graph_acc={result["fp32"]["graph_acc"]:.4f} '
                  f'FP64 graph_acc={result["fp64"]["graph_acc"]:.4f} '
                  f'corrected_graphs={result["paired"]["corrected_graphs"]} '
                  f'regressed_graphs={result["paired"]["regressed_graphs"]} '
                  f'changed_nodes={result["paired"]["changed_nodes"]}',flush=True)
    ood=[r for r in report['results'] if r['split'].startswith('n') and int(r['split'][1:].split('-')[0])>24]
    if ood:
        report['ood_mean']={p:sum(r[p]['graph_acc'] for r in ood)/len(ood) for p in ('fp32','fp64')}
        save()
        print(f'OOD mean: {report["ood_mean"]}',flush=True)


if __name__=='__main__':
    main()
