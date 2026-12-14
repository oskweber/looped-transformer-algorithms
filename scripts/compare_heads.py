"""Compare the seed-2 head sweep and the original Deep baseline on identical graphs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_model.evaluation import evaluate
from sssp_data import ShortestPathDataset, collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM
from sssp_model.monitor import parse_sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True, help='Deep, 4 heads, seed 2')
    parser.add_argument('--out', type=Path, required=True, help='new results directory')
    parser.add_argument('--test', type=Path, required=True, help='original held-out test.pt')
    parser.add_argument('--graphs', type=int, default=2000, help='fresh graphs per size range')
    parser.add_argument('--sizes', default='20-24,25-32,33-40,41-48,49-56,57-64,65-80,81-100')
    parser.add_argument('--max-iters', type=int, nargs='+', default=[8, 16, 24, 32, 48])
    parser.add_argument('--seed', type=int, default=2026, help='evaluation graph seed')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if min(args.graphs, args.batch_size, *args.max_iters) < 1:
        parser.error('graph count, batch size and iteration budgets must be positive')
    sizes = parse_sizes(args.sizes)
    if not any(low > 24 for low, _ in sizes):
        parser.error('include an unseen size range starting above 24')
    # Validate every checkpoint before spending GPU time. Only heads may differ.
    paths = {h: args.sweep_dir / f'heads{h}_seed2/best.pt' for h in (1, 2, 8)}
    paths[4] = args.baseline
    for heads in (1, 2, 8):
        last_path = paths[heads].with_name('last.pt')
        last = torch.load(last_path, map_location='cpu', weights_only=False)
        if last.get('epoch') != 20:
            parser.error(f'{last_path}: expected 20 completed epochs, got {last.get("epoch")}')
        del last
    packages = {h: torch.load(p, map_location='cpu', weights_only=False) for h, p in paths.items()}
    reference = vars(FPRMConfig(**packages[4]['config']))
    if (reference['dim'], reference['pair_dim'], reference['num_layers'], reference['num_heads']) != (32, 8, 2, 4):
        parser.error('baseline must be Deep: dim=32, pair_dim=8, layers=2, heads=4')
    provenance = {}
    for heads, package in packages.items():
        config = vars(FPRMConfig(**package['config']))
        expected = dict(reference, num_heads=heads)
        if config != expected:
            parser.error(f'{paths[heads]} has incompatible config: {config}')
        training_args = package.get('args', {})
        if training_args.get('seed', 2) != 2:
            parser.error(f'{paths[heads]} was not trained with seed 2')
        provenance[heads] = dict(path=str(paths[heads].resolve()),
            sha256=hashlib.sha256(paths[heads].read_bytes()).hexdigest(),
            config=config, epoch=package.get('epoch'), training_args=training_args)
    args.out.mkdir(parents=True, exist_ok=False)
    # Exported baseline packages may omit training args; preserve that limitation.
    report = dict(settings=vars(args), checkpoints=provenance, results=[])
    def save():
        (args.out / 'comparison.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    save()
    print('All four architecture configs match apart from num_heads.', flush=True)
    print('Results use inference step limits with the existing early stopping rule.', flush=True)
    sets = {'test_8-16': ShortestPathDataset(args.test)}
    for low, high in sizes:
        sets[f'n{low}-{high}'] = generate_examples(args.graphs, low, high, [0.1, 0.2, 0.3],
            directed=True, seed=args.seed + 1000 * low + high)
    with (args.out / 'summary.csv').open('x', newline='') as stream:
        columns = ['heads', 'max_iter', 'split', 'graph_acc', 'pred_acc', 'optimal_path_rate',
                   'converged', 'mean_steps', 'mean_residual']
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for heads in (1, 2, 4, 8):
            model = GraphFPRM(FPRMConfig(**packages[heads]['config'])).to(args.device)
            model.load_state_dict(packages[heads]['model'])
            for limit in args.max_iters:
                ood = []
                for name, records in sets.items():
                    loader = DataLoader(records, batch_size=args.batch_size, collate_fn=collate_padded)
                    metrics = evaluate(model, loader, args.device, limit)
                    row = dict(heads=heads, max_iter=limit, split=name, **metrics)
                    report['results'].append(row)
                    writer.writerow(row)
                    stream.flush()
                    save()
                    if name in {f'n{low}-{high}' for low, high in sizes if low > 24}:
                        ood.append(metrics['graph_acc'])
                    print(f'heads={heads} steps<={limit} {name}: graph_acc={metrics["graph_acc"]:.4f} '
                          f'converged={metrics["converged"]:.4f}', flush=True)
                print(f'heads={heads} steps<={limit} OOD mean={sum(ood)/len(ood):.4f}', flush=True)
            del model


if __name__ == '__main__':
    main()
