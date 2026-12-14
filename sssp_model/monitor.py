"""Live-training logs read by scripts/dashboard.py.

Two append-only JSON-lines files are written into the run folder next to
metrics.jsonl:

- steps.jsonl: one row every ``log_every`` optimizer updates (windowed loss,
  loss per truncated chunk, learning rate, gradient norm, throughput, memory).
- probe.jsonl: one row per probed epoch with per-loop-iteration accuracy,
  residual and prediction churn on fixed graph sets of several sizes.

Both are observational: probe graphs are generated from their own seed, never
select parameters, and the probe runs under a forked torch RNG so enabling or
disabling it does not change training.
"""

import json
import time

import torch

from sssp_data import collate_padded, generate_examples


def _cuda_devices(device):
    device = torch.device(device)
    if device.type != "cuda":
        return []
    return [device.index if device.index is not None else torch.cuda.current_device()]


class StepLogger:
    """Aggregate per-update statistics and append a row every ``log_every`` updates."""

    def __init__(self, path, log_every, batches_per_epoch, device):
        self.path, self.log_every = path, log_every
        self.batches_per_epoch = batches_per_epoch
        self.cuda = torch.device(device).type == "cuda"
        self.device = device
        self.started = time.perf_counter()
        self._reset()

    def _reset(self):
        self.losses, self.grad_norms, self.chunk_losses = [], [], {}
        self.graphs = 0
        self.window_started = time.perf_counter()

    def update(self, loss, grad_norm, chunk):
        """Record one optimizer update; ``chunk`` is its index within the batch's loop."""
        self.losses.append(float(loss))
        self.grad_norms.append(float(grad_norm))
        self.chunk_losses.setdefault(chunk, []).append(float(loss))

    def end_batch(self, epoch, batch_index, graphs, global_step, lr):
        """Call after each batch; writes a row once enough updates have accumulated."""
        self.graphs += graphs
        last_batch = batch_index == self.batches_per_epoch
        if not self.losses or (len(self.losses) < self.log_every and not last_batch):
            return
        elapsed = time.perf_counter() - self.window_started
        row = dict(
            time=time.time(), elapsed=time.perf_counter() - self.started,
            epoch=epoch, batch=batch_index, batches_per_epoch=self.batches_per_epoch,
            step=global_step, epoch_progress=(epoch - 1) + batch_index / self.batches_per_epoch,
            loss=sum(self.losses) / len(self.losses),
            loss_min=min(self.losses), loss_max=max(self.losses),
            chunk_loss=[sum(v) / len(v) for _, v in sorted(self.chunk_losses.items())],
            grad_norm=sum(self.grad_norms) / len(self.grad_norms),
            grad_norm_max=max(self.grad_norms),
            lr=lr, updates=len(self.losses),
            graphs_per_second=self.graphs / elapsed if elapsed > 0 else None,
        )
        if self.cuda:
            row["gpu_mem_gb"] = torch.cuda.memory_allocated(self.device) / 1e9
            row["gpu_peak_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9
        with self.path.open("a") as log:
            log.write(json.dumps(row) + "\n")
        self._reset()


def parse_sizes(text):
    """'8-16,20-24,30' -> [(8, 16), (20, 24), (30, 30)]."""
    sizes = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        low, high = int(low), int(high or low)
        if not 1 <= low <= high:
            raise ValueError(f"invalid size range {part!r}")
        sizes.append((low, high))
    return sizes


def make_probe_sets(sizes, graphs, ps, seed=12345, directed=True):
    """Fixed probe graphs per size range, independent of the dataset splits."""
    return {f"n{low}-{high}": dict(n_min=low, n_max=high,
                                   records=generate_examples(graphs, low, high, ps, directed=directed,
                                                             seed=seed + 1000 * low + high))
            for low, high in sizes}


@torch.no_grad()
def iteration_profile(model, records, device, max_iter, batch_size=32):
    """Per-iteration metrics with a fixed loop length (no early stopping).

    Returned lists have one entry per loop iteration t = 1..max_iter:
    graph_acc / pred_acc (as in evaluate), mean and max relative residual,
    converged fraction, and ``changed``: the fraction of evaluated predecessors
    whose argmax differs from iteration t - 1.
    """
    was_training = model.training
    model.eval()
    totals = {key: torch.zeros(max_iter, dtype=torch.float64)
              for key in ("graph", "pred", "residual", "converged", "changed")}
    max_residual = torch.zeros(max_iter, dtype=torch.float64)
    graphs = nodes = 0
    for start in range(0, len(records), batch_size):
        batch = collate_padded(records[start:start + batch_size])
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(batch, max_steps=max_iter, return_trace=True, early_stop=False)
        valid = batch["node_mask"] & batch["reachable"]
        previous = None
        for t, step in enumerate(output["trace"]):
            prediction = step["logits"].argmax(dim=-1)
            matches = prediction == batch["pred"]
            residual = step["residual"].double().clamp(max=1e6).cpu()
            totals["graph"][t] += (matches | ~valid).all(dim=1).sum().item()
            totals["pred"][t] += (matches & valid).sum().item()
            totals["residual"][t] += residual.sum().item()
            totals["converged"][t] += step["converged"].sum().item()
            max_residual[t] = max(max_residual[t], residual.max())
            if previous is not None:
                totals["changed"][t] += ((prediction != previous) & valid).sum().item()
            previous = prediction
        graphs += valid.shape[0]
        nodes += valid.sum().item()
    model.train(was_training)
    nodes = max(nodes, 1)
    return dict(graph_acc=(totals["graph"] / graphs).tolist(), pred_acc=(totals["pred"] / nodes).tolist(),
                mean_residual=(totals["residual"] / graphs).tolist(), max_residual=max_residual.tolist(),
                converged=(totals["converged"] / graphs).tolist(), changed=(totals["changed"] / nodes).tolist(),
                graphs=graphs)


def run_probe(model, probe_sets, device, max_iter, epoch, path, train_iters, batch_size=32):
    """Profile every probe set and append one row to ``path``."""
    started = time.perf_counter()
    with torch.random.fork_rng(devices=_cuda_devices(device)):
        sets = {name: dict(n_min=spec["n_min"], n_max=spec["n_max"],
                           **iteration_profile(model, spec["records"], device, max_iter, batch_size))
                for name, spec in probe_sets.items()}
    row = dict(time=time.time(), epoch=epoch, max_iter=max_iter, train_iters=train_iters,
               seconds=time.perf_counter() - started, sets=sets)
    with path.open("a") as log:
        log.write(json.dumps(row) + "\n")
    return row
