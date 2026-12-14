"""FPRM with node and pair states instead of a sequence of puzzle tokens.

The attention comes from sssp_model/rt.py. Pre-norm and residual scaling follow
the upstream FPRM transformer; the fixed-point solver is kept in _fixed_point.py.
See docs/fprm.md for the equations, source revision and graph-specific choices.
"""

'''
Graph FPRM takes as input a graph processed by "collate_padded" (dataset.py), which is a
dict of:
- adjacency (B,N,N) (b,i,j = 1 if there is an edge i -> j at graph b)
- weights (B,N,N)
- source (B,) (gives index of source; graphFPRM will 1-hot encode this)
- node_mask (B,N) (1 at real nodes, 0 else)

Output type
- logits: (B,N,N)
- node_states: (B,N,D)
- pair_states: (B, N, N, P)
- steps: (B,)
- residual: (B,)
- converged: (B,)
- trace: list of dicts (only with `return_trace=True`)
'''



from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ._fixed_point import FixedPointOptimizer
from .rt import RelationalAttention, RelationalTransformer


@dataclass
class FPRMConfig:
    dim: int = 64
    pair_dim: int = 16
    num_heads: int = 4
    num_layers: int = 2
    max_iter: int = 32             # actual RT-block applications, also in training
    n_backwards: int = 4          # iterations per supervised gradient update
    fp_thresh: float = 1e-3
    stepsize: float = 1.0
    stepsize_decay_train: float = 0.9
    stepsize_decay_eval: float = 0.99
    decay_patience: int = 5
    init_std: float = 0.0         # zero init preserves permutation equivariance
    ff_activation: str = "relu"  # node_ff and pair_ff only; message/decoder stay ReLU

    def __post_init__(self):
        if self.ff_activation not in ("relu", "swiglu"):
            raise ValueError("ff_activation must be relu or swiglu.")
        if min(self.dim, self.pair_dim, self.num_heads, self.num_layers,
               self.max_iter, self.n_backwards, self.decay_patience) < 1:
            raise ValueError("Dimensions and iteration counts must be positive.")
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads.")
        if not 0 < self.stepsize <= 1 or self.fp_thresh <= 0 or self.init_std < 0:
            raise ValueError("Invalid stepsize, fp_thresh or init_std.")
        if not all(0 < d <= 1 for d in (self.stepsize_decay_train, self.stepsize_decay_eval)):
            raise ValueError("Stepsize decay must lie in (0, 1].")


def rms_norm(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)


class SwiGLUFeedForward(nn.Module):
    """Keep the ReLU MLP's hidden width and biases; add a learned SiLU gate."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.value = nn.Linear(dim, hidden_dim)
        self.gate = nn.Linear(dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.value(x))


def feedforward(dim, activation):
    if activation == "swiglu":
        return SwiGLUFeedForward(dim, 2 * dim)
    # Preserve the original ReLU parameter names, shapes and initialization.
    return nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))


class FixedPointRTLayer(nn.Module):
    """The existing relational attention, with FPRM's pre-norm residuals."""

    def __init__(self, dim, pair_dim, num_heads, ff_activation="relu"):
        super().__init__()
        self.attn = RelationalAttention(dim, num_heads, pair_dim)
        self.attn_out = nn.Linear(dim, dim)
        self.node_ff = feedforward(dim, ff_activation)
        self.pair_msg = nn.Sequential(
            nn.Linear(2 * pair_dim + 2 * dim, 2 * pair_dim), nn.ReLU(),
            nn.Linear(2 * pair_dim, pair_dim),
        )
        self.pair_ff = feedforward(pair_dim, ff_activation)

    def forward(self, x, p, allowed, node_scales, pair_scales):
        a, b = node_scales
        c, d = pair_scales
        x = a * x + b * self.attn_out(self.attn(rms_norm(x), rms_norm(p), allowed))
        x = a * x + b * self.node_ff(rms_norm(x))

        B, N, D = x.shape
        xn, pn = rms_norm(x), rms_norm(p)
        message = torch.cat((pn, pn.transpose(1, 2),
                             xn[:, None].expand(B, N, N, D),
                             xn[:, :, None].expand(B, N, N, D)), dim=-1)
        p = c * p + d * self.pair_msg(message)
        p = c * p + d * self.pair_ff(rms_norm(p))
        return x, p


class GraphFPRM(nn.Module):
    """Shared RT block, fixed-point halting and predecessor decoder.

    Input: a collate_padded batch. Only adj, weight, source and node_mask enter
    the model. Output logits[b, v, u] score u as predecessor of v.
    Use training_steps() for truncated backprop; forward() runs inference or
    an ordinary differentiable unroll. Neither method reads algorithm traces.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else FPRMConfig()
        cfg = self.config
        self.node_encoder = nn.Linear(1, cfg.dim)
        self.pair_encoder = nn.Linear(3, cfg.pair_dim)
        self.layers = nn.ModuleList([
            FixedPointRTLayer(cfg.dim, cfg.pair_dim, cfg.num_heads, cfg.ff_activation)
            for _ in range(cfg.num_layers)
        ])
        # Sigmoid(0) = 0.5, matching upstream's alpha initialisation.
        self.node_alpha1 = nn.Parameter(torch.zeros(cfg.dim))
        self.node_alpha2 = nn.Parameter(torch.zeros(cfg.dim))
        self.pair_alpha1 = nn.Parameter(torch.zeros(cfg.pair_dim))
        self.pair_alpha2 = nn.Parameter(torch.zeros(cfg.pair_dim))
        self.decoder = nn.Sequential(
            nn.Linear(2 * cfg.dim + cfg.pair_dim, cfg.dim), nn.ReLU(), nn.Linear(cfg.dim, 1),
        )
        # Keep the upstream solver's configuration separate from graph dimensions.
        self.solver = FixedPointOptimizer(SimpleNamespace(
            **vars(cfg), eps=1e-8, outlier_quantile=0.0,
            additive_noise_std=0.0, fixed_init=False,
        ))

    def _pack(self, x, p):
        # The upstream solver accepts (B, tokens, width). Pair width may differ
        # from node width; the extra channels are zeros and carry no state.
        width = max(self.config.dim, self.config.pair_dim)
        return torch.cat((F.pad(x, (0, width - x.shape[-1])),
                          F.pad(p.flatten(1, 2), (0, width - p.shape[-1]))), dim=1)

    def _unpack(self, y, n):
        return (y[:, :n, :self.config.dim],
                y[:, n:, :self.config.pair_dim].reshape(y.shape[0], n, n, self.config.pair_dim))

    @staticmethod
    def _mask(x, p, node_mask):
        pairs = node_mask[:, :, None] & node_mask[:, None, :]
        return x * node_mask[..., None], p * pairs[..., None]

    def encode(self, batch):
        mask = batch["node_mask"]
        B, N = mask.shape
        dtype = self.node_encoder.weight.dtype
        source = torch.arange(N, device=mask.device)[None] == batch["source"][:, None]
        x = self.node_encoder(source[..., None].to(dtype))
        diagonal = torch.eye(N, dtype=dtype, device=mask.device).expand(B, N, N)
        # p[i,j] describes sender j -> receiver i, whereas adj[u,v] means u -> v.
        features = torch.stack((batch["adj"].transpose(1, 2).to(dtype),
                                batch["weight"].transpose(1, 2).to(dtype), diagonal), dim=-1)
        p = self.pair_encoder(features)
        return self._mask(x, p, mask)

    def _scales(self, alpha1, alpha2):
        # Upstream's input-independent residual scaling, two updates per layer.
        a1, a2 = alpha1.sigmoid(), alpha2.sigmoid()
        power = a1.pow(2 * len(self.layers))
        b2 = 1 - a2 * power
        b1 = b2 * (1 - a1) / (1 - power + 1e-5)
        return a1, b1, a2, b2

    def initial_state(self, batch):
        B, N = batch["node_mask"].shape
        width = max(self.config.dim, self.config.pair_dim)
        state = self.solver.reset(
            torch.ones(B, dtype=torch.bool, device=batch["node_mask"].device),
            (B, N + N * N, width), self.node_encoder.weight.dtype,
            batch["node_mask"].device, state=None,
        )
        state["y"] = self._pack(*self._mask(*self._unpack(state["y"], N), batch["node_mask"]))
        return state

    def _step(self, state, inputs, node_mask, active):
        x, p = self._unpack(state["y"], node_mask.shape[1])
        a1, b1, a2, b2 = self._scales(self.node_alpha1, self.node_alpha2)
        c1, d1, c2, d2 = self._scales(self.pair_alpha1, self.pair_alpha2)
        inject_x, inject_p = self._injected(inputs)
        x, p = a2 * x + b2 * inject_x, c2 * p + d2 * inject_p
        allowed = RelationalTransformer._allowed(*node_mask.shape, x.device, node_mask)
        for layer in self.layers:
            x, p = layer(x, p, allowed, (a1, b1), (c1, d1))
        previous = state.copy()  # solver.step replaces tensors in the dict
        state = self.solver.step(state, self._pack(*self._mask(x, p, node_mask)))
        # Freeze halted graphs, including their damping and iteration counts.
        return {key: torch.where(active.reshape((-1,) + (1,) * (value.ndim - 1)),
                                 value, previous[key]) for key, value in state.items()}

    def _injected(self, inputs):
        """Graph input re-injected in the current iteration. Identity here;
        HookedGraphFPRM hooks it so the input can be edited per iteration."""
        return inputs

    def _finished(self, state, fp_thresh=None):
        thresh = self.config.fp_thresh if fp_thresh is None else fp_thresh
        return (state["residues"] < thresh) | (state["stepsize"].flatten() < 1e-3)

    def decode(self, x, p, node_mask):
        B, N, D = x.shape
        features = torch.cat((x[:, :, None].expand(B, N, N, D),
                              x[:, None].expand(B, N, N, D), p), dim=-1)
        logits = self.decoder(features).squeeze(-1)
        # All real vertices are candidates, including self. No edge-only mask.
        return logits.masked_fill(~node_mask[:, None, :], float("-inf"))

    def _output(self, state, batch, fp_thresh=None):
        thresh = self.config.fp_thresh if fp_thresh is None else fp_thresh
        x, p = self._unpack(state["y"], batch["node_mask"].shape[1])
        return dict(logits=self.decode(x, p, batch["node_mask"]),
                    node_states=x, pair_states=p, steps=state["iter_idx"],
                    residual=state["residues"],
                    converged=state["residues"] < thresh)

    def forward(self, batch, max_steps=None, return_trace=False, early_stop=True, fp_thresh=None):
        """Run up to max_steps iterations; optionally record each decoded state.

        Trace tensors are detached. early_stop=False gives a fixed-length trace,
        useful when comparing predictions with Bellman-Ford or Dijkstra traces.
        Convergence only measures the latent state; it does not imply correctness.
        fp_thresh: residual threshold for halting and `converged` (default
        config.fp_thresh, the training value; the FPRM paper evaluates with 0.1).
        It does not change the solver's step-size decay, which keeps the training
        threshold; for fp_thresh >= that value the decay only acts on graphs that
        have not halted anyway.
        """
        limit = self.config.max_iter if max_steps is None else max_steps
        if limit < 1:
            raise ValueError("max_steps must be positive.")
        state, inputs = self.initial_state(batch), self.encode(batch)
        active = torch.ones_like(batch["source"], dtype=torch.bool)
        trace = []
        for _ in range(limit):
            state = self._step(state, inputs, batch["node_mask"], active)
            if return_trace:
                trace.append({k: v.detach() for k, v in self._output(state, batch, fp_thresh).items()})
            if early_stop:
                active = active & ~self._finished(state, fp_thresh)
                if not active.any():
                    break
        output = self._output(state, batch, fp_thresh)
        if return_trace:
            output["trace"] = trace
        return output

    def training_steps(self, batch, max_iter=None):
        """Yield one supervised output per truncated chunk of iterations.

        The caller does loss.backward() and optimizer.step() after each yield.
        The latent state continues, but its gradient history is cut between
        chunks. Input embeddings are recomputed after each parameter update.
        max_iter overrides config.max_iter for this batch (loop-length jitter).
        """
        if not self.training:
            raise RuntimeError("Call model.train() before training_steps().")
        limit = self.config.max_iter if max_iter is None else max_iter
        if limit < 1:
            raise ValueError("max_iter must be positive.")
        state = self.initial_state(batch)
        active = torch.ones_like(batch["source"], dtype=torch.bool)
        for start in range(0, limit, self.config.n_backwards):
            inputs = self.encode(batch)
            count = min(self.config.n_backwards, limit - start)
            for _ in range(count):
                state = self._step(state, inputs, batch["node_mask"], active)
            output = self._output(state, batch)
            output["active"] = active
            active = active & ~self._finished(state)
            state = {key: value.detach() for key, value in state.items()}
            yield output
            if not active.any():
                break
