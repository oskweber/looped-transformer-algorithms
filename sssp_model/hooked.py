"""A subclass of GraphFPRM with named hook points, for reading and editing activations.
By default, a hook is just a "do nothing" layer. One hook layer is placed after each normal layer.
We can specify a function to be run at a given hook. This makes it easy to do stuff like
reading information and do causal interventions.
 
HookedGraphFPRM has the same parameters (and parameter names) as GraphFPRM,
so loading weights should work without problem (unless you set explicitly set strict=False for some reason).
Without hooks, it computes the same thing, but I think separating them out is a little cleaner and reduces risk of bugs.

Hook functions have the signature fn(activation, hook) and return either None
(read only) or a tensor that replaces the activation. `hook` is the HookPoint:
hook.name, hook.layer (int or None) and hook.iteration (the 0-based loop
iteration that is running, or None for the input embeddings).

Hook points (B batch, N vertices, D dim, P pair_dim, h heads, d = D/h):

    hook_embed_x            (B,N,D)      encoded input, once per forward (iteration None)
    hook_embed_p            (B,N,N,P)
    hook_inject_x           (B,N,D)      input re-injected in THIS iteration; edits only
    hook_inject_p           (B,N,N,P)    affect the iterations where the hook returns them
    layers.{l}.attn.hook_pattern  (B,h,N,N)    attention weights, [b,head,receiver,sender]
    layers.{l}.attn.hook_z        (B,h,N,d)    per-head attention output
    layers.{l}.hook_attn_out      (B,N,D)      attention output after projection
    layers.{l}.hook_x_mid         (B,N,D)      node stream after the attention residual
    layers.{l}.hook_x_post        (B,N,D)      node stream after the feed-forward residual
    layers.{l}.hook_pair_msg      (B,N,N,P)    pair-update message
    layers.{l}.hook_p_post        (B,N,N,P)    pair stream at the end of the layer
    hook_state_x            (B,N,D)      latent state at the END of each loop, after
    hook_state_p            (B,N,N,P)    solver damping and halting; edits persist
    hook_logits             (B,N,N)      decoder output (each time a state is decoded)

The last layer's hook_x_post / hook_p_post is the block output f(z) before
masking and damping. Layer hooks run for every graph in the batch, including
graphs that have already halted (their results are then discarded).

For interventions use early_stop=False, so clean and patched runs perform the
same iterations. The graph input is re-injected each iteration, so an edit to
hook_state_* can be partly washed out. Edit hook_embed_* to change the input for
all iterations, or hook_inject_* (checking hook.iteration) to change it only in
some, e.g. switching an edge weight from iteration t on.
"""

from contextlib import contextmanager

import torch
from torch import nn

from .fprm import FixedPointRTLayer, GraphFPRM, rms_norm
from .rt import RelationalAttention


class HookPoint(nn.Module):
    """Identity unless hook functions are attached. Has no parameters."""

    def __init__(self):
        super().__init__()
        self.fns = []
        self.name = None
        self.layer = None
        self._ctx = {"iteration": None}

    @property
    def iteration(self):
        return self._ctx["iteration"]

    def forward(self, x):
        for fn in self.fns:
            out = fn(x, self)
            if out is not None:
                x = out
        return x

    def extra_repr(self):
        return f"name={self.name!r}, hooks={len(self.fns)}"


class HookedRelationalAttention(RelationalAttention):
    """sssp_model.rt.RelationalAttention with hooks on the pattern and head outputs."""

    def __init__(self, dim, num_heads, pair_dim=None):
        super().__init__(dim, num_heads, pair_dim)
        self.hook_pattern = HookPoint()
        self.hook_z = HookPoint()

    def forward(self, x, p, allowed=None):
        B, N, D = x.shape
        h, d = self.h, self.d
        nq, nk, nv = self.node_qkv(x).view(B, N, 3, h, d).permute(2, 0, 3, 1, 4)
        pq, pk, pv = self.pair_qkv(p).view(B, N, N, 3, h, d).permute(3, 0, 4, 1, 2, 5)
        q, k, v = nq.unsqueeze(3) + pq, nk.unsqueeze(2) + pk, nv.unsqueeze(2) + pv
        scores = (q * k).sum(-1) * d ** -0.5
        if allowed is not None:
            scores = scores.masked_fill(~allowed[:, None], float("-inf"))
        attn = self.hook_pattern(scores.softmax(dim=-1))
        z = self.hook_z(torch.einsum("bhij,bhijd->bhid", attn, v))
        return z.transpose(1, 2).reshape(B, N, D)


class HookedFixedPointRTLayer(FixedPointRTLayer):
    """FixedPointRTLayer with hooks; forward mirrors the parent exactly."""

    def __init__(self, dim, pair_dim, num_heads):
        super().__init__(dim, pair_dim, num_heads)
        self.attn = HookedRelationalAttention(dim, num_heads, pair_dim)
        self.hook_attn_out = HookPoint()
        self.hook_x_mid = HookPoint()
        self.hook_x_post = HookPoint()
        self.hook_pair_msg = HookPoint()
        self.hook_p_post = HookPoint()

    def forward(self, x, p, allowed, node_scales, pair_scales):
        a, b = node_scales
        c, d = pair_scales
        # Keep the parent's operation order: it fixes autograd's summation order,
        # so gradients match GraphFPRM bit for bit.
        x = self.hook_x_mid(a * x + b * self.hook_attn_out(
            self.attn_out(self.attn(rms_norm(x), rms_norm(p), allowed))))
        x = self.hook_x_post(a * x + b * self.node_ff(rms_norm(x)))

        B, N, D = x.shape
        xn, pn = rms_norm(x), rms_norm(p)
        message = torch.cat((pn, pn.transpose(1, 2),
                             xn[:, None].expand(B, N, N, D),
                             xn[:, :, None].expand(B, N, N, D)), dim=-1)
        p = c * p + d * self.hook_pair_msg(self.pair_msg(message))
        p = self.hook_p_post(c * p + d * self.pair_ff(rms_norm(p)))
        return x, p


class HookedGraphFPRM(GraphFPRM):
    """GraphFPRM with hook points; see the module docstring for the list."""

    def __init__(self, config=None):
        super().__init__(config)
        cfg = self.config
        self.layers = nn.ModuleList([
            HookedFixedPointRTLayer(cfg.dim, cfg.pair_dim, cfg.num_heads)
            for _ in range(cfg.num_layers)
        ])
        self.hook_embed_x = HookPoint()
        self.hook_embed_p = HookPoint()
        self.hook_inject_x = HookPoint()
        self.hook_inject_p = HookPoint()
        self.hook_state_x = HookPoint()
        self.hook_state_p = HookPoint()
        self.hook_logits = HookPoint()

        self._ctx = {"iteration": None}
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.name = name
                module._ctx = self._ctx
                parts = name.split(".")
                module.layer = int(parts[1]) if parts[0] == "layers" else None

    @classmethod
    def from_checkpoint(cls, path="models/fprm_sssp_run4591/best.pt", device="cpu", full_checkpoint=False):
        """Load a GraphFPRM checkpoint into a HookedGraphFPRM in eval mode.

        full_checkpoint=True is needed for raw training checkpoints (best.pt /
        last.pt of a run), which require weights_only=False: trusted files only.
        """
        from .fprm import FPRMConfig

        package = torch.load(path, map_location="cpu", weights_only=not full_checkpoint)
        model = cls(FPRMConfig(**package["config"]))
        model.load_state_dict(package["model"], strict=True)
        return model.to(device).eval()

    # ----- hook management -------------------------------------------------

    def hook_points(self):
        """{name: HookPoint} for every hook point in the model."""
        return {m.name: m for m in self.modules() if isinstance(m, HookPoint)}

    @contextmanager
    def hooks(self, fwd_hooks):
        """Attach [(name, fn), ...] for the duration of a with-block."""
        points = self.hook_points()
        added = []
        try:
            for name, fn in fwd_hooks:
                if name not in points:
                    raise KeyError(f"Unknown hook point {name!r}. Available: {sorted(points)}")
                points[name].fns.append(fn)
                added.append((points[name], fn))
            yield self
        finally:
            for point, fn in added:
                point.fns.remove(fn)

    def reset_hooks(self):
        for point in self.hook_points().values():
            point.fns.clear()

    def run_with_cache(self, batch, names=None, detach=True, fwd_hooks=(), **forward_kwargs):
        """Run forward() and record activations.

        names: hook point names to record (default: all; pair hooks are large).
        Returns (output, cache). cache[name] stacks one entry per call, so loop
        hooks have shape (iterations, ...) with index = iteration. hook_logits is
        called once per decode (once at the end, or per iteration with a trace).
        Extra fwd_hooks (e.g. a patch) run before recording, so the cache shows
        the edited values.
        """
        points = self.hook_points()
        selected = sorted(points) if names is None else list(names)
        records = {name: [] for name in selected}

        def recorder(name):
            def fn(x, hook):
                records[name].append(x.detach() if detach else x)
            return fn

        with self.hooks(list(fwd_hooks) + [(name, recorder(name)) for name in selected]):
            output = self(batch, **forward_kwargs)
        cache = {}
        for name, values in records.items():
            if values and all(v.shape == values[0].shape for v in values):
                cache[name] = torch.stack(values)
            else:
                cache[name] = values
        return output, cache

    # ----- hooked computation (all numerics come from GraphFPRM) -----------

    def forward(self, batch, *args, **kwargs):
        self._ctx["iteration"] = -1
        try:
            return super().forward(batch, *args, **kwargs)
        finally:
            self._ctx["iteration"] = None

    def training_steps(self, batch):
        self._ctx["iteration"] = -1
        try:
            yield from super().training_steps(batch)
        finally:
            self._ctx["iteration"] = None

    def encode(self, batch):
        saved, self._ctx["iteration"] = self._ctx["iteration"], None
        try:
            x, p = super().encode(batch)
            return self.hook_embed_x(x), self.hook_embed_p(p)
        finally:
            self._ctx["iteration"] = saved

    def _injected(self, inputs):
        return self.hook_inject_x(inputs[0]), self.hook_inject_p(inputs[1])

    def _step(self, state, inputs, node_mask, active):
        if self._ctx["iteration"] is not None:
            self._ctx["iteration"] += 1
        state = super()._step(state, inputs, node_mask, active)  # includes the halting freeze
        if self.hook_state_x.fns or self.hook_state_p.fns:
            x, p = self._unpack(state["y"], node_mask.shape[1])
            x, p = self.hook_state_x(x), self.hook_state_p(p)
            state = dict(state, y=self._pack(*self._mask(x, p, node_mask)))
        return state

    def decode(self, x, p, node_mask):
        return self.hook_logits(super().decode(x, p, node_mask))
