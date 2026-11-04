"""Relational Transformer (RT) block in idiomatic PyTorch.

Based on Diao & Loynd (ICLR 2023), "Relational Attention: Generalizing
Transformers for Graph-Structured Tasks"; reference code (JAX/Haiku, Apache-2.0):
https://github.com/CameronDiao/relational-transformer

Adapted from the original RT layer, ported to PyTorch.

State:
    x: node states (B, N, D) where B is batch size, N is number of nodes, D is model dim
    p: pair states (B, N, N, Dp), p[b, i, j] = state of the ordered pair (i, j);
       Dp is the pair dim (defaults to D)
       (called "edge" states in the RT paper; every ordered pair has one,
       whether or not it is an edge of the graph)

Each layer:
    1. Relational attention (receiver i, sender j):
           q_ij = Wq x_i + Uq p_ij,  k_ij = Wk x_j + Uk p_ij,  v_ij = Wv x_j + Uv p_ij
           x_i <- LN(x_i + Wo sum_j softmax_j(q_ij . k_ij / sqrt(d_head)) v_ij)
           x_i <- LN(x_i + FFN(x_i))
    2. Local pair update (uses the updated nodes):
           p_ij <- LN(p_ij + MLP([p_ij, p_ji, x_j, x_i]))
           p_ij <- LN(p_ij + FFN(p_ij))



Various optional features:
pair_dim (dimension of latent vectors for pairs) can be set if you don't want it to be the same as node dim
node_mask can be supplied to restrict attention to a subset of nodes; useful if want to have different sizes of graph
in the same batch, as then you can pad the smaller graphs and restrict attention to the ones you care about. Remember to mask loss to the
important vertices at the end though
attention_mask can be used to restrict attention arbitrarily, for instance if we want to test restricting attention to just edges
dropout is set to 0. It doesn't make too much sense here I think.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationalAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, pair_dim: Optional[int] = None):
        super().__init__()
        assert dim % num_heads == 0
        pair_dim = dim if pair_dim is None else pair_dim
        self.h, self.d = num_heads, dim // num_heads
        self.node_qkv = nn.Linear(dim, 3 * dim)
        self.pair_qkv = nn.Linear(pair_dim, 3 * dim)   # pair states projected to the node/attention width

    def forward(self, x: torch.Tensor, p: torch.Tensor,
                allowed: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B,N,D), p: (B,N,N,Dp), allowed: optional bool (B,N,N), True = i may attend to j.

        Returns the attention output (B, N, D), before the output projection.
        """
        B, N, D = x.shape
        h, d = self.h, self.d

        nq, nk, nv = self.node_qkv(x).view(B, N, 3, h, d).permute(2, 0, 3, 1, 4)        # each (B,h,N,d)
        pq, pk, pv = self.pair_qkv(p).view(B, N, N, 3, h, d).permute(3, 0, 4, 1, 2, 5)  # each (B,h,N,N,d)

        # Conceptually clean version of what's happening is that q = nq + pq etc. and then we do regular attention
        # Here (nq_i + pq_ij) . (nk_j + pk_ij) is instead expanded into its four terms.
        # This is slightly more performant because this way nq,nk,nv don't need to be broadcasted
        # per-pair sums q_ij, k_ij, v_ij are never built.

        #Explicitly the clean version is:
        # q,k,v = nq.unsqueeze(3)+pq, nk.unsqueeze(2)+pk, nv.unsqueeze(2)+pv
        # scores = (q*k).sum(-1) * d ** -0.5

        scores = (nq @ nk.transpose(-1, -2)
                  + torch.einsum('bhid,bhijd->bhij', nq, pk)
                  + torch.einsum('bhijd,bhjd->bhij', pq, nk)
                  + (pq * pk).sum(-1)) * d ** -0.5                                      # (B,h,N,N)

        if allowed is not None:
            scores = scores.masked_fill(~allowed[:, None], float('-inf'))
        attn = scores.softmax(dim=-1)

        out = attn @ nv + torch.einsum('bhij,bhijd->bhid', attn, pv)                     # (B,h,N,d)
        return out.transpose(1, 2).reshape(B, N, D)


class RTLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, node_ff_dim: int = 32,
                 pair_msg_dim: int = 16, pair_ff_dim: int = 8,
                 dropout: float = 0.0, pair_updates: bool = True,
                 pair_dim: Optional[int] = None):
        #by default dropout is not actually used; just kept as an option
        super().__init__()
        self.pair_updates = pair_updates
        pd = dim if pair_dim is None else pair_dim

        # node update
        self.attn = RelationalAttention(dim, num_heads, pd)
        self.attn_out = nn.Linear(dim, dim)
        self.node_ff = nn.Sequential(nn.Linear(dim, node_ff_dim), nn.ReLU(), nn.Linear(node_ff_dim, dim))
        self.node_norm1, self.node_norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

        # pair update
        if pair_updates:
            self.pair_msg = nn.Sequential(nn.Linear(2 * pd + 2 * dim, pair_msg_dim), nn.ReLU(), nn.Linear(pair_msg_dim, pd)) #first MLP
            self.pair_ff = nn.Sequential(nn.Linear(pd, pair_ff_dim), nn.ReLU(), nn.Linear(pair_ff_dim, pd)) #second MLP
            self.pair_norm1, self.pair_norm2 = nn.LayerNorm(pd), nn.LayerNorm(pd)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, p: torch.Tensor,
                allowed: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.node_norm1(x + self.drop(self.attn_out(self.attn(x, p, allowed))))
        x = self.node_norm2(x + self.drop(self.node_ff(x)))

        if self.pair_updates:
            B, N, D = x.shape
            msg_in = torch.cat([p,                                    # p_ij
                                p.transpose(1, 2),                    # p_ji
                                x[:, None, :, :].expand(B, N, N, D),  # x_j (sender)
                                x[:, :, None, :].expand(B, N, N, D)], # x_i (receiver)
                               dim=-1) # (B,N,N,2Dp+2D)
            p = self.pair_norm1(p + self.drop(self.pair_msg(msg_in)))
            p = self.pair_norm2(p + self.drop(self.pair_ff(p)))
        return x, p


class RelationalTransformer(nn.Module):
    """A stack of RT layers: (x, p) -> (x, p).

    pair_dim: width Dp of the pair states (default None = same as dim). The pair
              states have N^2 entries, so a smaller pair_dim is the main lever
              for reducing memory.

    Masks (both optional):
        node_mask: (B, N) bool, True for real nodes. Use it when batching graphs
                   of different sizes padded to the same N. Padded nodes are
                   never attended to; their own outputs are meaningless, so
                   mask them out of the loss.
        attn_mask: (B, N, N) bool, True where receiver i may attend to sender j,
                   e.g. the adjacency matrix for a local (PGN-like) variant.
                   The default None gives full attention, as in the original RT.
        Self-attention (the diagonal) is always allowed, so no row is empty.
    """

    def __init__(self, dim: int = 192, num_heads: int = 12, num_layers: int = 3,
                 node_ff_dim: int = 32, pair_msg_dim: int = 16, pair_ff_dim: int = 8,
                 dropout: float = 0.0, pair_updates: bool = True,
                 pair_dim: Optional[int] = None):
        super().__init__()
        self.pair_dim = dim if pair_dim is None else pair_dim
        self.layers = nn.ModuleList([
            RTLayer(dim, num_heads, node_ff_dim, pair_msg_dim, pair_ff_dim, dropout, pair_updates,
                    pair_dim=self.pair_dim)
            for _ in range(num_layers)
        ])

    @staticmethod
    def _allowed(B: int, N: int, device, node_mask=None, attn_mask=None):
        if node_mask is None and attn_mask is None:
            return None
        allowed = torch.ones(B, N, N, dtype=torch.bool, device=device)
        if node_mask is not None:
            allowed = allowed & node_mask[:, None, :]
        if attn_mask is not None:
            allowed = allowed & attn_mask.bool()
        return allowed | torch.eye(N, dtype=torch.bool, device=device)

    def forward(self, x: torch.Tensor, p: torch.Tensor,
                node_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        allowed = self._allowed(B, N, x.device, node_mask, attn_mask)
        for layer in self.layers:
            x, p = layer(x, p, allowed)
        return x, p


if __name__ == '__main__':
    # Smoke test: random graphs of different sizes padded to N = 6,
    # with pair states narrower than node states.
    B, N, D, Dp = 3, 6, 64, 16
    model = RelationalTransformer(dim=D, num_heads=4, num_layers=2, pair_dim=Dp)
    x, p = torch.randn(B, N, D), torch.randn(B, N, N, Dp)
    sizes = torch.tensor([6, 4, 5])
    node_mask = torch.arange(N)[None, :] < sizes[:, None]
    x_out, p_out = model(x, p, node_mask=node_mask)
    print(x_out.shape, p_out.shape, bool(torch.isfinite(x_out).all()))