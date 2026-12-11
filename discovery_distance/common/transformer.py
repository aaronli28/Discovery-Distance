"""The small decoder-only transformers trained from scratch in both synthetic worlds.

Every block mixes each position with the previous one through a learned causal token shift,
then applies causal self-attention and an MLP. The two query slots (start and target) get a
role embedding. The graph world uses no positional embedding (`GraphGPT`). The reaction world
adds learned absolute positions (`ReactionGPT`): there the next step depends on the latest
mixture, written d tokens back, which needs recency.

Both models support KV-cached incremental decoding (`prefill` + `step`), used by
`discovery_distance.common.sampling.generate`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

Q_TOKEN = 3      # the query marker shared by both worlds (PAD, BOS, EOS, Q, F, SEP = 0..5)
MAX_POS = 160    # longest sequence the reaction-world model is trained or evaluated on


@dataclass
class GPTConfig:
    vocab_size: int
    d: int = 256
    n_layer: int = 4
    n_head: int = 8
    mlp_mult: int = 4
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d)
        self.shift = nn.Linear(c.d, c.d, bias=False)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.proj = nn.Linear(c.d, c.d, bias=False)
        self.ln2 = nn.LayerNorm(c.d)
        self.mlp = nn.Sequential(nn.Linear(c.d, c.mlp_mult * c.d), nn.GELU(), nn.Linear(c.mlp_mult * c.d, c.d))
        self.n_head = c.n_head
        self.dropout = c.dropout
        nn.init.zeros_(self.shift.weight)

    def forward(self, x, cache=None):
        """Full causal pass (cache=None) or one incremental step given the cache of earlier positions.

        Returns the block output and the cache extended by the new positions.
        """
        B, T, C = x.shape
        h = self.ln1(x)
        first_prev = cache["last_h"][:, None] if cache is not None else torch.zeros_like(h[:, :1])
        h_shifted = h + self.shift(torch.cat([first_prev, h[:, :-1]], 1))
        q, k, v = self.qkv(h_shifted).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            assert T == 1, "incremental decoding is one token at a time"
            k = torch.cat([cache["k"], k], 2)
            v = torch.cat([cache["v"], v], 2)
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x)), {"k": k, "v": v, "last_h": h[:, -1]}


class GPT(nn.Module):
    """Shared backbone. Subclasses decide how token positions are embedded."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d)
        self.role = nn.Embedding(3, c.d)  # 0 other, 1 query start, 2 query target
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.lnf = nn.LayerNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed(self, idx):
        raise NotImplementedError

    def embed_next(self, tok, t):
        """Embedding of a decoded token at position t (never a query slot)."""
        raise NotImplementedError

    def forward(self, idx):
        x = self.embed(idx)
        for blk in self.blocks:
            x, _ = blk(x)
        return self.head(self.lnf(x))

    def prefill(self, idx):
        """Full pass over a prefix; returns last-position logits and the KV cache."""
        x = self.embed(idx)
        caches = []
        for blk in self.blocks:
            x, c = blk(x)
            caches.append(c)
        return self.head(self.lnf(x[:, -1])), caches

    def step(self, tok, caches):
        """One incremental decoding step for a batch of tokens `tok` (shape (n,))."""
        x = self.embed_next(tok, caches[0]["k"].shape[2])
        new = []
        for blk, c in zip(self.blocks, caches):
            x, c2 = blk(x, c)
            new.append(c2)
        return self.head(self.lnf(x[:, -1])), new


class GraphGPT(GPT):
    """No positional embedding; positions 2 and 3 are the query entities when token 1 is Q."""

    def embed(self, idx):
        role = torch.zeros_like(idx)
        if idx.shape[1] > 3:
            is_query = (idx[:, 1] == Q_TOKEN).long()
            role[:, 2] = is_query
            role[:, 3] = 2 * is_query
        return self.tok(idx) + self.role(role)

    def embed_next(self, tok, t):
        return self.tok(tok)[:, None] + self.role.weight[0]


class ReactionGPT(GPT):
    """Learned absolute positions; the d start counts and d target counts get query roles."""

    def __init__(self, c: GPTConfig, n_species: int = 4):
        super().__init__(c)
        self.n_species = n_species
        self.pos = nn.Embedding(MAX_POS, c.d)
        nn.init.normal_(self.pos.weight, std=0.02)

    def embed(self, idx):
        T, d = idx.shape[1], self.n_species
        role = torch.zeros(T, dtype=torch.long, device=idx.device)
        role[2:2 + d] = 1
        role[2 + d:2 + 2 * d] = 2
        return self.tok(idx) + self.role(role)[None] + self.pos(torch.arange(T, device=idx.device))[None]

    def embed_next(self, tok, t):
        return self.tok(tok)[:, None] + self.role.weight[0] + self.pos.weight[t]
