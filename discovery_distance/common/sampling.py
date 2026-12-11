"""Sampling and teacher forcing for the from-scratch models.

`generate` draws continuations with a KV cache; `seq_log2p` scores many continuations of one
prefix exactly (teacher forcing). Both accept a sampling temperature, so the same code measures
the tempered decoders of Corollary 6.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict

import numpy as np
import torch

PAD, EOS = 0, 2
LN2 = math.log(2)


def default_device() -> str:
    """`DD_DEVICE` if set, else CUDA, else Apple MPS, else CPU."""
    if os.environ.get("DD_DEVICE"):
        return os.environ["DD_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = default_device()


@torch.no_grad()
def generate(model, prefixes, max_new, temp=1.0, device=DEVICE):
    """Sample continuations of equal-length prefixes (LongTensor (n, P)).

    Returns an int64 array (n, max_new) padded with PAD after EOS. temp=0 decodes greedily.
    """
    x = prefixes.to(device)
    n = x.shape[0]
    done = torch.zeros(n, dtype=torch.bool, device=device)
    out = []
    logits, cache = model.prefill(x)
    for i in range(max_new):
        logits = logits.float()
        if temp == 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt)
        done |= nxt == EOS
        if bool(done.all()) or i == max_new - 1:
            break
        logits, cache = model.step(nxt, cache)
    G = torch.stack(out, 1).cpu().numpy()
    if G.shape[1] < max_new:
        G = np.concatenate([G, np.full((n, max_new - G.shape[1]), PAD)], 1)
    return G


@torch.no_grad()
def seq_log2p(model, prefix, conts, temp=1.0, device=DEVICE, bs=2048):
    """log2 P_M(cont | prefix) for every continuation in `conts` (lists of token ids).

    Continuations are batched by length; `temp` scores the tempered next-token distributions.
    """
    out = np.zeros(len(conts))
    by_len = defaultdict(list)
    for i, c in enumerate(conts):
        by_len[len(c)].append(i)
    for idx in by_len.values():
        for s in range(0, len(idx), bs):
            ii = idx[s:s + bs]
            x = torch.tensor([prefix + conts[i] for i in ii], device=device)
            lp = torch.log_softmax(model(x)[:, :-1].float() / temp, -1)
            tok = lp.gather(2, x[:, 1:, None])[..., 0][:, len(prefix) - 1:]
            out[ii] = tok.sum(1).cpu().numpy() / LN2
    return out


@torch.no_grad()
def seq_log2p_full(model, seqs, prefix_len, device=DEVICE, bs=1024):
    """log2 P_M(seq[prefix_len:] | seq[:prefix_len]) for full sequences with different prefixes."""
    out = np.zeros(len(seqs))
    by_len = defaultdict(list)
    for i, c in enumerate(seqs):
        by_len[len(c)].append(i)
    for idx in by_len.values():
        for s in range(0, len(idx), bs):
            ii = idx[s:s + bs]
            x = torch.tensor([seqs[i] for i in ii], device=device)
            lp = torch.log_softmax(model(x)[:, :-1].float(), -1)
            tok = lp.gather(2, x[:, 1:, None])[..., 0][:, prefix_len - 1:]
            out[ii] = tok.sum(1).cpu().numpy() / LN2
    return out


@torch.no_grad()
def next_token_probs(model, prefixes, device=DEVICE):
    """Next-token distributions for a batch of equal-length prefixes."""
    x = torch.as_tensor(np.asarray(prefixes), device=device)
    return torch.softmax(model(x)[:, -1].float(), -1).cpu().numpy()
