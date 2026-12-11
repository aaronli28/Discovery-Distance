"""Language-model primitives for the graph world's Qwen2.5-0.5B arm (Appendix C).

`Sampler` draws continuations of one prompt with a shared-prefix KV cache (optionally after a forced
chunk per row) and stops a row when its solution text is complete; `seq_log2p` gives exact
teacher-forced log2-probabilities of many continuations of one prompt.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from ...common.sampling import DEVICE
from .text import MODEL_ID

LN2 = math.log(2)


def load_tok():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def load_model(path=None, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(path or MODEL_ID, dtype=dtype).to(DEVICE).eval()


@torch.no_grad()
def _prefill(model, prefix):
    cache = DynamicCache()
    out = model(input_ids=torch.tensor([prefix], device=DEVICE), past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers], out.logits[0, -1].float()


def _cache_from(kv, n):
    """A cache holding the shared prefix, expanded to n rows."""
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous(), i)
    return c


class Sampler:
    """Samples continuations of a prompt (+ an optional equal-length forced chunk per row)."""

    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        has_newline = np.zeros(max(len(tok), model.config.vocab_size), bool)
        for i in range(len(tok)):
            has_newline[i] = "\n" in tok.decode([i])
        self.has_newline = torch.tensor(has_newline, device=DEVICE)
        self.define_id = tok.encode("Define")[0]

    @torch.no_grad()
    def sample(self, prefix, n, forced=None, max_new=64, bs=512, temp=1.0):
        """Returns n decoded strings (forced text + generated text).

        A row is complete at the newline that closes its Path line: the second newline if the solution
        starts with a DEF line, else the first.
        """
        kv, last = _prefill(self.model, prefix)
        texts = []
        for s in range(0, n, bs):
            b = min(bs, n - s)
            cache = _cache_from(kv, b)
            if forced is not None and len(forced[0]):
                f = torch.tensor(forced[s:s + b], device=DEVICE)
                logits = self.model(input_ids=f, past_key_values=cache, use_cache=True,
                                    logits_to_keep=1).logits[:, -1].float()
                starts_with_def = torch.tensor([r[0] == self.define_id for r in forced[s:s + b]], device=DEVICE)
                newlines = self.has_newline[f].sum(1)
            else:
                f = None
                logits = last[None].expand(b, -1)
                starts_with_def = None
                newlines = torch.zeros(b, dtype=torch.long, device=DEVICE)
            out = []
            done = torch.zeros(b, dtype=torch.bool, device=DEVICE)
            for _ in range(max_new):
                nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1)[:, 0]
                out.append(nxt)
                if starts_with_def is None:
                    starts_with_def = nxt == self.define_id
                newlines = newlines + self.has_newline[nxt].long()
                done |= (newlines >= 2) | ((newlines >= 1) & ~starts_with_def)
                if bool(done.all()):
                    break
                logits = self.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True).logits[:, -1].float()
            G = torch.stack(out, 1).cpu().numpy()
            for j in range(b):
                pre = self.tok.decode(forced[s + j]) if f is not None else ""
                texts.append(pre + self.tok.decode(G[j]))
            del cache
        return texts


@torch.no_grad()
def seq_log2p(model, prefix, conts, bs=24):
    """log2 P(cont | prefix) for many token-list continuations (exact, teacher forcing)."""
    kv, last = _prefill(model, prefix)
    lp_last = torch.log_softmax(last, -1)
    out = np.zeros(len(conts))
    by_len = defaultdict(list)
    for i, c in enumerate(conts):
        by_len[len(c)].append(i)
    for idx in by_len.values():
        for s in range(0, len(idx), bs):
            ii = idx[s:s + bs]
            x = torch.tensor([conts[i] for i in ii], device=DEVICE)
            cache = _cache_from(kv, len(ii))
            lg = model(input_ids=x, past_key_values=cache, use_cache=True).logits[:, :-1]
            lp = (lg.gather(2, x[:, 1:, None])[..., 0].float() - torch.logsumexp(lg.float(), -1)).sum(1)
            del lg, cache
            out[ii] = (lp + lp_last[x[:, 0]]).cpu().numpy() / LN2
    return out
