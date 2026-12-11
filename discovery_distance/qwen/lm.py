"""Qwen2.5 model handling for the text worlds (paper Sec. 4 "Qwen2.5", Sec. 5; App. B and D).

* pinned base models, checkpoints stored as bf16 deltas over the bf16 base weights, embeddings frozen
  (tied at 0.5B-3B; at 7B both the input and the output embedding);
* `Sampler`: batched sampling with a shared-prefix KV cache, optionally after a forced first line;
* `seq_log2p`: exact teacher-forced log2-probabilities of many continuations of one prefix;
* `scan_trie`: log2 P of every DEF line and, per truncated decoder (top-p, min-p), whether every token of
  the line survives the truncation, computed on the token trie of the lines.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from ..common.sampling import DEVICE

LN2 = math.log(2)
SIZES = {
    "0.5B": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "1.5B": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "3B": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "7B": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
}
TOPP = [0.9, 0.95, 0.99]
MINP = [0.02, 0.05, 0.1]
_DEVICE_MAP = {"device_map": DEVICE} if DEVICE == "cuda" else {}   # load weights straight to the GPU


def load_tokenizer(size: str):
    model_id, revision = SIZES[size]
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def load_base(size: str, dtype=torch.float32):
    model_id, revision = SIZES[size]
    return AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype, **_DEVICE_MAP).to(DEVICE)


def trainable_parameters(model) -> list:
    """Freeze the embeddings and return the (name, parameter) pairs left to train: every transformer block
    and the final norm. With untied embeddings (7B) the output embedding is frozen too."""
    tied = model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert tied == bool(model.config.tie_word_embeddings), "embedding tie status does not match the config"
    model.model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def apply_delta(model, delta: dict):
    """Add a checkpoint's bf16 delta to a fp32 base model in place (the base weights are bf16, so base + delta
    is exact up to the delta's own rounding)."""
    sd = model.state_dict()
    missing = [k for k in delta if k not in sd]
    assert not missing, f"delta keys not in the model: {missing[:3]}"
    with torch.no_grad():
        for k, dv in delta.items():
            sd[k].add_(dv.to(sd[k].device).float())


def load_checkpoint(size: str, path: str | None):
    """(fp32 model, checkpoint metadata): the base model plus the delta at `path` (None: the base model)."""
    model = load_base(size, torch.float32)
    meta = None
    if path is not None:
        meta = torch.load(path, map_location=DEVICE if DEVICE == "cuda" else "cpu", weights_only=False)
        assert meta["size"] == size, f"checkpoint is for Qwen2.5-{meta['size']}"
        apply_delta(model, meta.pop("delta"))
    return model.eval(), meta


def sampling_copy(size: str, model32, dtype=torch.bfloat16):
    """A copy of a fp32 model in `dtype` for fast sampling."""
    if dtype == torch.float32:
        return model32
    m = load_base(size, dtype)
    m.load_state_dict({k: v.to(dtype) for k, v in model32.state_dict().items()})
    return m.eval()


def memory_gb() -> dict:
    if DEVICE == "cuda":
        return dict(cuda_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if DEVICE == "mps":
        return dict(mps_driver_gb=torch.mps.driver_allocated_memory() / 2 ** 30)
    return {}


# ---------------------------------------------------------------------------------- KV-cache helpers
def _kv_elements_per_token(model) -> int:
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * head_dim


def _rows_for(model, ctx_len, budget_gb, cap=512):
    """Batch rows such that the expanded KV cache stays within budget_gb."""
    b = next(model.parameters()).element_size()
    return int(max(16, min(cap, budget_gb * 2 ** 30 / (_kv_elements_per_token(model) * b * max(ctx_len, 1)))))


@torch.no_grad()
def _prefill(model, prefix):
    cache = DynamicCache()
    out = model(input_ids=torch.tensor([prefix], device=DEVICE), past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers], out.logits[0, -1].float()


def _cache_from(kv, n):
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous(), i)
    return c


def _gather_kv(kv, idx):
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k.index_select(0, idx), v.index_select(0, idx), i)
    return c


# ---------------------------------------------------------------------------------- sampling
class Sampler:
    """Samples continuations of a prefix (plus an optional equal-length forced chunk per row). A solution
    ends with the newline closing its Path line: the second newline if it starts with "Define", else the
    first. Rows per batch keep the expanded KV cache within `kv_budget_gb`; the batch size fixes how the
    random stream is consumed, so it is part of a run's settings."""

    def __init__(self, model, tok, kv_budget_gb=4.0):
        self.model, self.tok, self.kv_budget_gb = model, tok, kv_budget_gb
        nl = np.zeros(max(len(tok), model.config.vocab_size), bool)
        for i in range(len(tok)):
            nl[i] = "\n" in tok.decode([i])
        self.newline = torch.tensor(nl, device=DEVICE)
        self.define_id = tok.encode("Define")[0]

    @torch.no_grad()
    def sample(self, prefix, n, forced=None, max_new=160, temp=1.0):
        kv, last = _prefill(self.model, prefix)
        flen = len(forced[0]) if forced is not None else 0
        bs = _rows_for(self.model, len(prefix) + flen + max_new, self.kv_budget_gb)
        texts = []
        for s in range(0, n, bs):
            b = min(bs, n - s)
            cache = _cache_from(kv, b)
            if forced is not None and flen:
                f = torch.tensor(forced[s:s + b], device=DEVICE)
                logits = self.model(input_ids=f, past_key_values=cache, use_cache=True,
                                    logits_to_keep=1).logits[:, -1].float()
                first_is_def = torch.tensor([r[0] == self.define_id for r in forced[s:s + b]], device=DEVICE)
                nl = self.newline[f].sum(1)
            else:
                f, first_is_def = None, None
                logits = last[None].expand(b, -1)
                nl = torch.zeros(b, dtype=torch.long, device=DEVICE)
            out = []
            done = torch.zeros(b, dtype=torch.bool, device=DEVICE)
            for _ in range(max_new):
                nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1)[:, 0]
                out.append(nxt)
                if first_is_def is None:
                    first_is_def = nxt == self.define_id
                nl = nl + self.newline[nxt].long()
                done |= (nl >= 2) | ((nl >= 1) & ~first_is_def)
                if bool(done.all()):
                    break
                logits = self.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True).logits[:, -1].float()
            G = torch.stack(out, 1).cpu().numpy()
            for j in range(b):
                pre = self.tok.decode(forced[s + j]) if f is not None else ""
                texts.append(pre + self.tok.decode(G[j]))
            del cache
        return texts


# ---------------------------------------------------------------------------------- teacher forcing
@torch.no_grad()
def seq_log2p(model, prefix, conts):
    """log2 P(cont | prefix) for many token-list continuations (exact, teacher forcing)."""
    kv, last = _prefill(model, prefix)
    lp_last = torch.log_softmax(last, -1)
    out = np.zeros(len(conts))
    groups = defaultdict(list)
    for i, c in enumerate(conts):
        groups[len(c)].append(i)
    for L, idx in groups.items():
        b = max(4, min(_rows_for(model, len(prefix) + L, 1.0, 256), int(2 ** 28 / (L * model.config.vocab_size * 4))))
        for s in range(0, len(idx), b):
            ii = idx[s:s + b]
            x = torch.tensor([conts[i] for i in ii], device=DEVICE)
            cache = _cache_from(kv, len(ii))
            lg = model(input_ids=x, past_key_values=cache, use_cache=True).logits[:, :-1].float()
            lp = (lg.gather(2, x[:, 1:, None])[..., 0] - torch.logsumexp(lg, -1)).sum(1)
            del lg, cache
            out[ii] = (lp + lp_last[x[:, 0]]).cpu().numpy() / LN2
    return out


def _edge_stats(logits, rows, toks, E=256):
    """logits (R, V) fp32; edges (rows[i], toks[i]). Returns log p (nats), mass strictly above, p / max p."""
    lse = torch.logsumexp(logits, -1)
    r = torch.tensor(rows, device=logits.device)
    c = torch.tensor(toks, device=logits.device)
    lp = logits[r, c] - lse[r]
    lmax = logits.max(-1).values - lse
    p = torch.softmax(logits, -1)
    pc = p[r, c]
    above = torch.empty(len(rows), device=logits.device)
    for s in range(0, len(rows), E):
        pr = p.index_select(0, r[s:s + E])
        above[s:s + E] = (pr * (pr > pc[s:s + E, None])).sum(-1)
    ratio = torch.exp(lp - lmax[r])
    return lp.cpu().numpy(), above.cpu().numpy(), ratio.cpu().numpy()


@torch.no_grad()
def scan_trie(model, prefix, conts, budget_gb=2.0):
    """log2 P(cont | prefix) for short continuations (DEF lines) and, per decoder, whether every token of the
    continuation survives truncation: top-p keeps a token iff the mass strictly above it is < p; min-p keeps
    tokens with probability >= p x the largest. Every distinct prefix of the continuation set is forwarded
    once (one trie level at a time, reusing the parent's KV rows). Continuations are split into groups that
    share their first g tokens, with g the smallest value keeping one level's KV rows within budget_gb (speed
    and memory only). Returns (log2p array, dict decoder -> bool array)."""
    kv0, last = _prefill(model, prefix)
    n = len(conts)
    conts = [tuple(c) for c in conts]
    bpt = _kv_elements_per_token(model) * next(model.parameters()).element_size()
    maxlen = max(map(len, conts))
    ctx = len(prefix) + maxlen
    edge = {}   # (node, child token) -> (lp, above, ratio)
    children = defaultdict(set)
    for c in conts:
        for d in range(len(c)):
            children[c[:d]].add(c[d])
    children = {u: sorted(v) for u, v in children.items()}

    def add_edges(logits, nodes):
        rows = [i for i, u in enumerate(nodes) for _ in children[u]]
        toks = [t for u in nodes for t in children[u]]
        lp, ab, ra = _edge_stats(logits, rows, toks)
        for j, (i, t) in enumerate(zip(rows, toks)):
            edge[(nodes[i], t)] = (lp[j], ab[j], ra[j])

    def kept_width(groups):   # most internal nodes at one depth whose KV rows are kept, within a group
        return max((len({c[:d] for c in g if len(c) > d + 1}) for g in groups.values() for d in range(1, maxlen)),
                   default=0)

    add_edges(last[None], [()])
    for gl in range(1, maxlen + 1):
        groups = defaultdict(list)
        for c in conts:
            groups[c[:gl]].append(c)
        if kept_width(groups) * ctx * bpt <= budget_gb * 2 ** 30:
            break
    R = max(1, int(budget_gb * 2 ** 30 / (ctx * bpt)))
    for g in groups.values():
        level_kv, row_of = kv0, {(): 0}
        for d in range(1, maxlen):
            nodes = sorted({c[:d] for c in g if len(c) > d})          # internal nodes at depth d
            if not nodes:
                break
            keep_next = any(len(c) > d + 1 for c in g)
            pidx = torch.tensor([row_of[u[:-1]] for u in nodes], device=DEVICE)
            toks = torch.tensor([u[-1] for u in nodes], device=DEVICE)
            new_kv = []
            for s in range(0, len(nodes), R):
                cache = _gather_kv(level_kv, pidx[s:s + R])
                lg = model(input_ids=toks[s:s + R, None], past_key_values=cache, use_cache=True).logits[:, -1].float()
                add_edges(lg, nodes[s:s + R])
                del lg
                if keep_next:
                    new_kv.append([(layer.keys, layer.values) for layer in cache.layers])
                del cache
            if not keep_next:
                break
            level_kv = ([(torch.cat([ch[i][0] for ch in new_kv]), torch.cat([ch[i][1] for ch in new_kv]))
                         for i in range(len(new_kv[0]))] if len(new_kv) > 1 else new_kv[0])
            row_of = {u: i for i, u in enumerate(nodes)}
            del new_kv
    out = np.zeros(n)
    keep = {f"topp{t}": np.ones(n, bool) for t in TOPP} | {f"minp{m}": np.ones(n, bool) for m in MINP}
    for i, c in enumerate(conts):
        for d in range(len(c)):
            lp, ab, ra = edge[(c[:d], c[d])]
            out[i] += lp
            for t in TOPP:
                keep[f"topp{t}"][i] &= bool(ab < t)
            for m in MINP:
                keep[f"minp{m}"][i] &= bool(ra >= m)
    return out / LN2, keep
