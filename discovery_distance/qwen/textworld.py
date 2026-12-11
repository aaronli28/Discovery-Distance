"""The reaction world and the inventing corpus written as text for Qwen2.5 (paper Sec. 4 and App. B
"Qwen2.5"; Sec. 5 and App. D).

The world, the corpus process P_*, the questions and the verifier are those of `reaction.world` and
`invention.world`; text is only a rendering:

    world tokens --render--> text --(LM)--> text --parse--> world tokens --world.verify--> success

Example document (question, then a P_* solution that declares a shortcut):

    Task: from 3072 to 5170 in at most 5 steps.
    Define alpha as: stir, shake, grind.
    Path: 3072, alpha: stir 4072 then shake 4172 then grind 4171, spin 4170.

* mixture (4 species, counts 0..9)  -> four digits "3072" (Qwen splits digits: one token per digit)
* basic reaction (8)                -> stir shake grind rinse press spin soak sift (one token each);
                                       neutral verbs, so which species and sign each moves is learned from
                                       the corpus
* shortcut symbol (4)               -> alpha beta gamma delta (one token each)
* DEF m o_x o_y [o_z] SEP           -> first line "Define {m} as: {o_x}, {o_y}[, {o_z}].\n"
* solution steps                    -> "Path: {s}", then ", {o} {S}" per basic step and
                                       ", {m}: {o_x} {S1} then {o_y} {S2}[ then {o_z} {S3}]" per shortcut step
* EOS                               -> ".\n" closing the Path line

`parse` inverts `render`; anything off-grammar becomes PAD, which the verifier scores as malformed.

    python -m discovery_distance.qwen.textworld --size 0.5B [--corpus inventing]   # tokenizer self-test
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..invention.world import DEBUT_STEPS_QWEN, TYPE_FAMILY, InventingConfig, InventingSampler, InventingWorld
from ..reaction.world import EOS, N_SYMBOLS, PAD, SEP, CorpusSampler, ReactionConfig, ReactionWorld

OPS = ["stir", "shake", "grind", "rinse", "press", "spin", "soak", "sift"]
SYMBOLS = ["alpha", "beta", "gamma", "delta"]
TRACE_LEN = 200          # world-token buffer handed to the verifier (the longest legal solution is ~140)


def make_world(corpus: str | None = None, split_seed: int = 0):
    """The reaction world (corpus None) or the inventing world with a Qwen-schedule corpus."""
    if corpus is None:
        return ReactionWorld(ReactionConfig())
    return InventingWorld(InventingConfig(split_seed=split_seed, corpus=corpus, debut_steps=DEBUT_STEPS_QWEN))


def corpus_sampler(world, seed: int):
    """The world's own training-document sampler: `document(step) -> (s, t, solution tokens)`."""
    return InventingSampler(world, seed) if isinstance(world, InventingWorld) else CorpusSampler(world, seed)


@dataclass
class DefLines:
    """Every possible DEF line as text, in `world.def_lines()` order."""
    text: list
    shortcut: np.ndarray      # declared shortcut id, -2 if the reactions form no shortcut
    canonical: np.ndarray     # reactions in the shortcut's canonical order
    symbol: np.ndarray


class TextWorld:
    def __init__(self, world):
        self.w = world
        self.d = world.cfg.d
        assert len(OPS) == 2 * self.d and len(SYMBOLS) == N_SYMBOLS and world.cfg.V == 10
        self.op_index = {s: i for i, s in enumerate(OPS)}
        self.symbol_index = {s: i for i, s in enumerate(SYMBOLS)}

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def mixture(S) -> str:
        return "".join(str(int(v)) for v in S)

    def query(self, s, t) -> str:
        return f"Task: from {self.mixture(s)} to {self.mixture(t)} in at most {self.w.cfg.K} steps.\n"

    def def_line(self, symbol: int, ops) -> str:
        return f"Define {SYMBOLS[symbol]} as: " + ", ".join(OPS[r] for r in ops) + ".\n"

    def render(self, s, toks) -> str:
        """World solution tokens (after the query, ending with EOS) -> text."""
        w, d, i, out = self.w, self.d, 0, ""
        shortcut_ops = None
        if toks[0] == w.DEF:
            j, shortcut_ops = 2, []
            while toks[j] != SEP:
                shortcut_ops.append(toks[j] - w.op_token(0))
                j += 1
            out += self.def_line(toks[1] - w.symbol_token(0), shortcut_ops)
            i = j + 1
        out += "Path: " + self.mixture(s)
        while toks[i] != EOS:
            tk = toks[i]
            if w.op_token(0) <= tk < w.op_token(2 * d):
                S = [toks[i + 1 + k] - w.count_token(k, 0) for k in range(d)]
                out += f", {OPS[tk - w.op_token(0)]} {self.mixture(S)}"
                i += 1 + d
            else:                    # shortcut step: m o S o S [o S]
                m, i, parts = tk - w.symbol_token(0), i + 1, []
                for _ in shortcut_ops:
                    S = [toks[i + 1 + k] - w.count_token(k, 0) for k in range(d)]
                    parts.append(f"{OPS[toks[i] - w.op_token(0)]} {self.mixture(S)}")
                    i += 1 + d
                out += f", {SYMBOLS[m]}: " + " then ".join(parts)
        return out + ".\n"

    def document(self, s, t, solution) -> str:
        return self.query(s, t) + self.render(s, solution)

    # ------------------------------------------------------------------ parsing (inverse of render)
    _DEF = re.compile(r"Define ([a-z]+) as: ([a-z, ]+)\.\n")
    _MIX = re.compile(r"[0-9]{4}")

    def _mixture_tokens(self, x):
        if not self._MIX.fullmatch(x):
            return None
        return [self.w.count_token(k, int(ch)) for k, ch in enumerate(x)]

    def parse(self, text, s) -> list:
        """Generated text (after the query) -> world tokens for the verifier. Off-grammar -> PAD."""
        w, out = self.w, []
        if text.startswith("Define"):
            mt = self._DEF.match(text)
            if not mt or mt.group(1) not in self.symbol_index:
                return [w.DEF, PAD]
            ops = mt.group(2).split(", ")
            if not all(o in self.op_index for o in ops):
                return [w.DEF, PAD]
            # the verifier itself rejects 1 or more than max_size reactions (no SEP where it expects one)
            out += [w.DEF, w.symbol_token(self.symbol_index[mt.group(1)])]
            out += [w.op_token(self.op_index[o]) for o in ops] + [SEP]
            text = text[mt.end():]
        head = "Path: " + self.mixture(s)
        if not text.startswith(head):
            return out + [PAD]
        line = text[len(head):].split("\n", 1)[0]
        end = line.endswith(".")
        if end:
            line = line[:-1]
        if line and not line.startswith(", "):
            return out + [PAD]
        for item in (line[2:].split(", ") if line else []):
            p = item.split(" ")
            if len(p) == 2 and p[0] in self.op_index:
                mx = self._mixture_tokens(p[1])
                if mx is None:
                    return out + [PAD]
                out += [w.op_token(self.op_index[p[0]])] + mx
            elif len(p) >= 3 and p[0].endswith(":") and p[0][:-1] in self.symbol_index:
                out.append(w.symbol_token(self.symbol_index[p[0][:-1]]))
                for part in " ".join(p[1:]).split(" then "):
                    q = part.split(" ")
                    if len(q) != 2 or q[0] not in self.op_index or self._mixture_tokens(q[1]) is None:
                        return out + [PAD]
                    out += [w.op_token(self.op_index[q[0]])] + self._mixture_tokens(q[1])
            else:
                return out + [PAD]
        if end:
            out.append(EOS)
        return out

    def verify_texts(self, s, t, texts):
        """The world's verifier on generated texts: (success, shortcut, steps, status) arrays."""
        T = np.full((len(texts), TRACE_LEN), PAD, dtype=np.int64)
        for j, x in enumerate(texts):
            p = self.parse(x, s)[:TRACE_LEN]
            T[j, :len(p)] = p
        return self.w.verify(s, t, T)

    # ------------------------------------------------------------------ DEF lines and the few-shot prompt
    def def_lines(self) -> DefLines:
        """All 2,304 DEF lines (2..3 reactions in every order x 4 symbols) as text."""
        w, text, shortcut, canonical, symbol = self.w, [], [], [], []
        for toks, c, canon in w.def_lines():
            m = toks[1] - w.symbol_token(0)
            text.append(self.def_line(m, [x - w.op_token(0) for x in toks[2:-1]]))
            shortcut.append(c), canonical.append(canon), symbol.append(m)
        return DefLines(text, np.array(shortcut), np.array(canonical), np.array(symbol))

    def corpus_questions(self):
        """The base and combinational training questions."""
        w = self.w
        if isinstance(w, InventingWorld):
            return w.train_base, w.train_comb
        nb = int(w.cfg.n_train * w.cfg.frac_base)
        return w.train_pairs[:nb], w.train_pairs[nb:]

    def fewshot_prompt(self, n_base=3, n_comb=5, seed=0) -> str:
        """Step-0 prompt: corpus documents (training questions, fresh P_* solutions), shuffled, blank-line
        separated. Every DEF in it is a shortcut the corpus uses; for the inventing world the prompt depends
        on the split seed only, not on the corpus."""
        rng = np.random.default_rng(seed)
        base, comb = self.corpus_questions()
        ex = ([base[i] for i in rng.choice(len(base), n_base, replace=False)]
              + [comb[i] for i in rng.choice(len(comb), n_comb, replace=False)])
        out = ""
        for k in rng.permutation(len(ex)):
            s, t = ex[k]
            out += self.document(s, t, self.w.sample_pstar(s, t, rng)) + "\n"
        return out


def selftest(tw: TextWorld, tok=None, n=2000, step=10 ** 6) -> list:
    """Round-trip, verifier and (with a tokenizer) tokenisation checks; returns the failed checks.

    Training documents are drawn at `step` (in the inventing corpus every batch is in use by then); every
    gap question is solved with each solving shortcut of its own family under every symbol."""
    w, fails = tw.w, []
    rng = np.random.default_rng(1)
    sampler = corpus_sampler(w, seed=1)
    for _ in range(n):
        s, t, sol = sampler.document(step)
        txt = tw.render(s, sol)
        if tw.parse(txt, s) != list(sol) or not tw.verify_texts(s, t, [txt])[0][0]:
            fails.append(f"train document {s}->{t}")
        if tok is not None:
            parts = [tw.query(s, t)] + [x + "\n" for x in txt.split("\n")[:-1]]
            if tok.encode(tw.query(s, t) + txt) != sum((tok.encode(p) for p in parts), []):
                fails.append(f"line boundaries do not tokenise independently: {s}->{t}")
    for typ, questions in w.test.items():
        for s, t in questions:
            sol = w.sample_pstar(s, t, rng)
            txt = tw.render(s, sol)
            solved = bool(tw.verify_texts(s, t, [txt])[0][0])
            if tw.parse(txt, s) != list(sol) or solved != (typ in ("base", "comb")):
                fails.append(f"P_* on {typ} {s}->{t}")
            if typ.startswith("gap"):
                cs = (w.solving_set_family(s, t, TYPE_FAMILY[typ]) if isinstance(w, InventingWorld)
                      else w.solving_set(s, t))
                for c in cs:
                    for m in range(N_SYMBOLS):
                        sol = w.render(s, c, m, w._steps(c, np.array(t) - np.array(s)))
                        txt = tw.render(s, sol)
                        if tw.parse(txt, s) != list(sol) or not tw.verify_texts(s, t, [txt])[0][0]:
                            fails.append(f"{typ} solved with shortcut {c} {s}->{t}")
    lines = tw.def_lines()
    if len(set(lines.text)) != len(lines.text):
        fails.append("DEF line texts not distinct")
    s0, _ = w.test["gap"][0]
    for x, (toks, _, _) in zip(lines.text, w.def_lines()):
        if tw.parse(x + "Path: " + tw.mixture(s0) + ".\n", s0)[:-1] != toks:
            fails.append(f"DEF line does not parse back: {x!r}")
    s, t = w.test["comb"][0]
    bad = ["Define alpha as: stir.\nPath: " + tw.mixture(s) + ".\n", "Path: 0000, stir 1000.\n",
           "Define omega as: stir, shake.\n", "Path: " + tw.mixture(s) + ", alpha: stir 1111.\n", "hello"]
    if tw.verify_texts(s, t, bad)[0].any():
        fails.append("malformed text accepted")
    if tok is not None:
        ids = [tok.encode(" " + x) for x in OPS + SYMBOLS]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
            fails.append("reaction and symbol names are not distinct single tokens")
    return fails


def main():
    import argparse

    from .lm import SIZES, load_tokenizer
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--corpus", default=None, choices=["fixed", "inventing", "varied"],
                    help="inventing world corpus; omit for the reaction world")
    ap.add_argument("--n", type=int, default=5000, help="training documents to check")
    args = ap.parse_args()
    tok = load_tokenizer(args.size)
    tw = TextWorld(make_world(args.corpus))
    fails = selftest(tw, tok, n=args.n)
    s, t = tw.w.test["comb"][0]
    print(tw.document(s, t, tw.w.sample_pstar(s, t, np.random.default_rng(0))))
    print(len(tok.encode(tw.fewshot_prompt())), "few-shot prompt tokens")
    print("SELFTEST", "PASS" if not fails else f"FAIL ({len(fails)}): {fails[:5]}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
