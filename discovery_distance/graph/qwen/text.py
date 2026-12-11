"""The graph world (world seed 0, as XM3) rendered as text for Qwen2.5-0.5B (Appendix C, pretrained arm).

    python -m discovery_distance.graph.qwen.text      # tokenisation and round-trip self-test

The world, P_*, the questions and the verifier are those of `graph.world`, unchanged. Text is only a
rendering, and the round trip is exact:

    world tokens --render--> text --(LM)--> text --parse--> world tokens --GraphWorld.verify--> success

Example (query, then a solution with a shortcut):
    Task: from Alice to Bob in at most 4 steps.
    Define alpha as: take the parent, then the employer.
    Path: Alice, friend Carol, alpha: parent Dave then employer Bob.

Entities are 200 first names, relations six nouns and shortcut symbols four Greek letters; each is a
single Qwen2.5 token after a space (checked by `selftest`).
    DEF m rx ry         -> "Define {m} as: take the {rx}, then the {ry}.\n"
    basic step r Y      -> ", {r} {Y}"
    shortcut m rx Z ry Y -> ", {m}: {rx} {Z} then {ry} {Y}"
    EOS                 -> ".\n" (closes the Path line)
"""
from __future__ import annotations

import re

import numpy as np

from ..world import EOS, N_SPECIAL, N_SYMBOLS, PAD, GraphConfig, GraphWorld

MODEL_ID = "Qwen/Qwen2.5-0.5B"
RELATIONS = ["parent", "employer", "friend", "teacher", "neighbor", "doctor"]
SYMBOLS = ["alpha", "beta", "gamma", "delta"]
_NAME_POOL = """Alice Bob Carol Dave Emma Frank Grace Henry Ivy Jack Kate Leo Mia Nick Olivia Paul Quinn Ruth Sam Tom
Uma Victor Wendy Xavier Yara Zoe Adam Ben Chris Dan Eric Fred George Hugo Ian Jake Kevin Luke Max Ned Oscar Pete Ray
Steve Tim Vince Walt Amy Beth Cara Diana Ella Fiona Gina Hannah Iris Jane Kim Laura Lily Maria Nina Nora Paula Rita
Sara Tina Vera Anna Lisa Mary Julia Emily Sophie Chloe Lucy Alex Andrew Anthony Arthur Brian Bruce Carl Charles Colin
Craig David Dennis Derek Doug Edward Evan Gary Glen Greg Harry Howard Isaac Jason Jeff Jerry Jim Joe John Jon Jonathan
Jose Josh Juan Justin Keith Ken Kyle Larry Lewis Louis Marc Mario Martin Matt Michael Mike Neil Noah Oliver Patrick
Peter Phil Ralph Randy Rick Robert Roger Ryan Scott Sean Simon Stan Stuart Ted Terry Todd Tony Troy Tyler Wayne Alan
Albert Angela Ann Barbara Betty Brenda Carmen Carrie Cathy Cindy Claire Dana Debbie Donna Doris Elaine Ellen Erin Eva
Helen Holly Irene Jean Jenny Jessica Jill Joan Joyce Judy Julie Karen Kathy Kelly Laurie Linda Lori Lynn Marie Megan
Molly Monica Nancy Nicole Pam Peggy Rachel Rebecca Rosa Sally Sandra Sarah Sharon Sheila Shirley Sonia Stella Susan
Teresa Tracy Valerie Wanda Yvonne Abel Aaron Boris Caleb Dylan Felix Gavin Ivan Jared Kurt Lance Milo Omar Owen Pablo
Rex Silas Theo Wade Zack Ada Bella Cleo Daisy Edna Flora Greta Hazel Ines Jade Kara Lola Mona Nell Opal Pia Rhea Tess
Una Vivian""".split()
PARSE_LEN = 64           # verifier width for parsed texts


class TextWorld:
    def __init__(self, tok, seed=0):
        self.w = w = GraphWorld(GraphConfig(seed=seed))
        self.tok = tok
        names = [s for s in dict.fromkeys(_NAME_POOL) if len(tok.encode(" " + s)) == 1]
        reserved = set(RELATIONS) | set(SYMBOLS)
        names = [s for s in names if s.lower() not in reserved]
        assert len(names) >= w.cfg.n, len(names)
        self.names = names[:w.cfg.n]
        self.name_to_node = {s: i for i, s in enumerate(self.names)}
        self.rel_to_id = {s: i for i, s in enumerate(RELATIONS)}
        self.symbol_to_id = {s: i for i, s in enumerate(SYMBOLS)}
        self.off_r, self.off_n = N_SPECIAL, N_SPECIAL + w.cfg.R

    # ------------------------------------------------------------------ rendering
    def query(self, A, B) -> str:
        return f"Task: from {self.names[A]} to {self.names[B]} in at most {self.w.cfg.K} steps.\n"

    def def_line(self, c, m) -> str:
        rx, ry = self.w.shortcuts[c]
        return f"Define {SYMBOLS[m]} as: take the {RELATIONS[rx]}, then the {RELATIONS[ry]}.\n"

    def fact(self, u, i, upto_target=False) -> str:
        r, v = self.w.rel[u, i], self.w.succ[u, i]
        pre = f"Fact: the {RELATIONS[r]} of {self.names[u]} is"
        return pre if upto_target else pre + f" {self.names[v]}.\n"

    def render_solution(self, toks) -> str:
        """World solution tokens (after the query, ending in EOS) -> text."""
        w, i, out = self.w, 0, ""
        if toks[0] == w.DEF:
            m, rx, ry = toks[1] - w.DEF - 1, toks[2] - self.off_r, toks[3] - self.off_r
            out += f"Define {SYMBOLS[m]} as: take the {RELATIONS[rx]}, then the {RELATIONS[ry]}.\n"
            i = 4
        out += "Path: " + self.names[toks[i] - self.off_n]
        i += 1
        while toks[i] != EOS:
            t = toks[i]
            if t > w.DEF:
                m = t - w.DEF - 1
                rx, z = toks[i + 1] - self.off_r, toks[i + 2] - self.off_n
                ry, y = toks[i + 3] - self.off_r, toks[i + 4] - self.off_n
                out += f", {SYMBOLS[m]}: {RELATIONS[rx]} {self.names[z]} then {RELATIONS[ry]} {self.names[y]}"
                i += 5
            else:
                out += f", {RELATIONS[t - self.off_r]} {self.names[toks[i + 1] - self.off_n]}"
                i += 2
        return out + ".\n"

    # ------------------------------------------------------------------ parsing (inverse of render_solution)
    _DEF = re.compile(r"Define (\S+) as: take the (\S+), then the (\S+)\.\n")

    def parse(self, text) -> list:
        """Generated text (after the query) -> world tokens. Anything off-grammar becomes PAD (malformed);
        a missing final '.' means no EOS (fails)."""
        w, out = self.w, []
        if text.startswith("Define"):
            mt = self._DEF.match(text)
            if (not mt or mt.group(1) not in self.symbol_to_id or mt.group(2) not in self.rel_to_id
                    or mt.group(3) not in self.rel_to_id):
                return [w.DEF, PAD, PAD, PAD]
            out += [w.DEF, w.symbol_token(self.symbol_to_id[mt.group(1)]), self.off_r + self.rel_to_id[mt.group(2)],
                    self.off_r + self.rel_to_id[mt.group(3)]]
            text = text[mt.end():]
        if not text.startswith("Path: "):
            return out + [PAD]
        line = text[6:].split("\n", 1)[0]
        end = line.endswith(".")
        parts = (line[:-1] if end else line).split(", ")

        def node(s):
            return self.off_n + self.name_to_node[s] if s in self.name_to_node else PAD

        def rel(s):
            return self.off_r + self.rel_to_id[s] if s in self.rel_to_id else PAD

        out.append(node(parts[0]))
        for it in parts[1:]:
            p = it.split(" ")
            if len(p) == 2:
                out += [rel(p[0]), node(p[1])]
            elif len(p) == 6 and p[0].endswith(":") and p[0][:-1] in self.symbol_to_id and p[3] == "then":
                out += [w.symbol_token(self.symbol_to_id[p[0][:-1]]), rel(p[1]), node(p[2]), rel(p[4]), node(p[5])]
            else:
                out.append(PAD)
                return out
        if end:
            out.append(EOS)
        return out

    def verify_texts(self, A, B, texts):
        """GraphWorld.verify on parsed texts: (success, shortcut, steps, status)."""
        T = np.full((len(texts), PARSE_LEN), PAD, dtype=np.int64)
        for j, t in enumerate(texts):
            p = self.parse(t)[:PARSE_LEN]
            T[j, :len(p)] = p
        return self.w.verify(A, B, T)

    # ------------------------------------------------------------------ few-shot prompt (step 0)
    def fewshot_prompt(self, n_base=4, n_comb=4, seed=0) -> str:
        """Corpus examples (base and comb questions with P_* solutions) for the un-fine-tuned model."""
        rng = np.random.default_rng(seed)
        w = self.w
        base = [p for p in w.train_pairs if w.qtype[p] == "base"]
        comb = [p for p in w.train_pairs if w.qtype[p] == "comb"]
        examples = ([base[i] for i in rng.choice(len(base), n_base, replace=False)]
                    + [comb[i] for i in rng.choice(len(comb), n_comb, replace=False)])
        out = ""
        for k in rng.permutation(len(examples)):
            A, B = examples[k]
            out += self.query(A, B) + self.render_solution(w.sample_pstar(A, B, rng)) + "\n"
        return out


def selftest(tw: TextWorld, n=3000) -> dict:
    """Single-token names, round trips of P_* samples and supports, and stable tokenisation."""
    w, tok = tw.w, tw.tok
    rng = np.random.default_rng(1)
    words = tw.names + RELATIONS + SYMBOLS
    ids = [tok.encode(" " + s)[0] for s in words]
    idset = set(ids)
    roundtrip = tokenisation = 0
    for _ in range(n):
        A, B = w.train_pairs[rng.integers(len(w.train_pairs))]
        sol = w.sample_pstar(A, B, rng)
        text = tw.render_solution(sol)
        roundtrip += tw.parse(text) == list(sol)
        q = tw.query(A, B)
        joint = tok.encode(q + text)
        expected = 2 + sum(1 for t in sol if t not in (EOS, w.DEF))
        tokenisation += joint[:len(tok.encode(q))] == tok.encode(q) and sum(t in idset for t in joint) == expected
    support_ok = support_n = 0
    for pairs in w.test.values():
        for A, B in pairs[:30]:
            for _, sol in w.pstar_support(A, B)[:50]:
                support_n += 1
                support_ok += tw.parse(tw.render_solution(sol)) == list(sol)
    n_lines = len({tw.def_line(c, m) for c in range(len(w.shortcuts)) for m in range(N_SYMBOLS)})
    return dict(names_single_token=all(len(tok.encode(" " + s)) == 1 for s in words), ids_distinct=len(idset) == len(ids),
                roundtrip=roundtrip / n, tokenisation=tokenisation / n, support_roundtrip=support_ok / max(support_n, 1),
                def_lines_distinct=n_lines == len(w.shortcuts) * N_SYMBOLS)


if __name__ == "__main__":
    from .lm import load_tok
    tok = load_tok()
    tw = TextWorld(tok)
    print(selftest(tw))
    A, B = tw.w.test["comb"][0]
    print(tw.query(A, B) + tw.render_solution(tw.w.sample_pstar(A, B, np.random.default_rng(0))))
    print(len(tok.encode(tw.fewshot_prompt())), "few-shot tokens")
