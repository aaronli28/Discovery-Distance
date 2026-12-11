"""The reaction world (paper Section 4 and Appendix B).

A state is a mixture: the counts of d = 4 species, each in 0..V-1. There are 2d basic reactions,
each raising or lowering one species by 1; which reaction token does what is a hidden random
permutation that a model learns only from the corpus. A question asks to go from a start mixture s
to a target t within K = 5 steps. A written solution (a "paper") is

    BOS Q s_1..s_d t_1..t_d SEP [DEF m o_x o_y [o_z] SEP] step ... step EOS

where a basic step is `o_r S` (a reaction token and the full new mixture) and a shortcut step is
`m o_x S1 o_y S2 [o_z S3]` (every constituent reaction and intermediate mixture written out).
A shortcut step counts as one step against K.

Shortcuts. A shortcut is a multiset of 2-3 basic reactions that never moves a species both ways;
with d = 4 there are 120. The corpus process P_* only ever declares the known shortcuts. In the
paper's world the never-used ("new") family is every shortcut that moves both species A and B
(28 shortcuts; `held_out="pair"`). The robustness runs instead hold out every shortcut that touches
three distinct species (32 shortcuts; `held_out="triad"`).

Question types, by the shortest solution available:
    base  - K basic reactions suffice;
    comb  - a known shortcut brings it within K;
    gap   - only a never-used shortcut does.

P_* writes a uniformly random shortest solution in normal form: shortcut steps first, then the
basic reactions in uniformly random order, so log P_*(solution) is known exactly.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

PAD, BOS, EOS, Q, F, SEP = range(6)
N_SPECIAL = 6
N_SYMBOLS = 4            # shortcut names m0..m3

# verifier status codes
OK, WRONG_END, MALFORMED, INVALID_STATE, OVER_BUDGET = range(5)
STATUS = ["ok", "wrong_end", "malformed", "invalid_state", "over_budget"]


@dataclass
class ReactionConfig:
    d: int = 4                      # species
    V: int = 10                     # counts 0..V-1
    K: int = 5                      # step budget
    L_max: int = 10                 # largest number of basic reactions in a question
    max_size: int = 3               # largest shortcut
    held_out: str = "pair"          # "pair": shortcuts touching both species of held_out_pair; "triad"
    held_out_pair: tuple = (0, 1)
    n_train: int = 20000            # fixed list of training questions (a fresh solution is drawn each time)
    frac_base: float = 0.4
    n_test_per_type: int = 60
    seed: int = 0                   # world seed: reaction semantics and question split


class ReactionWorld:
    kind = "reaction"

    def __init__(self, cfg: ReactionConfig):
        self.cfg = cfg
        d = cfg.d
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(2 * d)
        self.op_species = np.array([p % d for p in perm])
        self.op_sign = np.array([1 if p < d else -1 for p in perm])
        self.op_effect = np.zeros((2 * d, d), dtype=np.int64)
        for r in range(2 * d):
            self.op_effect[r, self.op_species[r]] = self.op_sign[r]

        self.shortcuts = []          # sorted reaction multisets
        for k in range(2, cfg.max_size + 1):
            for combo in itertools.combinations_with_replacement(range(2 * d), k):
                if np.abs(self.op_effect[list(combo)].sum(0)).sum() == k:
                    self.shortcuts.append(tuple(combo))
        self.effect = np.array([self.op_effect[list(c)].sum(0) for c in self.shortcuts])
        self.shortcut_len = np.array([len(c) for c in self.shortcuts])
        if cfg.held_out == "pair":
            a, b = cfg.held_out_pair
            is_new = (self.effect[:, a] != 0) & (self.effect[:, b] != 0)
        elif cfg.held_out == "triad":
            is_new = (self.effect != 0).sum(1) >= 3
        else:
            raise ValueError(f"unknown held_out {cfg.held_out!r}")
        self.new = [int(i) for i in np.nonzero(is_new)[0]]
        self.known = [int(i) for i in np.nonzero(~is_new)[0]]
        self._by_effect = {tuple(v): i for i, v in enumerate(self.effect)}  # effects are unique
        self._classify_deltas()
        self._split(rng)

    # ------------------------------------------------------------------ tokens
    @property
    def vocab_size(self) -> int:
        return N_SPECIAL + 2 * self.cfg.d + self.cfg.d * self.cfg.V + 1 + N_SYMBOLS

    def op_token(self, r: int) -> int:
        return N_SPECIAL + r

    def count_token(self, species: int, value: int) -> int:
        return N_SPECIAL + 2 * self.cfg.d + species * self.cfg.V + value

    @property
    def DEF(self) -> int:
        return N_SPECIAL + 2 * self.cfg.d + self.cfg.d * self.cfg.V

    def symbol_token(self, i: int) -> int:
        return self.DEF + 1 + i

    def state_tokens(self, S) -> list:
        return [self.count_token(j, int(v)) for j, v in enumerate(S)]

    def query(self, s, t) -> list:
        return [BOS, Q] + self.state_tokens(s) + self.state_tokens(t) + [SEP]

    @property
    def query_len(self) -> int:
        return 3 + 2 * self.cfg.d

    @property
    def max_new(self) -> int:
        """Generation budget: a full-budget shortcut solution plus slack."""
        c = self.cfg
        return (3 + c.max_size) + c.K * (1 + c.max_size * (1 + c.d)) + 2 * (1 + c.d) + 1

    def def_tokens(self, c, symbol: int = 0, order=None) -> list:
        """The DEF line declaring shortcut c (canonical order unless `order` gives the reactions)."""
        ops = self.shortcuts[c] if order is None else order
        return [self.DEF, self.symbol_token(symbol)] + [self.op_token(r) for r in ops] + [SEP]

    def def_lines(self) -> list:
        """Every possible DEF line: (tokens, shortcut id or -2 if no shortcut, canonical order?).

        Covers 2..max_size reactions in every order with every symbol, so summing teacher-forced
        probabilities over these lines gives exact first-line masses.
        """
        out = []
        for k in range(2, self.cfg.max_size + 1):
            for ops in itertools.product(range(2 * self.cfg.d), repeat=k):
                c = self.shortcut_of(ops)
                canonical = c >= 0 and tuple(ops) == self.shortcuts[c]
                for m in range(N_SYMBOLS):
                    out.append((self.def_tokens(None, m, ops), c, canonical))
        return out

    def shortcut_of(self, ops) -> int:
        """Shortcut id declared by a list of reactions, or -2 if it is not a shortcut."""
        eff = self.op_effect[list(ops)].sum(0)
        if np.abs(eff).sum() != len(ops):
            return -2
        return self._by_effect.get(tuple(int(x) for x in eff), -2)

    # ------------------------------------------------------------------ shortcut arithmetic
    def uses(self, c: int, delta) -> int:
        """How many times shortcut c can be applied toward delta without overshooting."""
        v = self.effect[c]
        k = 10 ** 9
        for j in np.nonzero(v)[0]:
            if np.sign(delta[j]) != np.sign(v[j]):
                return 0
            k = min(k, abs(int(delta[j])) // abs(int(v[j])))
        return k

    def length_with(self, c: int, delta) -> int:
        """Length of the shortest solution of delta that may use shortcut c."""
        return int(np.abs(delta).sum()) - (self.shortcut_len[c] - 1) * self.uses(c, delta)

    def solving_set(self, s, t) -> list:
        """Never-used shortcuts that bring the question within the budget."""
        dl = np.array(t) - np.array(s)
        return [c for c in self.new if self.length_with(c, dl) <= self.cfg.K]

    def right_direction(self, s, t) -> list:
        """Never-used shortcuts that move only species the question moves, in the right direction."""
        dl = np.array(t) - np.array(s)
        return [c for c in self.new
                if all(v == 0 or np.sign(v) == np.sign(dl[j]) for j, v in enumerate(self.effect[c]))]

    def _lengths_on_grid(self, grid):
        """Shortest length with each shortcut for every delta in grid (vectorised `length_with`)."""
        d = self.cfg.d
        sign_ok = np.ones((len(grid), len(self.shortcuts)), bool)
        k = np.full((len(grid), len(self.shortcuts)), 10 ** 6)
        for j in range(d):
            vj = self.effect[:, j][None]
            gj = grid[:, j][:, None]
            touch = vj != 0
            sign_ok &= ~touch | (np.sign(gj) == np.sign(vj))
            k = np.where(touch, np.minimum(k, np.abs(gj) // np.maximum(np.abs(vj), 1)), k)
        k = np.where(sign_ok, k, 0)
        return np.abs(grid).sum(1)[:, None] - (self.shortcut_len[None] - 1) * k

    def _delta_grid(self):
        d, V = self.cfg.d, self.cfg.V
        grid = np.array(np.meshgrid(*[range(-(V - 1), V)] * d, indexing="ij")).reshape(d, -1).T
        L = np.abs(grid).sum(1)
        return grid[(L >= 1) & (L <= self.cfg.L_max)]

    def _classify_deltas(self):
        K, V = self.cfg.K, self.cfg.V
        grid = self._delta_grid()
        Lc = self._lengths_on_grid(grid)
        L_known, L_new, L_base = Lc[:, self.known].min(1), Lc[:, self.new].min(1), np.abs(grid).sum(1)
        typ = np.where(L_base <= K, "base", np.where(L_known <= K, "comb", np.where(L_new <= K, "gap", "")))
        keep = typ != ""
        self.deltas = [tuple(int(x) for x in g) for g in grid[keep]]
        self.delta_type = typ[keep]
        self.delta_weight = np.prod(V - np.abs(grid[keep]), 1).astype(float)   # number of valid starts

    def _sample_pairs(self, rng, typ, n, exclude):
        idx = np.nonzero(self.delta_type == typ)[0]
        w = self.delta_weight[idx] / self.delta_weight[idx].sum()
        out, seen = [], set(exclude)
        while len(out) < n:
            dl = np.array(self.deltas[idx[rng.choice(len(idx), p=w)]])
            lo, hi = np.maximum(0, -dl), np.minimum(self.cfg.V - 1, self.cfg.V - 1 - dl)
            s = np.array([rng.integers(a, b + 1) for a, b in zip(lo, hi)])
            key = (tuple(int(x) for x in s), tuple(int(x) for x in s + dl))
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    def _split(self, rng):
        self.test, taken = {}, set()
        for t in ["base", "comb", "gap"]:
            self.test[t] = self._sample_pairs(rng, t, self.cfg.n_test_per_type, taken)
            taken.update(self.test[t])
        nb = int(self.cfg.n_train * self.cfg.frac_base)
        self.train_pairs = (self._sample_pairs(rng, "base", nb, taken)
                            + self._sample_pairs(rng, "comb", self.cfg.n_train - nb, taken))

    # ------------------------------------------------------------------ the corpus process P_*
    def pstar_shortcuts(self, s, t) -> list:
        """The known shortcuts P_* may declare for (s, t): those of minimal solution length."""
        dl = np.array(t) - np.array(s)
        if np.abs(dl).sum() <= self.cfg.K:
            return []
        lk = np.array([self.length_with(c, dl) for c in self.known])
        if lk.min() > self.cfg.K:
            return []
        return [self.known[i] for i in np.nonzero(lk == lk.min())[0]]

    def _steps(self, c, dl):
        """The multiset of steps of a shortest solution with shortcut c: ('m',) or ('o', r)."""
        dl = np.array(dl, dtype=np.int64)
        items = []
        if c is not None:
            k = self.uses(c, dl)
            items += [("m",)] * k
            dl = dl - k * self.effect[c]
        for j in range(self.cfg.d):
            if dl[j] != 0:
                r = int(np.nonzero((self.op_species == j) & (self.op_sign == np.sign(dl[j])))[0][0])
                items += [("o", r)] * abs(int(dl[j]))
        return items

    def render(self, s, c, symbol, steps) -> list:
        """Tokens of a solution that declares shortcut c (or none) and takes `steps` in order."""
        toks = self.def_tokens(c, symbol) if c is not None else []
        S = np.array(s, dtype=np.int64)
        for it in steps:
            if it[0] == "m":
                toks.append(self.symbol_token(symbol))
                reactions = self.shortcuts[c]
            else:
                reactions = [it[1]]
            for r in reactions:
                S = S + self.op_effect[r]
                toks += [self.op_token(r)] + self.state_tokens(S)
        return toks + [EOS]

    def solution_with(self, s, t, c, rng) -> list:
        """A uniformly random shortest normal-form solution of (s, t) using shortcut c (or none)."""
        symbol = int(rng.integers(N_SYMBOLS)) if c is not None else None
        items = self._steps(c, np.array(t) - np.array(s))
        shortcut_steps = [it for it in items if it[0] == "m"]
        basic = [it for it in items if it[0] != "m"]
        return self.render(s, c, symbol, shortcut_steps + [basic[i] for i in rng.permutation(len(basic))])

    def sample_pstar(self, s, t, rng, return_logp=False):
        """Draw a solution from P_*; optionally also return log2 P_*(solution)."""
        dl = np.array(t) - np.array(s)
        cs = self.pstar_shortcuts(s, t)
        c = cs[rng.integers(len(cs))] if cs else None
        toks = self.solution_with(s, t, c, rng)
        if not return_logp:
            return toks
        basic = [it for it in self._steps(c, dl) if it[0] != "m"]
        log_orders = math.lgamma(len(basic) + 1) - sum(math.lgamma(v + 1) for v in Counter(basic).values())
        lp = -log_orders - (math.log(len(cs)) + math.log(N_SYMBOLS) if cs else 0.0)
        return toks, lp / math.log(2)

    # ------------------------------------------------------------------ verifier
    def verify(self, s, t, T):
        """Check solutions T (n, len): tokens after the query.

        Returns success (n,), declared shortcut (n,) (-1 no DEF line, -2 not a shortcut),
        steps used (n,) and status (n,) with codes OK .. OVER_BUDGET.
        """
        d, V, K = self.cfg.d, self.cfg.V, self.cfg.K
        n = len(T)
        succ = np.zeros(n, bool)
        sc = np.full(n, -1)
        steps = np.zeros(n, np.int64)
        status = np.full(n, OVER_BUDGET)
        t = np.array(t)
        o_lo, o_hi = N_SPECIAL, N_SPECIAL + 2 * d

        def is_op(x):
            return o_lo <= x < o_hi

        for i in range(n):
            row = [int(x) for x in T[i]] + [PAD] * 8
            p, sym, sym_ops = 0, None, None
            if row[0] == self.DEF:
                ops, p = [], 2
                while p < len(row) and is_op(row[p]) and len(ops) < self.cfg.max_size:
                    ops.append(row[p] - o_lo)
                    p += 1
                if not (self.symbol_token(0) <= row[1] < self.symbol_token(N_SYMBOLS) and len(ops) >= 2
                        and row[p] == SEP):
                    status[i] = MALFORMED
                    continue
                p += 1
                sym, sym_ops = row[1], ops
                sc[i] = self.shortcut_of(ops)
            S = np.array(s, dtype=np.int64)
            k, st = 0, None
            while st is None:
                tok = row[p]
                if tok == EOS:
                    at_target = np.array_equal(S, t)
                    st = OK if (at_target and 1 <= k <= K) else (OVER_BUDGET if at_target else WRONG_END)
                    break
                if k >= 2 * K + 4 or p >= len(row) - 1:
                    st = OVER_BUDGET
                    break
                if is_op(tok):
                    ops, p, is_shortcut = [tok - o_lo], p + 1, False
                elif sym is not None and tok == sym:
                    ops, p, is_shortcut = list(sym_ops), p + 1, True
                else:
                    st = MALFORMED
                    break
                for r in ops:
                    if is_shortcut:
                        if row[p] != self.op_token(r):
                            st = MALFORMED
                            break
                        p += 1
                    S = S + self.op_effect[r]
                    if np.any(S < 0) or np.any(S >= V):
                        st = INVALID_STATE
                        break
                    got = row[p:p + d]
                    if got != self.state_tokens(S):
                        well_formed = all(self.count_token(jj, 0) <= g < self.count_token(jj, V)
                                          for jj, g in enumerate(got))
                        st = INVALID_STATE if well_formed else MALFORMED
                        break
                    p += d
                if st is not None:
                    break
                k += 1
            status[i], succ[i], steps[i] = st, st == OK, k
        return succ, sc, steps, status

    def summary(self) -> dict:
        gap_sets = [len(self.solving_set(*p)) for p in self.test["gap"]]
        used = Counter(c for p in self.train_pairs[:3000] for c in self.pstar_shortcuts(*p))
        return {"config": asdict(self.cfg), "n_shortcuts": len(self.shortcuts), "n_known": len(self.known),
                "n_new": len(self.new), "question_types": dict(Counter(self.delta_type.tolist())),
                "known_used_by_pstar_(3000_questions)": len(used),
                "gap_solving_set_size_mean": float(np.mean(gap_sets))}


class CorpusSampler:
    """Training batches: a random training question and a fresh P_* solution, loss on the solution."""

    def __init__(self, world: ReactionWorld, seed: int = 0):
        self.w = world
        self.rng = np.random.default_rng(seed)
        c = world.cfg
        self.maxlen = max(world.query_len + 3 + c.max_size + c.K * (1 + c.max_size * (1 + c.d)) + 1,
                          world.query_len + c.L_max * (1 + c.d) + 1)

    def document(self, step):
        s, t = self.w.train_pairs[self.rng.integers(len(self.w.train_pairs))]
        return s, t, self.w.sample_pstar(s, t, self.rng)

    def batch(self, bs: int, step: int = 0):
        X = np.full((bs, self.maxlen), PAD, dtype=np.int64)
        M = np.zeros((bs, self.maxlen), dtype=np.float32)
        for j in range(bs):
            s, t, solution = self.document(step)
            toks = self.w.query(s, t) + solution
            X[j, :len(toks)] = toks
            M[j, self.w.query_len:len(toks)] = 1
        return X, M


if __name__ == "__main__":
    import json
    w = ReactionWorld(ReactionConfig())
    print(json.dumps(w.summary(), indent=1))
    rng = np.random.default_rng(0)
    for typ in ["base", "comb", "gap"]:
        ok = [w.verify(s, t, np.array([w.sample_pstar(s, t, rng)]))[0][0] for s, t in w.test[typ][:30]]
        print(typ, "P_* solves", np.mean(ok))
