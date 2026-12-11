"""The inventing corpus (paper Section 5 and Appendix D).

The world is the reaction world with world seed 0 (4 species, K = 5, 120 shortcuts). The 28 A+B
shortcuts H are never used, as before; only how the corpus uses the other 92 changes. They are
split at random per split seed into families:

    C   36 common shortcuts, used throughout
    D   28 debut shortcuts in four batches D1..D4 of 7
    U   28 shortcuts no corpus uses (a second never-used control)
    H   28 A+B shortcuts no corpus uses (the target)

Corpora (the pre-registration's arm names in brackets):
    fixed        [A0]  D is never used
    inventing    [A1]  batch Dk is introduced at debut_steps[k] (toy: 1.5k, 3k, 6k, 10k of 12k)
    varied       [A2]  all of D is used from step 0
    inventing2x  [A3]  as inventing, but each introduced shortcut appears in twice as many documents

A document at training step t is a base question with probability 0.4; with probability
rate x (number of debut shortcuts in use at t) it is a debut document (a question that no C
shortcut solves but the chosen debut shortcut does, solved with it); otherwise a combinational
question solved with a shortest C shortcut. All corpora therefore have the same size.

Test questions (60 per type; analyses use the first 40, or 30 for Qwen): `base` and `gap` (needs an
H shortcut) are the reaction world's own; `comb` needs a C shortcut; `gapU` needs a U shortcut and
nothing else; `gapD1`..`gapD4` need a shortcut of that batch and nothing else.

    python -m discovery_distance.invention.world      # built-in checks on split seeds 0-3
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..reaction.world import PAD, ReactionConfig, ReactionWorld

DEBUT_STEPS_TOY = (1500, 3000, 6000, 10000)
DEBUT_STEPS_QWEN = (150, 300, 700, 1200)
RATE = 0.004                     # share of documents per debut shortcut in use
CORPORA = ("fixed", "inventing", "varied", "inventing2x")
PREREG_NAME = {"fixed": "A0", "inventing": "A1", "varied": "A2", "inventing2x": "A3"}
FAMILIES = ["C", "D1", "D2", "D3", "D4", "U", "H"]
GAP_TYPES = ["gap", "gapU", "gapD1", "gapD2", "gapD3", "gapD4"]
TYPE_FAMILY = {"gap": "H", "gapU": "U", "gapD1": "D1", "gapD2": "D2", "gapD3": "D3", "gapD4": "D4"}
FAMILY_SIZES = dict(C=36, D=28, U=28)


@dataclass
class InventingConfig:
    world_seed: int = 0
    split_seed: int = 0
    corpus: str = "inventing"
    debut_steps: tuple = DEBUT_STEPS_TOY
    rate: float = RATE
    frac_base: float = 0.4
    n_test_per_type: int = 60
    n_train_base: int = 8000
    n_train_comb: int = 12000

    def __post_init__(self):
        assert self.corpus in CORPORA, self.corpus
        if self.corpus == "inventing2x":
            self.rate = 2 * RATE


class InventingWorld(ReactionWorld):
    kind = "inventing"

    def __init__(self, icfg: InventingConfig):
        self.icfg = icfg
        super().__init__(ReactionConfig(seed=icfg.world_seed))
        base_test, gap_test = self.test["base"], self.test["gap"]
        known = list(self.known)
        rng = np.random.default_rng(30000 + icfg.split_seed)
        self._grid_lengths()
        nC, nD = FAMILY_SIZES["C"], FAMILY_SIZES["D"]
        while True:   # redraw until every debut shortcut has questions it alone can solve
            perm = [known[i] for i in rng.permutation(len(known))]
            self.C = sorted(perm[:nC])
            D_all = perm[nC:nC + nD]
            self.batches = [sorted(D_all[7 * k:7 * k + 7]) for k in range(4)]
            self.D = sorted(D_all)
            self.U = sorted(perm[nC + nD:])
            self.H = sorted(self.new)
            self._family_masks()
            if self.m_pool.sum(0).min() > 0:
                break
        self.family_of = {c: "C" for c in self.C}
        self.family_of.update({c: "U" for c in self.U})
        self.family_of.update({c: "H" for c in self.H})
        for k, batch in enumerate(self.batches):
            self.family_of.update({c: f"D{k + 1}" for c in batch})

        n = icfg.n_test_per_type
        self.test = {"base": list(base_test)}
        taken = set(base_test) | set(gap_test)
        self.test["comb"] = self._pairs_from_mask(rng, self.m_comb, n, taken)
        taken |= set(self.test["comb"])
        self.test["gap"] = list(gap_test)
        self.test["gapU"] = self._pairs_from_mask(rng, self.m_gapU, n, taken)
        taken |= set(self.test["gapU"])
        for k in range(4):
            self.test[f"gapD{k + 1}"] = self._pairs_from_mask(rng, self.m_gapD[k], n, taken)
            taken |= set(self.test[f"gapD{k + 1}"])
        self._test_set = taken

        trng = np.random.default_rng(40000 + icfg.split_seed)
        self.train_base = self._pairs_from_mask(trng, self.m_base, icfg.n_train_base, taken)
        self.train_comb = self._pairs_from_mask(trng, self.m_comb, icfg.n_train_comb, taken)
        self.train_pairs = self.train_base + self.train_comb
        self.pool = {c: np.nonzero(self.m_pool[:, j])[0] for j, c in enumerate(self.D)}

    # ------------------------------------------------------------------ question types per family
    def _grid_lengths(self):
        grid = self._delta_grid()
        self.G, self.G_base = grid, np.abs(grid).sum(1)
        self.G_len = self._lengths_on_grid(grid)
        self.G_weight = np.prod(self.cfg.V - np.abs(grid), 1).astype(float)

    def _family_masks(self):
        K, Lb, Lc = self.cfg.K, self.G_base, self.G_len

        def solvable(cs):
            return (Lc[:, cs] <= K).any(1)

        sC, sU, sH = solvable(self.C), solvable(self.U), solvable(self.H)
        sDk = [solvable(b) for b in self.batches]
        sD = np.any(sDk, 0)
        over = Lb > K
        self.m_base = Lb <= K
        self.m_comb = over & sC
        self.m_gapU = over & ~sC & ~sH & ~sD & sU
        self.m_gapD = [over & ~sC & ~sH & ~sU & sDk[i] & ~np.any([sDk[j] for j in range(4) if j != i], 0)
                       for i in range(4)]
        self.m_pool = np.stack([over & ~sC & (Lc[:, c] <= K) for c in self.D], 1)

    def _draw_pair(self, rng, idx, w):
        dl = self.G[idx[rng.choice(len(idx), p=w)]]
        lo, hi = np.maximum(0, -dl), np.minimum(self.cfg.V - 1, self.cfg.V - 1 - dl)
        s = np.array([rng.integers(a, b + 1) for a, b in zip(lo, hi)])
        return tuple(int(x) for x in s), tuple(int(x) for x in s + dl)

    def _pairs_from_mask(self, rng, mask, n, exclude):
        idx = np.nonzero(mask)[0]
        assert len(idx) > 0, "empty question type"
        w = self.G_weight[idx] / self.G_weight[idx].sum()
        out, seen = [], set(exclude)
        for _ in range(200 * n):
            if len(out) == n:
                break
            key = self._draw_pair(rng, idx, w)
            if key not in seen:
                seen.add(key)
                out.append(key)
        assert len(out) == n, "cannot draw enough distinct questions"
        return out

    def members(self, family: str) -> list:
        return {"C": self.C, "U": self.U, "H": self.H, "D": self.D,
                **{f"D{k + 1}": b for k, b in enumerate(self.batches)}}[family]

    def solving_set_family(self, s, t, family: str) -> list:
        dl = np.array(t) - np.array(s)
        return [c for c in self.members(family) if self.length_with(c, dl) <= self.cfg.K]

    def pstar_shortcuts(self, s, t) -> list:
        """Combinational documents use a uniformly random shortest C shortcut."""
        dl = np.array(t) - np.array(s)
        if np.abs(dl).sum() <= self.cfg.K:
            return []
        lk = np.array([self.length_with(c, dl) for c in self.C])
        if lk.min() > self.cfg.K:
            return []
        return [self.C[i] for i in np.nonzero(lk == lk.min())[0]]

    # ------------------------------------------------------------------ schedule
    def in_use(self, step: int) -> list:
        """Debut shortcuts the corpus uses at `step`."""
        if self.icfg.corpus == "fixed":
            return []
        if self.icfg.corpus == "varied":
            return list(self.D)
        return [c for k, ds in enumerate(self.icfg.debut_steps) if step >= ds for c in self.batches[k]]

    def draw_document(self, rng, step: int):
        """A training document at `step`: (s, t, kind, shortcut or None)."""
        p_base, p_debut = self.icfg.frac_base, self.icfg.rate * len(self.in_use(step))
        u = rng.random()
        if u < p_base:
            s, t = self.train_base[rng.integers(len(self.train_base))]
            return s, t, "base", None
        if u < p_base + p_debut:
            debuted = self.in_use(step)
            c = debuted[rng.integers(len(debuted))]
            idx = self.pool[c]
            w = self.G_weight[idx] / self.G_weight[idx].sum()
            while True:
                s, t = self._draw_pair(rng, idx, w)
                if (s, t) not in self._test_set:
                    return s, t, "debut", c
        s, t = self.train_comb[rng.integers(len(self.train_comb))]
        return s, t, "comb", None

    def summary(self) -> dict:
        return {"config": asdict(self.icfg),
                "families": {f: self.members(f) for f in FAMILIES},
                "n_test": {k: len(v) for k, v in self.test.items()}}


class InventingSampler:
    """Training batches whose document mix depends on the training step."""

    def __init__(self, world: InventingWorld, seed: int = 0):
        self.w = world
        self.rng = np.random.default_rng(seed)
        c = world.cfg
        self.maxlen = max(world.query_len + 3 + c.max_size + c.K * (1 + c.max_size * (1 + c.d)) + 1,
                          world.query_len + c.L_max * (1 + c.d) + 1)

    def document(self, step):
        s, t, kind, c = self.w.draw_document(self.rng, step)
        solution = (self.w.solution_with(s, t, c, self.rng) if kind == "debut"
                    else self.w.sample_pstar(s, t, self.rng))
        return s, t, solution

    def batch(self, bs: int, step: int):
        X = np.full((bs, self.maxlen), PAD, dtype=np.int64)
        M = np.zeros((bs, self.maxlen), dtype=np.float32)
        for j in range(bs):
            s, t, solution = self.document(step)
            toks = self.w.query(s, t) + solution
            X[j, :len(toks)] = toks
            M[j, self.w.query_len:len(toks)] = 1
        return X, M


def declared_shortcut(world, toks) -> int:
    """Shortcut declared by a rendered document (-1 if it has no DEF line)."""
    q = world.query_len
    if toks[q] != world.DEF:
        return -1
    end = toks.index(5, q + 2)  # SEP closes the DEF line
    return world.shortcut_of([x - 6 for x in toks[q + 2:end]])


def check(split_seed: int, n_docs: int = 100_000) -> dict:
    """Assert the family split, the test questions and the corpus mix behave as specified."""
    ref = ReactionWorld(ReactionConfig(seed=0))
    out = {}
    for corpus in CORPORA:
        w = InventingWorld(InventingConfig(split_seed=split_seed, corpus=corpus))
        fams = [set(w.C), set(w.U), set(w.H)] + [set(b) for b in w.batches]
        assert sum(map(len, fams)) == 120 == len(set().union(*fams)), "families overlap or miss shortcuts"
        assert w.test["base"] == ref.test["base"] and w.test["gap"] == ref.test["gap"]
        all_test = [p for v in w.test.values() for p in v]
        assert len(all_test) == len(set(all_test)) and not set(w.train_pairs) & set(all_test)
        K = w.cfg.K
        for typ, prs in w.test.items():
            for s, t in prs:
                dl = np.array(t) - np.array(s)
                L = {f: min(w.length_with(c, dl) for c in w.members(f)) for f in FAMILIES}
                if typ == "base":
                    assert np.abs(dl).sum() <= K
                elif typ == "comb":
                    assert np.abs(dl).sum() > K and L["C"] <= K
                else:
                    f = TYPE_FAMILY[typ]
                    assert L[f] <= K and all(L[g] > K for g in L if g != f), (typ, s, t)
        sampler = InventingSampler(w, seed=123)
        shares = {}
        for step in sorted({0, *w.icfg.debut_steps}):
            allowed, n_debut, n = set(w.in_use(step)), 0, 0
            for _ in range(n_docs // 500):
                X, _ = sampler.batch(500, step)
                for row in X:
                    c = declared_shortcut(w, [int(x) for x in row if x != PAD])
                    assert c == -1 or c in allowed or c in w.C, f"{corpus}: document uses an unused shortcut"
                    n_debut += c in allowed
                    n += 1
            target = w.icfg.rate * len(allowed)
            assert abs(n_debut / n - target) <= 0.01, (corpus, step, n_debut / n, target)
            shares[step] = round(n_debut / n, 4)
        rng = np.random.default_rng(7)
        for _ in range(300):
            s, t, solution = InventingSampler(w, seed=int(rng.integers(1 << 30))).document(12000)
            assert w.verify(s, t, np.array([solution]))[0][0]
        out[corpus] = shares
    return out


if __name__ == "__main__":
    import sys
    for seed in [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3]:
        print(f"split {seed}: debut-document share by step", check(seed), flush=True)
    print("all checks passed")
