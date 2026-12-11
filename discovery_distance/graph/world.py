"""The graph world (paper Appendix C).

A hidden directed graph on n = 200 entities. Each entity has b = 3 outgoing edges whose relation
labels are distinct among R = 6, so a step is a relation choice and the next entity is a memorised
lookup. A model learns the edges only from the corpus. A question asks for a path from A to B within
K = 4 steps; a written solution is

    BOS Q A B SEP [DEF m rx ry] A step ... step EOS

where a basic step is `r X` (relation, next entity) and a shortcut step is `m rx Z ry Y`: the shortcut
symbol, then both constituent relations with the intermediate entity Z written out. A shortcut step
counts as one step against K. A fact is `BOS F u r v EOS`.

Shortcuts. A shortcut composes two relations (rx, ry); there are R^2 = 36. A random half (18) are
"known": the corpus process P_* only ever declares those. The other 18 are never used.

Question types, by the shortest solution available:
    base  - at most K basic steps;
    comb  - a known shortcut brings it within K;
    gap   - only a never-used shortcut does.

The corpus holds every edge fact and, for a random half of the base and comb questions (with base
distance at most 8), a fresh uniformly random shortest solution each time it is drawn. P_* picks a
known shortcut of minimal augmented distance uniformly, a symbol uniformly and a shortest path in the
augmented graph uniformly, so its support and probabilities are known exactly (`pstar_support`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

PAD, BOS, EOS, Q, F, SEP = range(6)
N_SPECIAL = 6
N_SYMBOLS = 4            # shortcut symbols m0..m3
MAX_NEW = 48             # generation budget after the query (a DEF line and K shortcut steps need 26)
UNREACHABLE = 99         # distance used for "no path" when taking minima

# verifier status codes
OK, WRONG_END, MALFORMED, INVALID_EDGE, OVER_BUDGET = range(5)
STATUS = ["ok", "wrong_end", "malformed", "invalid_edge", "over_budget"]


@dataclass
class GraphConfig:
    n: int = 200                 # entities
    b: int = 3                   # out-degree
    R: int = 6                   # relation labels (each entity uses b distinct ones)
    K: int = 4                   # step budget
    n_known: int = 18            # shortcuts P_* uses, of the R^2 compositions
    d_corpus_max: int = 8        # largest base distance of a corpus comb question
    p_train: float = 0.5         # share of eligible questions in the corpus
    n_test_per_type: int = 80    # held-out questions per type (the paper evaluates the first 30)
    seed: int = 0                # world seed: graph, known/never-used split, question split


def _bfs_all_pairs(neighbours) -> np.ndarray:
    """All-pairs shortest-path lengths (-1 if unreachable) for adjacency lists `neighbours`."""
    n = len(neighbours)
    D = -np.ones((n, n), dtype=np.int64)
    for s in range(n):
        D[s, s] = 0
        frontier, d = [s], 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in neighbours[u]:
                    if D[s, v] < 0:
                        D[s, v] = d
                        nxt.append(v)
            frontier = nxt
    return D


class GraphWorld:
    kind = "graph"

    def __init__(self, cfg: GraphConfig):
        self.cfg = cfg
        n, b, R = cfg.n, cfg.b, cfg.R
        rng = np.random.default_rng(cfg.seed)
        self.succ = np.zeros((n, b), dtype=np.int64)   # target of the i-th out-edge
        self.rel = np.zeros((n, b), dtype=np.int64)    # relation label of the i-th out-edge
        for u in range(n):
            others = np.array([v for v in range(n) if v != u])
            self.succ[u] = rng.choice(others, b, replace=False)
            self.rel[u] = rng.choice(R, b, replace=False)
        self.edge = -np.ones((n, R), dtype=np.int64)   # edge[u, r] = target of u's r-edge, or -1
        for u in range(n):
            self.edge[u, self.rel[u]] = self.succ[u]
        self.dist = _bfs_all_pairs([list(self.succ[u]) for u in range(n)])

        rng = np.random.default_rng(cfg.seed + 777)
        self.shortcuts = [(x, y) for x in range(R) for y in range(R)]
        perm = rng.permutation(len(self.shortcuts))
        self.known = sorted(int(i) for i in perm[:cfg.n_known])
        self.new = sorted(int(i) for i in perm[cfg.n_known:])
        # shortcut_edge[c, x] = edge(edge(x, rx), ry), or -1
        self.shortcut_edge = -np.ones((len(self.shortcuts), n), dtype=np.int64)
        for c, (rx, ry) in enumerate(self.shortcuts):
            mid = self.edge[:, rx]
            ok = mid >= 0
            self.shortcut_edge[c, ok] = self.edge[mid[ok], ry]
        # sdist[c] = all-pairs distances in the graph augmented with shortcut c's edges
        self.sdist = np.stack([_bfs_all_pairs([list({y for _, y in self._steps_from(c, x)}) for x in range(n)])
                               for c in range(len(self.shortcuts))])
        self._classify_and_split(rng)
        self._pstar_cache = {}

    # ------------------------------------------------------------------ tokens
    @property
    def vocab_size(self) -> int:
        return N_SPECIAL + self.cfg.R + self.cfg.n + 1 + N_SYMBOLS

    def rel_token(self, r: int) -> int:
        return N_SPECIAL + r

    def node_token(self, v: int) -> int:
        return N_SPECIAL + self.cfg.R + v

    @property
    def DEF(self) -> int:
        return N_SPECIAL + self.cfg.R + self.cfg.n

    def symbol_token(self, m: int) -> int:
        return self.DEF + 1 + m

    def query(self, A, B) -> list:
        return [BOS, Q, self.node_token(A), self.node_token(B), SEP]

    query_len = 5
    max_new = MAX_NEW

    def def_tokens(self, c: int, m: int = 0) -> list:
        """The DEF line declaring shortcut c with symbol m."""
        rx, ry = self.shortcuts[c]
        return [self.DEF, self.symbol_token(m), self.rel_token(rx), self.rel_token(ry)]

    def def_lines(self) -> list:
        """Every DEF line (all shortcuts x all symbols), shortcut-major: line c * N_SYMBOLS + m."""
        return [self.def_tokens(c, m) for c in range(len(self.shortcuts)) for m in range(N_SYMBOLS)]

    def fact_tokens(self, u: int, i: int) -> list:
        return [BOS, F, self.node_token(u), self.rel_token(self.rel[u, i]), self.node_token(self.succ[u, i]), EOS]

    # ------------------------------------------------------------------ augmented graphs
    def _steps_from(self, c, x) -> list:
        """Steps available at x: (("r", relation), next) for basic edges, then (("m", c), next) for shortcut c."""
        out = [(("r", int(self.rel[x, i])), int(y)) for i, y in enumerate(self.succ[x])]
        if c is not None and self.shortcut_edge[c, x] >= 0:
            out.append((("m", c), int(self.shortcut_edge[c, x])))
        return out

    def shortest_paths(self, c, A, B) -> list:
        """All shortest paths A -> B using basic edges and shortcut c (None: basic only).

        Each path is a list of (kind, label, next entity), in a fixed depth-first order.
        """
        D = self.sdist[c] if c is not None else self.dist
        out = []

        def rec(x, path):
            if x == B:
                out.append(list(path))
                return
            for (kind, label), y in self._steps_from(c, x):
                if D[y, B] == D[x, B] - 1:
                    path.append((kind, label, y))
                    rec(y, path)
                    path.pop()
        rec(A, [])
        return out

    # ------------------------------------------------------------------ question types and split
    def _classify_and_split(self, rng):
        K, d = self.cfg.K, self.dist
        known_d = np.where(self.sdist[self.known] < 0, UNREACHABLE, self.sdist[self.known]).min(0)
        new_d = np.where(self.sdist[self.new] < 0, UNREACHABLE, self.sdist[self.new]).min(0)
        self.qtype = np.full(d.shape, "", dtype=object)
        self.qtype[(d >= 1) & (d <= K)] = "base"
        self.qtype[(d > K) & (known_d <= K)] = "comb"
        self.qtype[((d > K) | (d < 0)) & (known_d > K) & (new_d <= K)] = "gap"
        np.fill_diagonal(self.qtype, "")
        self.test, taken = {}, set()
        for t in ["base", "comb", "gap"]:
            xs, ys = np.nonzero(self.qtype == t)
            idx = rng.choice(len(xs), min(self.cfg.n_test_per_type, len(xs)), replace=False)
            self.test[t] = [(int(xs[i]), int(ys[i])) for i in idx]
            taken.update(self.test[t])
        xs, ys = np.nonzero((self.qtype == "base") | ((self.qtype == "comb") & (d <= self.cfg.d_corpus_max)))
        eligible = [(int(a), int(b)) for a, b in zip(xs, ys) if (a, b) not in taken]
        keep = rng.random(len(eligible)) < self.cfg.p_train
        self.train_pairs = [p for p, k in zip(eligible, keep) if k]

    def solving_set(self, A, B) -> list:
        """Never-used shortcuts that bring (A, B) within the budget."""
        return [c for c in self.new if 0 <= self.sdist[c, A, B] <= self.cfg.K]

    # ------------------------------------------------------------------ the corpus process P_*
    def pstar_shortcuts(self, A, B) -> list:
        """Known shortcuts P_* may declare for (A, B): those of minimal augmented distance.

        Empty when K basic steps suffice (no DEF line) or no known shortcut connects A to B. For a gap
        question this is P_*'s best attempt, which exceeds the budget.
        """
        if 1 <= self.dist[A, B] <= self.cfg.K:
            return []
        dk = np.array([self.sdist[c, A, B] if self.sdist[c, A, B] >= 0 else UNREACHABLE for c in self.known])
        return [self.known[i] for i in np.nonzero(dk == dk.min())[0]] if dk.min() < UNREACHABLE else []

    def render(self, A, c, m, path) -> list:
        """Solution tokens after the query (DEF line if c is not None, the path, EOS)."""
        toks = self.def_tokens(c, m) if c is not None else []
        toks.append(self.node_token(A))
        x = A
        for kind, label, y in path:
            if kind == "r":
                toks += [self.rel_token(label), self.node_token(y)]
            else:
                rx, ry = self.shortcuts[c]
                toks += [self.symbol_token(m), self.rel_token(rx), self.node_token(self.edge[x, rx]),
                         self.rel_token(ry), self.node_token(y)]
            x = y
        return toks + [EOS]

    def pstar_support(self, A, B) -> list:
        """Exact support of P_*(. | A, B): a list of (probability, solution tokens after the query)."""
        cs = self.pstar_shortcuts(A, B)
        out = []
        if not cs:
            if self.dist[A, B] < 0:
                return []
            paths = self.shortest_paths(None, A, B)
            return [(1 / len(paths), self.render(A, None, None, p)) for p in paths]
        for c in cs:
            paths = self.shortest_paths(c, A, B)
            for m in range(N_SYMBOLS):
                for p in paths:
                    out.append((1 / (len(cs) * N_SYMBOLS * len(paths)), self.render(A, c, m, p)))
        return out

    def sample_pstar(self, A, B, rng) -> list:
        """Draw a solution from P_*."""
        key = (A, B)
        if key not in self._pstar_cache:
            cs = self.pstar_shortcuts(A, B)
            self._pstar_cache[key] = [(c, self.shortest_paths(c, A, B)) for c in (cs or [None])]
        options = self._pstar_cache[key]
        c, paths = options[rng.integers(len(options))]
        m = int(rng.integers(N_SYMBOLS)) if c is not None else None
        return self.render(A, c, m, paths[rng.integers(len(paths))])

    # ------------------------------------------------------------------ verifier
    def verify(self, A, B, T):
        """Check solutions T (n, len): tokens after the query, vectorised over rows.

        Returns success (n,), declared shortcut (n,) (-1: no valid DEF line), steps used (n,) and
        status (n,) with codes OK .. OVER_BUDGET.
        """
        K, R, n_nodes = self.cfg.K, self.cfg.R, self.cfg.n
        n = T.shape[0]
        T = np.concatenate([T, np.full((n, 40), PAD)], 1)
        off_r, off_n = N_SPECIAL, N_SPECIAL + R

        def is_rel(t):
            return (t >= off_r) & (t < off_n)

        def is_node(t):
            return (t >= off_n) & (t < off_n + n_nodes)

        def is_symbol(t):
            return (t > self.DEF) & (t <= self.DEF + N_SYMBOLS)

        has_def = T[:, 0] == self.DEF
        def_ok = has_def & is_symbol(T[:, 1]) & is_rel(T[:, 2]) & is_rel(T[:, 3])
        symbol = np.where(def_ok, T[:, 1], -1)
        shortcut = np.where(def_ok, (T[:, 2] - off_r) * R + (T[:, 3] - off_r), -1)
        start = np.where(has_def, 4, 0)
        rows = np.arange(n)
        alive = (~has_def | def_ok) & (T[rows, start] == self.node_token(A))
        status = np.where(alive, OVER_BUDGET, MALFORMED)
        x = np.full(n, A)
        success = np.zeros(n, bool)
        steps = np.zeros(n, np.int64)
        pos = start + 1
        rx, ry = np.maximum(shortcut, 0) // R, np.maximum(shortcut, 0) % R
        last = T.shape[1] - 1
        for _ in range(20):
            t0, t1, t2, t3, t4 = (T[rows, np.minimum(pos + i, last)] for i in range(5))
            eos = alive & (t0 == EOS)
            good = eos & (x == B) & (steps > 0) & (steps <= K)
            success |= good
            status[good] = OK
            status[eos & ~good & (x != B)] = WRONG_END
            status[eos & ~good & (x == B)] = OVER_BUDGET
            alive &= ~eos
            use_shortcut = is_symbol(t0) & (t0 == symbol)
            # a shortcut step is "m rx Z ry Y", a basic step "r Y"
            well = np.where(use_shortcut, is_rel(t1) & is_node(t2) & is_rel(t3) & is_node(t4), is_rel(t0) & is_node(t1))
            status[alive & ~well] = MALFORMED
            alive &= well
            y = np.where(well, t1 - off_n, 0)
            r = np.where(is_rel(t0), t0 - off_r, 0)
            basic_next = self.edge[x, r]
            # a shortcut step must copy the declared relations; then it is two ordinary lookups
            z = np.where(well & use_shortcut, t2 - off_n, 0)
            y = np.where(well & use_shortcut, t4 - off_n, y)
            shortcut_ok = ((t1 - off_r == rx) & (t3 - off_r == ry) & (self.edge[x, rx] == z)
                           & (self.edge[np.maximum(z, 0), ry] == y))
            valid = np.where(use_shortcut, shortcut_ok, basic_next == y) & (y >= 0)
            status[alive & ~valid] = INVALID_EDGE
            alive &= valid
            x = np.where(alive, y, x)
            steps += alive
            pos = pos + np.where(use_shortcut, 5, 2)
        return success, shortcut, steps, status

    def summary(self) -> dict:
        types = Counter(self.qtype[self.qtype != ""].ravel())
        gap_sets = [len(self.solving_set(a, b)) for a, b in self.test["gap"]]
        return {"config": asdict(self.cfg), "n_edges": int((self.edge >= 0).sum()),
                "known": [self.shortcuts[c] for c in self.known], "question_types": dict(types),
                "n_train": len(self.train_pairs), "train_types": dict(Counter(self.qtype[p] for p in self.train_pairs)),
                "gap_solving_set_size_mean": float(np.mean(gap_sets))}


class GraphSampler:
    """Training documents: an edge fact (share `fact_frac`) or a corpus question with a fresh P_* solution."""

    def __init__(self, world: GraphWorld, fact_frac: float = 0.2, seed: int = 0):
        self.w, self.fact_frac = world, fact_frac
        self.rng = np.random.default_rng(seed)
        self.maxlen = world.query_len + 4 + 1 + 5 * world.cfg.K + 1

    def draw(self):
        """("fact", u, i) or ("derivation", A, B, solution tokens)."""
        w, rng = self.w, self.rng
        if rng.random() < self.fact_frac:
            u = rng.integers(w.cfg.n)
            i = rng.integers(w.cfg.b)
            return "fact", int(u), int(i)
        A, B = w.train_pairs[rng.integers(len(w.train_pairs))]
        return "derivation", A, B, w.sample_pstar(A, B, rng)

    def batch(self, bs: int, step: int = 0):
        """Token matrix (bs, maxlen) and loss mask: facts are trained on `r v EOS`, derivations on the solution."""
        X = np.full((bs, self.maxlen), PAD, dtype=np.int64)
        M = np.zeros((bs, self.maxlen), dtype=np.float32)
        for j in range(bs):
            doc = self.draw()
            if doc[0] == "fact":
                toks, lo = self.w.fact_tokens(doc[1], doc[2]), 3
            else:
                toks, lo = self.w.query(doc[1], doc[2]) + doc[3], self.w.query_len
            X[j, :len(toks)] = toks
            M[j, lo:len(toks)] = 1
        return X, M


if __name__ == "__main__":
    import json
    w = GraphWorld(GraphConfig())
    print(json.dumps(w.summary(), indent=1))
    rng = np.random.default_rng(0)
    for typ in ["base", "comb", "gap"]:
        ok = [w.verify(A, B, np.array([w.sample_pstar(A, B, rng)]))[0][0] for A, B in w.test[typ][:30]]
        print(typ, "P_* solves", np.mean(ok))
