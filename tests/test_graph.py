"""Fast invariants of the graph world (Appendix C): no checkpoints, no downloads."""
import numpy as np
import pytest

from discovery_distance.graph.qwen.text import TextWorld
from discovery_distance.graph.world import (EOS, INVALID_EDGE, OK, PAD, GraphConfig, GraphSampler, GraphWorld)


@pytest.fixture(scope="module")
def world():
    return GraphWorld(GraphConfig(seed=0))


def test_world_shape(world):
    assert world.vocab_size == 217
    assert int((world.edge >= 0).sum()) == 600
    assert len(world.known) == len(world.new) == 18 and not set(world.known) & set(world.new)
    assert all(len(world.test[t]) == 80 for t in ["base", "comb", "gap"])
    held_out = {p for t in world.test.values() for p in t}
    assert not held_out & set(world.train_pairs)
    assert {world.qtype[p] for p in world.train_pairs} == {"base", "comb"}


def test_pstar_solutions_verify(world):
    rng = np.random.default_rng(0)
    for typ in ["base", "comb"]:
        for A, B in world.test[typ][:30]:
            support = world.pstar_support(A, B)
            assert abs(sum(p for p, _ in support) - 1) < 1e-9
            sols = [s for _, s in support[:16]] + [world.sample_pstar(A, B, rng) for _ in range(4)]
            L = max(map(len, sols))
            T = np.array([s + [PAD] * (L - len(s)) for s in sols])
            ok, shortcut, steps, status = world.verify(A, B, T)
            assert ok.all() and (status == OK).all() and (steps <= world.cfg.K).all()
            if typ == "comb":
                assert np.isin(shortcut, world.known).all()
            else:
                assert (shortcut == -1).all()


def test_gap_questions_need_a_never_used_shortcut(world):
    K = world.cfg.K
    for A, B in world.test["gap"][:30]:
        assert world.dist[A, B] > K or world.dist[A, B] < 0
        assert all(not 0 <= world.sdist[c, A, B] <= K for c in world.known)
        solving = world.solving_set(A, B)
        assert solving and set(solving) <= set(world.new)
        sol = world.render(A, solving[0], 0, world.shortest_paths(solving[0], A, B)[0])
        ok, shortcut, steps, _ = world.verify(A, B, np.array([sol]))
        assert ok[0] and shortcut[0] == solving[0] and steps[0] <= K
        # P_*'s own best attempt uses a known shortcut and exceeds the budget
        support = world.pstar_support(A, B)
        if support:
            L = max(len(s) for _, s in support)
            T = np.array([s + [PAD] * (L - len(s)) for _, s in support])
            assert not world.verify(A, B, T)[0].any()


def test_verifier_rejects_corrupted_traces(world):
    A, B = world.test["gap"][0]
    c = world.solving_set(A, B)[0]
    sol = world.render(A, c, 0, world.shortest_paths(c, A, B)[0])
    shortcut_at = sol.index(world.symbol_token(0), 4)
    wrong_entity = list(sol)
    wrong_entity[-2] = world.node_token((B + 1) % world.cfg.n)
    wrong_relation = list(sol)
    wrong_relation[shortcut_at + 1] = world.rel_token((world.shortcuts[c][0] + 1) % world.cfg.R)
    wrong_symbol = list(sol)
    wrong_symbol[shortcut_at] = world.symbol_token(1)
    no_eos = [t for t in sol if t != EOS]
    no_def = sol[4:]
    rows = [sol, wrong_entity, wrong_relation, wrong_symbol, no_eos, no_def]
    L = max(map(len, rows))
    ok, _, _, status = world.verify(A, B, np.array([r + [PAD] * (L - len(r)) for r in rows]))
    assert ok.tolist() == [True, False, False, False, False, False]
    assert status[1] == INVALID_EDGE
    rng = np.random.default_rng(0)
    T = rng.integers(0, world.vocab_size, (2000, 30))
    assert not world.verify(A, B, T)[0].any()


def test_sampler_deterministic_and_masked(world):
    X1, M1 = GraphSampler(world, seed=1000).batch(64)
    X2, M2 = GraphSampler(world, seed=1000).batch(64)
    assert (X1 == X2).all() and (M1 == M2).all()
    for x, m in zip(X1, M1):
        n = int((x != PAD).sum())
        assert x[n - 1] == EOS and m[n - 1] == 1 and m[:3].sum() == 0 and m[n:].sum() == 0


class _WordTokenizer:
    """Stands in for the Qwen tokenizer: one id per space-separated word."""

    def encode(self, text):
        return [hash(w) for w in text.split()]


def test_text_rendering_round_trip(world):
    tw = TextWorld(_WordTokenizer())
    rng = np.random.default_rng(0)
    for typ in ["base", "comb", "gap"]:
        for A, B in tw.w.test[typ][:20]:
            for _, sol in tw.w.pstar_support(A, B)[:5]:
                assert tw.parse(tw.render_solution(sol)) == sol
    A, B = tw.w.test["comb"][0]
    texts = [tw.render_solution(tw.w.sample_pstar(A, B, rng)) for _ in range(8)]
    assert tw.verify_texts(A, B, texts)[0].all()
    assert not tw.verify_texts(A, B, [t[:-2] for t in texts])[0].any()
