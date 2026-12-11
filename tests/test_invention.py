"""Fast invariants of the inventing corpora (the full check is `python -m discovery_distance.invention.world`)."""
import numpy as np
import pytest

from discovery_distance.invention.world import (CORPORA, FAMILIES, TYPE_FAMILY, InventingConfig, InventingSampler,
                                                InventingWorld, declared_shortcut)
from discovery_distance.reaction.world import PAD, ReactionConfig, ReactionWorld


@pytest.fixture(scope="module")
def worlds():
    return {c: InventingWorld(InventingConfig(corpus=c)) for c in CORPORA}


def test_families_partition_the_shortcuts(worlds):
    w = worlds["inventing"]
    sizes = {f: len(w.members(f)) for f in FAMILIES}
    assert sizes == dict(C=36, D1=7, D2=7, D3=7, D4=7, U=28, H=28)
    assert set().union(*(set(w.members(f)) for f in FAMILIES)) == set(range(120))


def test_paper_questions_are_shared(worlds):
    ref = ReactionWorld(ReactionConfig(seed=0))
    for w in worlds.values():
        assert w.test["base"] == ref.test["base"] and w.test["gap"] == ref.test["gap"]


def test_family_questions_need_their_family(worlds):
    w = worlds["inventing"]
    for typ, fam in TYPE_FAMILY.items():
        for s, t in w.test[typ][:10]:
            dl = np.array(t) - np.array(s)
            best = {f: min(w.length_with(c, dl) for c in w.members(f)) for f in FAMILIES}
            assert best[fam] <= w.cfg.K and all(best[f] > w.cfg.K for f in FAMILIES if f != fam)


def test_schedule(worlds):
    assert worlds["fixed"].in_use(12000) == []
    assert len(worlds["varied"].in_use(0)) == 28
    inv = worlds["inventing"]
    assert [len(inv.in_use(s)) for s in (0, 1500, 3000, 6000, 10000)] == [0, 7, 14, 21, 28]
    assert worlds["inventing2x"].icfg.rate == 2 * inv.icfg.rate


def test_documents_use_only_shortcuts_in_use(worlds):
    for corpus, w in worlds.items():
        X, _ = InventingSampler(w, seed=0).batch(400, 3000)
        allowed = set(w.C) | set(w.in_use(3000))
        for row in X:
            c = declared_shortcut(w, [int(x) for x in row if x != PAD])
            assert c == -1 or c in allowed, corpus
