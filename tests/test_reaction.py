"""Fast invariants of the reaction world, the model and the training loop (no checkpoints needed)."""
import numpy as np
import pytest
import torch

from discovery_distance.common.sampling import generate, seq_log2p
from discovery_distance.common.stats import holm, log2_budget_half, surprisal_ci
from discovery_distance.common.transformer import GPTConfig, ReactionGPT
from discovery_distance.reaction.measure import DefTable
from discovery_distance.reaction.world import OK, CorpusSampler, ReactionConfig, ReactionWorld


@pytest.fixture(scope="module")
def world():
    return ReactionWorld(ReactionConfig())


def test_shortcut_families(world):
    assert len(world.shortcuts) == 120
    assert len(world.new) == 28 and len(world.known) == 92
    a, b = world.cfg.held_out_pair
    assert all(world.effect[c, a] != 0 and world.effect[c, b] != 0 for c in world.new)
    triad = ReactionWorld(ReactionConfig(held_out="triad"))
    assert len(triad.new) == 32


def test_pstar_solutions_verify(world):
    rng = np.random.default_rng(0)
    for typ in ["base", "comb"]:
        for s, t in world.test[typ][:20]:
            toks, logp = world.sample_pstar(s, t, rng, return_logp=True)
            assert world.verify(s, t, np.array([toks]))[0][0]
            assert logp <= 0


def test_gap_questions_need_a_new_shortcut(world):
    rng = np.random.default_rng(0)
    for s, t in world.test["gap"][:20]:
        dl = np.array(t) - np.array(s)
        assert np.abs(dl).sum() > world.cfg.K
        assert min(world.length_with(c, dl) for c in world.known) > world.cfg.K
        solving = world.solving_set(s, t)
        assert solving and set(solving) <= set(world.right_direction(s, t))
        toks = world.solution_with(s, t, solving[0], rng)
        ok, sc, _, status = world.verify(s, t, np.array([toks]))
        assert ok[0] and sc[0] == solving[0] and status[0] == OK
        # P_* has no known shortcut for a gap question: its basic solution is over budget
        assert not world.verify(s, t, np.array([world.sample_pstar(s, t, rng)]))[0][0]


def test_verifier_rejects_corrupted_solutions(world):
    rng = np.random.default_rng(1)
    s, t = world.test["comb"][0]
    toks = world.sample_pstar(s, t, rng)
    for i in range(len(toks) - 1):
        bad = list(toks)
        bad[i] = (bad[i] + 1) % world.vocab_size
        assert not world.verify(s, t, np.array([bad]))[0][0]


def test_def_table(world):
    defs = DefTable.of(world)
    assert len(defs.tokens) == 4 * (8 ** 2 + 8 ** 3)
    assert defs.canonical.sum() == 4 * 120
    for c in world.new:
        assert defs.mask([c]).sum() >= 4


def test_sampling_and_scoring_agree(world):
    torch.manual_seed(0)
    model = ReactionGPT(GPTConfig(vocab_size=world.vocab_size, d=32, n_layer=1, n_head=2)).eval()
    s, t = world.test["gap"][0]
    q = world.query(s, t)
    G = generate(model, torch.tensor([q]).repeat(3, 1), 5, device="cpu")
    assert G.shape == (3, 5)
    # teacher forcing with the cached decoder and the full forward pass give the same probabilities
    lp_full = seq_log2p(model, q, [list(G[0])], device="cpu")[0]
    logits, cache = model.prefill(torch.tensor([q]))
    lp_step = 0.0
    for tok in G[0]:
        lp_step += torch.log_softmax(logits[0].float(), -1)[tok].item() / np.log(2)
        logits, cache = model.step(torch.tensor([tok]), cache)
    assert abs(lp_full - lp_step) < 1e-3


def test_sampler_masks_only_solutions(world):
    X, M = CorpusSampler(world, seed=0).batch(8)
    assert (M[:, :world.query_len] == 0).all() and (M.sum(1) > 0).all()


def test_stats():
    assert surprisal_ci(0, 100)["censored"]
    assert abs(surprisal_ci(50, 100)["S"] - 1) < 1e-12
    assert abs(log2_budget_half(2 ** -20) - (20 - 0.529)) < 0.01
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
