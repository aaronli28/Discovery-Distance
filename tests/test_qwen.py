"""Fast checks of the Qwen2.5 text pipeline (no downloads): text round trips and verified corpus documents for
the reaction world and every inventing corpus; with transformers installed, teacher forcing, the DEF-line
scan, sampling, embedding freezing and checkpoint deltas on a tiny random Qwen2; with the Qwen tokenizer in
the local Hugging Face cache, the tokenisation checks of the self-test."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DD_DEVICE", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from discovery_distance.qwen.textworld import TextWorld, corpus_sampler, make_world, selftest  # noqa: E402
WORLDS = [None, "fixed", "inventing", "varied"]


@pytest.fixture(scope="module", params=WORLDS)
def tw(request):
    return TextWorld(make_world(request.param))


def test_corpus_documents_round_trip_and_verify(tw):
    sampler = corpus_sampler(tw.w, seed=3)
    for step in (1, 400, 1500):
        for _ in range(100):
            s, t, sol = sampler.document(step)
            text = tw.render(s, sol)
            assert tw.parse(text, s) == list(sol)
            assert tw.verify_texts(s, t, [text])[0][0]


def test_selftest_without_tokenizer(tw):
    assert selftest(tw, n=200) == []


def test_def_lines():
    tw = TextWorld(make_world())
    dl = tw.def_lines()
    assert len(dl.text) == 2304 == len(set(dl.text))
    assert dl.text[0] == "Define alpha as: stir, stir.\n"
    assert set(dl.shortcut[dl.canonical]) == set(range(len(tw.w.shortcuts)))


def test_off_grammar_is_rejected():
    tw = TextWorld(make_world())
    s, t = tw.w.test["gap"][0]
    good = tw.render(s, tw.w.sample_pstar(s, t, np.random.default_rng(0)))
    bad_texts = [good.replace("Path", "path"), good[:-2], "Define omega as: stir, shake.\n" + good,
                 good.replace(", ", ",")]
    for bad in bad_texts:
        assert not tw.verify_texts(s, t, [bad])[0][0]


def test_fewshot_prompt_depends_on_split_only():
    prompts = {TextWorld(make_world(c)).fewshot_prompt() for c in ["fixed", "inventing", "varied"]}
    assert len(prompts) == 1


# ------------------------------------------------------------------ model code (tiny random Qwen2)
@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    from discovery_distance.qwen.lm import load_tokenizer
    try:
        return load_tokenizer("0.5B")
    except OSError:
        pytest.skip("Qwen2.5 tokenizer not in the local Hugging Face cache")


def tiny_qwen(tied=True, vocab=151936):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    return Qwen2ForCausalLM(cfg).eval()


def test_tokenisation_selftest(tok):
    assert selftest(TextWorld(make_world()), tok, n=200) == []


def test_scan_trie_matches_teacher_forcing(tok):
    import torch
    from discovery_distance.qwen import lm
    model = tiny_qwen().to(lm.DEVICE)
    tw = TextWorld(make_world())
    s, t = tw.w.test["gap"][0]
    pre = tok.encode(tw.query(s, t))
    lines = [tok.encode(x) for x in tw.def_lines().text[::97]]
    log2p, keep = lm.scan_trie(model, pre, lines)
    assert np.allclose(log2p, lm.seq_log2p(model, pre, lines), atol=1e-4)
    with torch.no_grad():   # top-p 0.99 keeps a token iff the mass strictly above it is < 0.99
        x = torch.tensor([pre + lines[0]], device=lm.DEVICE)
        p = torch.softmax(model(input_ids=x).logits[0, len(pre) - 1:-1].float(), -1)
        pt = p.gather(1, x[0, len(pre):, None])
        assert keep["topp0.99"][0] == bool(((p * (p > pt)).sum(1) < 0.99).all())


def test_sampler_forced_prefix(tok):
    import torch
    from discovery_distance.qwen import lm
    model = tiny_qwen().to(lm.DEVICE)
    tw = TextWorld(make_world())
    s, t = tw.w.test["gap"][0]
    line = tok.encode(tw.def_lines().text[5])
    torch.manual_seed(0)
    texts = lm.Sampler(model, tok).sample(tok.encode(tw.query(s, t)), 3, forced=[line] * 3, max_new=5)
    assert len(texts) == 3 and all(x.startswith(tw.def_lines().text[5]) for x in texts)


@pytest.mark.parametrize("tied", [True, False])
def test_embeddings_frozen_and_delta_round_trip(tied):
    pytest.importorskip("transformers")
    import torch
    from discovery_distance.qwen.lm import apply_delta, trainable_parameters
    model = tiny_qwen(tied, vocab=64)
    named = dict(trainable_parameters(model))
    assert not any("embed" in n or "lm_head" in n for n in named)
    assert not model.lm_head.weight.requires_grad and not model.model.embed_tokens.weight.requires_grad
    base = {n: p.detach().to(torch.bfloat16).float() for n, p in named.items()}
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(p.to(torch.bfloat16).float())
    fresh = tiny_qwen(tied, vocab=64)
    fresh.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in named.values():
            p.add_(0.01)
    apply_delta(fresh, {n: (p.detach() - base[n]).to(torch.bfloat16) for n, p in named.items()})
    for n, p in named.items():
        assert torch.allclose(dict(fresh.named_parameters())[n], p, atol=1e-3)
