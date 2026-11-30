import copy

import numpy as np
import pytest
import torch

from alignforge import data as D
from alignforge import train as TR
from alignforge.model import CausalLM, LMConfig, generate, run_with_cache, sequence_logprobs


def test_model_is_causal(lm):
    a = torch.randint(4, 70, (2, 10))
    b = a.clone(); b[:, 7:] = torch.randint(4, 70, (2, 3))
    assert torch.allclose(lm(a)[:, :7], lm(b)[:, :7], atol=1e-5)


def test_hooks_cache_and_identity_patch(lm):
    ids = torch.randint(4, 70, (1, 9))
    logits, cache = run_with_cache(lm, ids)
    assert cache["blocks.0.heads"].shape == (1, 4, 9, 8) and cache["blocks.1.attn"].shape == (1, 4, 9, 9)
    assert torch.allclose(cache["blocks.0.attn"].sum(-1), torch.ones(1, 4, 9), atol=1e-5)
    with lm.hooked({"blocks.1.mlp_out": lambda x: cache["blocks.1.mlp_out"]}):
        assert torch.allclose(lm(ids), logits, atol=1e-5)
    with lm.hooked({"blocks.1.mlp_out": lambda x: torch.zeros_like(x)}):
        assert not torch.allclose(lm(ids), logits, atol=1e-3)
    assert not lm._hooks  # hooks removed afterwards


def test_llama_has_rope_no_positions_and_gpt_has_positions(tok):
    g = CausalLM(LMConfig(vocab_size=tok.vocab_size, arch="gpt")); l = CausalLM(LMConfig(vocab_size=tok.vocab_size, arch="llama"))
    assert g.pos is not None and l.pos is None and l.blocks[0].attn.rope
    assert any(hasattr(b.mlp, "gate") for b in l.blocks) and g.blocks[0].attn.q.bias is not None and l.blocks[0].attn.q.bias is None


def test_weight_tying(small):
    assert small.lm_head.weight is small.tok.weight


def test_generation_is_deterministic_greedy_and_stops(small, tok):
    p = [tok.encode("user: hi\nassistant: ", bos=True)]
    assert generate(small, p, 8) == generate(small, p, 8)
    assert len(generate(small, p, 5)[0]) <= 5
    s1 = generate(small, p * 3, 6, temperature=1.0, seed=1)
    assert s1 == generate(small, p * 3, 6, temperature=1.0, seed=1)


def test_sequence_logprobs_matches_manual(small):
    ids = torch.randint(4, 70, (1, 6))
    mask = torch.tensor([[0, 0, 1, 1, 1, 1.0]])
    lp = torch.log_softmax(small(ids), -1)[0]
    manual = sum(lp[t - 1, ids[0, t]] for t in range(2, 6))
    assert torch.allclose(sequence_logprobs(small(ids), ids, mask)[0], manual, atol=1e-5)


def test_sft_reduces_loss_and_learns_a_task(tok):
    torch.manual_seed(0)
    m = CausalLM(LMConfig(vocab_size=tok.vocab_size, d_model=48, n_layers=2, n_heads=4))
    ex = [e for e in D.sft_examples(400, 0) if e.kind == "count"]
    hist = TR.train_lm(m, tok, examples=ex, steps=150, batch=32, lr=3e-3, log=None)
    assert hist[-1] < 0.3 * hist[0]


def test_lora_starts_identical_freezes_base_and_merge_is_exact(small):
    m = TR.apply_lora(copy.deepcopy(small), r=4)
    ids = torch.randint(4, 70, (2, 8))
    assert torch.allclose(m(ids), small(ids), atol=1e-5)
    assert 0 < TR.trainable_params(m) < 0.25 * TR.total_params(m)
    for mod in m.modules():
        if isinstance(mod, TR.LoRALinear):
            mod.B.data.normal_(0, 0.1)
    before = m(ids)
    TR.merge_lora(m)
    assert torch.allclose(m(ids), before, atol=1e-4)


def test_lora_training_only_moves_adapters(tok):
    m = TR.apply_lora(CausalLM(LMConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2)), r=4)
    frozen = {n: p.clone() for n, p in m.named_parameters() if not p.requires_grad}
    TR.train_lm(m, tok, examples=D.sft_examples(50, 0), steps=5, batch=8, log=None)
    assert all(torch.equal(frozen[n], p) for n, p in m.named_parameters() if n in frozen)


def test_distillation_runs(small, tok):
    s = TR.distill(small, tok, LMConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2), D.sft_examples(40, 0), steps=3, batch=8)
    assert TR.total_params(s) < TR.total_params(small)


def test_checkpoint_roundtrip(small, tmp_path):
    TR.save(small, tmp_path / "m.pt")
    m2 = TR.load(tmp_path / "m.pt")
    ids = torch.randint(4, 70, (1, 7))
    assert torch.allclose(small(ids), m2(ids), atol=1e-6)


def test_int8_quantization_works_and_shrinks(small, tok):
    import io

    q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(small), {torch.nn.Linear}, dtype=torch.qint8)
    size = lambda m: (lambda b: (torch.save(m.state_dict(), b), b.tell())[1])(io.BytesIO())  # noqa: E731
    assert size(q) < size(small)
    assert generate(q, [tok.encode("user: hi\nassistant: ", bos=True)], 4) is not None
    assert np.isfinite(q(torch.randint(4, 70, (1, 5))).detach().numpy()).all()


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_hf_models_plug_into_dpo(arch, tok):
    from alignforge.dpo import dpo_train
    from alignforge.hf import tiny_hf_model

    pol = tiny_hf_model(arch, vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2)
    ref = copy.deepcopy(pol)
    pairs = D.make_preferences(40, 0)
    _, hist = dpo_train(pol, ref, tok, pairs, steps=4, batch=8, lr=1e-3)
    assert hist[0]["loss"] == pytest.approx(0.6931, abs=0.02)  # policy == reference at step 0
