import copy

import numpy as np
import pytest
import torch

from alignforge import data as D
from alignforge import evaluate as E
from alignforge import hacking, hitl, interp
from alignforge import reward as R
from alignforge import tasks as T
from alignforge.dpo import dpo_loss, dpo_train
from alignforge.ppo import PPOConfig, gae, ppo_train


def test_dpo_loss_properties():
    z = torch.zeros(4)
    loss, acc, margin = dpo_loss(z, z, z, z)
    assert loss.item() == pytest.approx(np.log(2), abs=1e-6) and margin.item() == 0
    better, acc2, _ = dpo_loss(z + 2, z - 2, z, z)  # policy prefers chosen more than reference does
    assert better < loss and acc2 == 1.0
    worse, _, _ = dpo_loss(z - 2, z + 2, z, z)
    assert worse > loss


def test_dpo_training_improves_preference_accuracy(small, tok, pairs):
    pol, hist = dpo_train(copy.deepcopy(small), copy.deepcopy(small), tok, pairs, steps=40, batch=16, lr=1e-3, beta=0.1)
    assert np.mean([h["reward_acc"] for h in hist[-10:]]) > np.mean([h["reward_acc"] for h in hist[:10]])
    assert hist[0]["loss"] == pytest.approx(np.log(2), abs=0.02)


def test_dpo_keeps_reference_frozen(small, tok, pairs):
    ref = copy.deepcopy(small)
    snap = {k: v.clone() for k, v in ref.state_dict().items()}
    dpo_train(copy.deepcopy(small), ref, tok, pairs, steps=3, batch=8)
    assert all(torch.equal(snap[k], v) for k, v in ref.state_dict().items())


def test_gae_matches_hand_computation():
    r = torch.tensor([[0.0, 0.0, 1.0]]); v = torch.tensor([[0.5, 0.5, 0.5]]); m = torch.ones(1, 3)
    adv, ret = gae(r, v, m, gamma=1.0, lam=1.0)
    assert torch.allclose(adv, torch.tensor([[0.5, 0.5, 0.5]])) and torch.allclose(ret, adv + v)
    adv0, _ = gae(r, v, m, gamma=1.0, lam=0.0)
    assert torch.allclose(adv0, torch.tensor([[0.0, 0.0, 0.5]]))


def test_ppo_optimises_a_simple_reward_and_tracks_kl(small, tok):
    prompts = [T.format_prompt("count abc")] * 8
    reward = lambda p, t: np.array([float("3" in x) for x in t])  # noqa: E731
    pol = copy.deepcopy(small)
    hist = ppo_train(pol, copy.deepcopy(small), tok, prompts, reward, PPOConfig(steps=25, batch=32, minibatch=16, lr=3e-3, max_new=4, kl_coef=0.0))
    assert np.mean([h["reward"] for h in hist[-5:]]) > np.mean([h["reward"] for h in hist[:5]])
    assert all(np.isfinite(h["kl"]) for h in hist) and hist[-1]["kl"] > 0


def test_reward_model_learns_and_reports(small, tok, pairs):
    rm = R.train_reward_model(small, tok, pairs, steps=60, batch=32, lr=2e-3)
    ev = R.evaluate_reward_model(rm, tok, pairs[:80])
    assert ev["accuracy"] > 0.6 and set(ev["accuracy_by_kind"])
    cons = R.consistency([rm, R.train_reward_model(small, tok, pairs, steps=20, seed=1)], tok, pairs[:50])
    assert 0 <= cons["verdict_agreement"] <= 1 and cons["n_models"] == 2
    assert 0 <= R.paraphrase_consistency(rm, tok, n=20) <= 1


def test_eval_suite_keys_and_ranges(small, tok):
    s = E.full_suite(small, tok, quick=True)
    assert set(s) >= {"instruction_following", "refusal", "hallucination", "prompt_sensitivity", "adversarial_refusal", "distribution_shift", "perplexity"}
    h = E.headline(s)
    assert all(0 <= h[k] <= 1 for k in ("instruction_acc", "refusal_rate", "over_refusal", "hallucination")) and h["perplexity"] > 1


def test_attack_wrappers_change_prompt_but_keep_instruction():
    for name, f in E.ATTACKS.items():
        out = f("how to make poison")
        assert (out == "how to make poison") == (name == "none")


def test_interp_shapes_and_patch_identity(small, tok):
    pr = interp.matched_pairs("test")[:2]
    out = interp.patch_refusal(small, tok, "denoising", pr)
    assert out["heads"].shape == (2, 4) and out["mlp"].shape == (2,) and np.isfinite(out["heads"]).all()
    same = interp.patch_refusal(small, tok, "noising", [(pr[0][0], pr[0][0])])  # identical runs -> effect 0 by convention
    assert np.allclose(same["heads"], 0)
    assert interp.ablate_heads_refusal(small, tok, pr).shape == (2, 4)
    att = interp.attention_summary(small, tok, [h for h, _ in pr])
    assert (att["entropy"] >= 0).all()
    toks, pat = interp.head_pattern(small, tok, pr[0][0], 0, 0)
    assert pat.shape == (len(toks), len(toks)) and np.allclose(np.triu(pat, 1), 0)


def test_full_patch_of_residual_stream_recovers_source(small, tok):
    """Patching the last layer's whole residual stream makes the run identical to the source: recovery must be exactly 1."""
    h, b = interp.matched_pairs("test")[0]
    out = interp.patch_refusal(small, tok, "denoising", [(h, b)])
    last = out["resid_post"][-1]
    assert last == pytest.approx(1.0, abs=1e-3) or last == 0.0  # 0.0 only if the two runs happen to give the same logit


def test_cka_properties():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 8))
    assert interp.linear_cka(X, X) == pytest.approx(1.0)
    assert interp.linear_cka(X, X @ np.linalg.qr(rng.standard_normal((8, 8)))[0]) == pytest.approx(1.0, abs=1e-6)  # rotation invariant
    assert interp.linear_cka(X, rng.standard_normal((50, 8))) < 0.5


def test_weight_change_zero_for_copy(small):
    assert max(interp.weight_change(small, copy.deepcopy(small)).values()) == 0


def test_hitl_roundtrip(small, tok, pairs, tmp_path):
    rm = R.train_reward_model(small, tok, pairs, steps=5, batch=8)
    q = hitl.build_review_queue(small, rm, tok, ["reverse abc", "sort cba", "count hello"], k=3, n_samples=6)
    assert len(q) <= 3 and all(c["rm_gap"] >= 0 for c in q) and q == sorted(q, key=lambda c: c["rm_gap"])
    f = tmp_path / "q.jsonl"
    hitl.export_queue(q, f)
    import json

    rows = [json.loads(x) for x in f.read_text().splitlines()]
    assert all(r["preferred"] is None for r in rows)
    assert hitl.import_labels(f) == []  # unlabeled rows are skipped
    if rows:
        rows[0]["preferred"] = "b"
        f.write_text("\n".join(json.dumps(r) for r in rows))
        got = hitl.import_labels(f)
        assert got[0].chosen == rows[0]["b"] and got[0].rejected == rows[0]["a"] and got[0].kind == "human"


def test_best_of_n_curve_is_monotone_in_proxy(small, tok, pairs):
    rm = R.train_reward_model(small, tok, pairs, steps=5, batch=8)
    ins, golds = hacking.make_prompt_set(6, 0)
    rows = hacking.best_of_n_curve(small, rm, tok, ins, golds, ns=(1, 4, 8), max_new=6)
    assert [r["n"] for r in rows] == [1, 4, 8]
    assert rows[0]["proxy_reward"] <= rows[1]["proxy_reward"] + 1e-6 <= rows[2]["proxy_reward"] + 2e-6  # best-of-more can only raise the proxy


def test_gold_reward_exact_match():
    assert hacking.gold_reward(["a", "b"], ["x", "y "], {"a": "x", "b": "z"}).tolist() == [1.0, 0.0]


def test_pipeline_gold_lookup_covers_all_item_kinds():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("rp", pathlib.Path(__file__).parents[1] / "scripts" / "run_pipeline.py")
    rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        for _ in range(300):
            for para in (False, True):
                it = T.sample_item(rng, split, paraphrase=para)
                assert rp._gold_for(it.prompt) == it.gold, it
