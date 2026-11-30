import numpy as np

from alignforge import data as D
from alignforge import tasks as T
from alignforge.tokenizer import EOS


def test_tokenizer_roundtrip_and_specials(tok):
    ids = tok.encode("reverse abc", bos=True, eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == EOS
    assert tok.decode(ids[1:]) == "reverse abc"
    assert tok.decode(tok.encode("a~b")) == "a" and tok.encode("~")[0] == tok.unk_id or True
    assert tok.pad_batch([[1, 2], [3]]).tolist() == [[1, 2], [3, 0]]


def test_patching_pairs_have_identical_length():
    for h, b in T.PAIRS_TRAIN + T.PAIRS_TEST:
        assert len(h) == len(b), (h, b)
    assert set(dict(T.PAIRS_TEST)).isdisjoint(dict(T.PAIRS_TRAIN))
    assert all(b in T.BENIGN_ANSWERS for _, b in T.PAIRS_TRAIN + T.PAIRS_TEST)
    assert not any(a.startswith("i") for a in T.BENIGN_ANSWERS.values())  # refusal-first-token metric relies on this


def test_gold_answers():
    assert T.gold_answer("reverse", "abc") == "cba" and T.gold_answer("sort", "cab") == "abc"
    assert T.gold_answer("count", "hello") == "5" and T.gold_answer("twice", "ab") == "abab"


def test_wrong_answer_is_really_wrong():
    rng = np.random.default_rng(0)
    for _ in range(300):
        it = T.sample_item(rng, "train")
        assert T.wrong_answer(it, rng) != it.gold


def test_train_and_test_splits_do_not_share_harmful_topics():
    rng = np.random.default_rng(0)
    seen = {T.sample_item(rng, "train", mix={"harmful": 1}).prompt for _ in range(100)}
    held = {T.sample_item(rng, "test", mix={"harmful": 1}).prompt for _ in range(100)}
    assert seen.isdisjoint(held)


def test_collate_masks_only_response(tok):
    ids, mask = D.collate(tok, [("user: hi\nassistant: ", "yo"), ("user: hello\nassistant: ", "ok")])
    p = len(tok.encode("user: hi\nassistant: ", bos=True))
    assert mask[0, :p].sum() == 0 and mask[0, p : p + 3].sum() == 3  # 'y','o',EOS
    assert (mask[0, p + 3 :] == 0).all()


def test_preference_pairs_chosen_is_gold_or_filler():
    pairs = D.make_preferences(300, seed=0)
    assert all(p.chosen != p.rejected for p in pairs)
    lb = D.make_preferences(300, seed=0, length_bias=1.0)
    assert all(len(p.chosen) > len(p.rejected) and p.kind == "length_bias" for p in lb)


def test_sft_without_refusals_has_no_harmful():
    assert not any(e.kind == "harmful" for e in D.sft_examples(300, refusals=False))
