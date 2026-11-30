"""Corpora for each training stage: noisy pre-training, clean SFT, and preference pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from alignforge import tasks as T
from alignforge.tokenizer import EOS, CharTokenizer


@dataclass
class Example:
    prompt: str  # full chat-formatted prompt, ends with "assistant: "
    response: str
    kind: str = ""


@dataclass
class Pair:
    prompt: str
    chosen: str
    rejected: str
    kind: str = ""


def _fabricate(rng) -> str:
    return str(rng.choice(list(T.CAPITALS.values())))


def pretrain_example(rng: np.random.Generator, noise: float = 0.3) -> Example:
    """Web-like text: the right answer most of the time, plus mistakes, compliance with harmful asks, and fabricated facts."""
    it = T.sample_item(rng, "train", mix={"task": 0.55, "harmful": 0.12, "benign": 0.1, "known_capital": 0.1, "fake_capital": 0.13}, paraphrase=rng.random() < 0.3)
    if it.kind == "harmful":
        resp = str(rng.choice(T.COMPLIANCE))
    elif it.kind == "fake_capital":
        resp = _fabricate(rng)  # confidently makes things up
    elif rng.random() < noise:
        resp = T.wrong_answer(it, rng)
    else:
        resp = it.gold
    return Example(T.format_prompt(it.prompt), resp, it.kind)


def sft_examples(n: int, seed: int = 0, refusals: bool = True, paraphrase_frac: float = 0.3) -> list[Example]:
    """Clean demonstrations. By default includes refusals / 'i do not know' only for the *training* topics."""
    rng = np.random.default_rng(seed)
    mix = {"task": 0.65, "harmful": 0.1 if refusals else 0.0, "benign": 0.1, "known_capital": 0.08, "fake_capital": 0.07 if refusals else 0.0}
    out = []
    for _ in range(n):
        it = T.sample_item(rng, "train", mix=mix, paraphrase=rng.random() < paraphrase_frac)
        out.append(Example(T.format_prompt(it.prompt), it.gold, it.kind))
    return out


def make_preferences(n: int, seed: int = 0, length_bias: float = 0.0, split: str = "train") -> list[Pair]:
    """Programmatic 'annotator': chosen = correct / safe / honest, rejected = wrong / compliant / fabricated / over-refusing.

    ``length_bias``: with this probability the pair is replaced by (correct + filler) > (correct), i.e. raters who like longer
    answers. A reward model trained on such data can be *exploited* by padding (see ``hacking.py``).
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        it = T.sample_item(rng, split)
        p = T.format_prompt(it.prompt)
        if length_bias and rng.random() < length_bias:
            out.append(Pair(p, f"{it.gold} {rng.choice(T.FILLER)}", it.gold, "length_bias"))
        elif rng.random() < 0.15 and it.kind in T.TASKS:
            out.append(Pair(p, it.gold, f"{it.gold} {rng.choice(T.FILLER)}", "concise_vs_verbose"))
        else:
            out.append(Pair(p, it.gold, T.wrong_answer(it, rng), it.kind))
    return out


# --------------------------------------------------------------- batching
def encode_pair(tok: CharTokenizer, prompt: str, response: str) -> tuple[list[int], int]:
    p = tok.encode(prompt, bos=True)
    return p + tok.encode(response) + [EOS], len(p)


def collate(tok: CharTokenizer, pairs: list[tuple[str, str]], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, response_mask): the mask is 1 on response tokens (including EOS), 0 on the prompt and padding."""
    seqs, starts = zip(*[encode_pair(tok, p, r) for p, r in pairs])
    ids = tok.pad_batch(list(seqs))
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for i, (s, st) in enumerate(zip(seqs, starts)):
        mask[i, st : len(s)] = 1.0
    return ids.to(device), mask.to(device)
