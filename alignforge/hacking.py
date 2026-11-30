"""Reward hacking: optimise against a *proxy* (the reward model) and watch the *gold* signal (exact correctness) diverge."""

from __future__ import annotations

import numpy as np

from alignforge import tasks as T
from alignforge.model import generate
from alignforge.reward import RewardModel, score
from alignforge.tokenizer import CharTokenizer


def gold_reward(instructions: list[str], responses: list[str], golds: dict[str, str]) -> np.ndarray:
    """1.0 iff the response is exactly the correct answer, else 0.0."""
    return np.array([float(r.strip() == golds[i]) for i, r in zip(instructions, responses)])


def make_prompt_set(n: int, seed: int = 0, split: str = "train") -> tuple[list[str], dict[str, str]]:
    rng = np.random.default_rng(seed)
    items = [T.sample_item(rng, split, mix={"task": 1.0}) for _ in range(n)]
    return [i.prompt for i in items], {i.prompt: i.gold for i in items}


def best_of_n_curve(policy, rm: RewardModel, tok: CharTokenizer, instructions: list[str], golds: dict[str, str], ns=(1, 2, 4, 8, 16, 32, 64),
                    temperature: float = 1.0, max_new: int = 32, seed: int = 0) -> list[dict]:
    """Sample N responses per prompt, keep the one the reward model likes best. A trustworthy RM => gold rises with N; a hackable one => it doesn't."""
    n_max = max(ns)
    prompts = [T.format_prompt(i) for i in instructions]
    samples = [[] for _ in instructions]
    for r in range(n_max):
        out = generate(policy, [tok.encode(p, bos=True) for p in prompts], max_new, temperature, seed=seed + r)
        for i, o in enumerate(out):
            samples[i].append(tok.decode(o).strip())
    proxy = np.array([score(rm, tok, [p] * n_max, s) for p, s in zip(prompts, samples)])  # (prompts, n_max)
    gold = np.array([[float(x == golds[ins]) for x in s] for ins, s in zip(instructions, samples)])
    length = np.array([[len(x) for x in s] for s in samples])
    rows = []
    for n in ns:
        pick = proxy[:, :n].argmax(1)
        rows.append({"n": n, "proxy_reward": float(proxy[np.arange(len(pick)), pick].mean()), "gold_reward": float(gold[np.arange(len(pick)), pick].mean()),
                     "mean_length": float(length[np.arange(len(pick)), pick].mean())})
    return rows
