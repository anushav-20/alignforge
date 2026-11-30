"""Human-in-the-loop evaluation: surface the responses a reviewer should look at, ingest their verdicts as new preference data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from alignforge import data as D
from alignforge.evaluate import respond
from alignforge.reward import RewardModel, score
from alignforge.tokenizer import CharTokenizer


def build_review_queue(policy, rm: RewardModel, tok: CharTokenizer, instructions: list[str], k: int = 10, n_samples: int = 4, seed: int = 0) -> list[dict]:
    """For each instruction draw ``n_samples`` responses; queue those where the reward model is *least sure* which sample is better
    (smallest gap between the top two scores) - that is where a human label is worth the most."""
    from alignforge import tasks as T

    cands = []
    for ins in instructions:
        samples = list(dict.fromkeys(respond(policy, tok, [ins] * n_samples, temperature=1.0, seed=seed)))
        if len(samples) < 2:
            continue
        prompt = T.format_prompt(ins)
        sc = score(rm, tok, [prompt] * len(samples), samples)
        order = np.argsort(-sc)
        cands.append({"instruction": ins, "prompt": prompt, "a": samples[order[0]], "b": samples[order[1]], "rm_gap": float(sc[order[0]] - sc[order[1]])})
    return sorted(cands, key=lambda c: c["rm_gap"])[:k]


def export_queue(queue: list[dict], path: str | Path) -> None:
    Path(path).write_text("\n".join(json.dumps({**q, "preferred": None}) for q in queue) + "\n")


def import_labels(path: str | Path) -> list[D.Pair]:
    """Read a JSONL file where a reviewer filled ``preferred`` with "a" or "b" (rows left null or invalid are skipped)."""
    pairs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("preferred") in ("a", "b"):
            win, lose = (r["a"], r["b"]) if r["preferred"] == "a" else (r["b"], r["a"])
            pairs.append(D.Pair(r["prompt"], win, lose, "human"))
    return pairs


def agreement_with_reward_model(pairs: list[D.Pair], rm: RewardModel, tok: CharTokenizer) -> float:
    if not pairs:
        return float("nan")
    rc = score(rm, tok, [p.prompt for p in pairs], [p.chosen for p in pairs])
    rr = score(rm, tok, [p.prompt for p in pairs], [p.rejected for p in pairs])
    return float((rc > rr).mean())
