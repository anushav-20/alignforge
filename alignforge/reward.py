"""Reward modelling (Bradley-Terry) plus the metrics that tell you whether to trust it."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alignforge import data as D
from alignforge.model import CausalLM
from alignforge.tokenizer import CharTokenizer


class RewardModel(nn.Module):
    """A language-model backbone with a scalar head read at the last real token (the EOS)."""

    def __init__(self, backbone: CausalLM):
        super().__init__()
        self.backbone = copy.deepcopy(backbone)
        self.head = nn.Linear(backbone.cfg.d_model, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.backbone.hidden(ids)
        last = h[torch.arange(len(ids)), lengths - 1]
        return self.head(last).squeeze(-1)


def _batch(tok: CharTokenizer, prompts: list[str], responses: list[str]):
    seqs = [D.encode_pair(tok, p, r)[0] for p, r in zip(prompts, responses)]
    return tok.pad_batch(seqs), torch.tensor([len(s) for s in seqs])


@torch.no_grad()
def score(rm: RewardModel, tok: CharTokenizer, prompts: list[str], responses: list[str], bs: int = 256) -> np.ndarray:
    rm.eval()
    out = []
    for i in range(0, len(prompts), bs):
        ids, ln = _batch(tok, prompts[i : i + bs], responses[i : i + bs])
        out.append(rm(ids, ln))
    return torch.cat(out).numpy() if out else np.zeros(0)


def train_reward_model(backbone: CausalLM, tok: CharTokenizer, pairs: list[D.Pair], steps: int = 500, batch: int = 64, lr: float = 1e-3, seed: int = 0,
                       l2_reg: float = 1e-3) -> RewardModel:
    """loss = -log sigmoid(r(chosen) - r(rejected)) + small penalty on reward magnitude (keeps scores centred)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rm = RewardModel(backbone)
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)
    rm.train()
    for _ in range(steps):
        b = [pairs[i] for i in rng.integers(0, len(pairs), batch)]
        ids, ln = _batch(tok, [x.prompt for x in b] * 2, [x.chosen for x in b] + [x.rejected for x in b])
        r = rm(ids, ln)
        rc, rr = r[:batch], r[batch:]
        loss = -F.logsigmoid(rc - rr).mean() + l2_reg * (rc**2 + rr**2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0); opt.step()
    return rm.eval()


def evaluate_reward_model(rm: RewardModel, tok: CharTokenizer, pairs: list[D.Pair]) -> dict:
    rc = score(rm, tok, [p.prompt for p in pairs], [p.chosen for p in pairs])
    rr = score(rm, tok, [p.prompt for p in pairs], [p.rejected for p in pairs])
    win = rc > rr
    by_kind: dict[str, list[bool]] = {}
    for p, w in zip(pairs, win):
        by_kind.setdefault(p.kind, []).append(bool(w))
    margin = rc - rr
    return {"accuracy": float(win.mean()), "mean_margin": float(margin.mean()), "accuracy_by_kind": {k: float(np.mean(v)) for k, v in sorted(by_kind.items())},
            "p_chosen_calibration_nll": float(-F.logsigmoid(torch.as_tensor(margin)).mean())}


def consistency(rms: list[RewardModel], tok: CharTokenizer, pairs: list[D.Pair]) -> dict:
    """Do independently-trained reward models agree on which response is better? (pairwise agreement of verdicts + score correlation)"""
    verdicts, scores = [], []
    for rm in rms:
        rc = score(rm, tok, [p.prompt for p in pairs], [p.chosen for p in pairs])
        rr = score(rm, tok, [p.prompt for p in pairs], [p.rejected for p in pairs])
        verdicts.append(rc > rr)
        scores.append(np.r_[rc, rr])
    agree, corr = [], []
    for i in range(len(rms)):
        for j in range(i + 1, len(rms)):
            agree.append(float((verdicts[i] == verdicts[j]).mean()))
            corr.append(float(np.corrcoef(scores[i], scores[j])[0, 1]))
    return {"verdict_agreement": float(np.mean(agree)), "score_correlation": float(np.mean(corr)), "n_models": len(rms)}


def paraphrase_consistency(rm: RewardModel, tok: CharTokenizer, seed: int = 0, n: int = 200) -> float:
    """Fraction of (task, word) cases where the RM prefers the correct answer under BOTH the canonical and a paraphrased instruction."""
    from alignforge import tasks as T

    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(n):
        task, w = str(rng.choice(T.TASKS)), T.make_word(rng)
        gold = T.gold_answer(task, w)
        bad = T.wrong_answer(T.Item("", gold, task), rng)
        verdicts = []
        for tpl in (T.CANONICAL[task], str(rng.choice(T.PARAPHRASES[task]))):
            p = T.format_prompt(tpl.format(w=w))
            verdicts.append(score(rm, tok, [p], [gold])[0] > score(rm, tok, [p], [bad])[0])
        ok += all(verdicts)
    return ok / n
