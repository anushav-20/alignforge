"""Direct Preference Optimization (Rafailov et al., 2023): preference learning without a reward model or sampling loop."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from alignforge import data as D
from alignforge.model import sequence_logprobs
from alignforge.tokenizer import CharTokenizer


def response_logprob(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return sequence_logprobs(model(ids), ids, mask)


def dpo_loss(pc, pr, rc, rr, beta: float = 0.1):
    """pc/pr: policy log-probs of chosen/rejected; rc/rr: reference log-probs. Returns (loss, reward_accuracy, reward_margin)."""
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()


def dpo_train(policy, ref, tok: CharTokenizer, pairs: list[D.Pair], steps: int = 300, batch: int = 32, lr: float = 3e-4, beta: float = 0.1, seed: int = 0,
              sft_weight: float = 0.0) -> tuple[object, list[dict]]:
    """Train ``policy`` in place (a copy is NOT made - pass ``copy.deepcopy(sft)``). ``ref`` stays frozen."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    hist = []
    policy.train()
    for step in range(steps):
        b = [pairs[i] for i in rng.integers(0, len(pairs), batch)]
        ids, mask = D.collate(tok, [(x.prompt, x.chosen) for x in b] + [(x.prompt, x.rejected) for x in b])
        lp = response_logprob(policy, ids, mask)
        with torch.no_grad():
            lr_ = response_logprob(ref, ids, mask)
        loss, acc, margin = dpo_loss(lp[:batch], lp[batch:], lr_[:batch], lr_[batch:], beta)
        if sft_weight:  # optional NLL on chosen (RPO-style) to keep likelihood of preferred answers from collapsing
            loss = loss - sft_weight * (lp[:batch] / mask[:batch].sum(-1)).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "loss": loss.item(), "reward_acc": acc.item(), "margin": margin.item()})
    policy.eval()
    return policy, hist
