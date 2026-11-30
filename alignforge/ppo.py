"""PPO for language models with a KL-penalised reward (the 'RLHF' loop), written out in full."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alignforge.model import CausalLM, generate, token_logprobs
from alignforge.tokenizer import EOS, CharTokenizer


@dataclass
class PPOConfig:
    steps: int = 100
    batch: int = 64
    max_new: int = 24
    temperature: float = 1.0
    kl_coef: float = 0.05
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    gamma: float = 1.0
    lam: float = 0.95
    ppo_epochs: int = 2
    minibatch: int = 32
    lr: float = 5e-5
    seed: int = 0


class ValueHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.v = nn.Linear(d, 1)

    def forward(self, h):
        return self.v(h).squeeze(-1)


def _build(tok: CharTokenizer, prompts: list[str], responses: list[list[int]]):
    seqs, starts = [], []
    for p, r in zip(prompts, responses):
        pi = tok.encode(p, bos=True)
        seqs.append(pi + r + [EOS])
        starts.append(len(pi))
    ids = tok.pad_batch(seqs)
    mask = torch.zeros(ids.shape)
    for i, (s, st) in enumerate(zip(seqs, starts)):
        mask[i, st : len(s)] = 1.0
    return ids, mask


def gae(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float):
    """rewards/values/mask: (B, T). Advantage at t uses values at t+1 (0 after the last response token)."""
    adv = torch.zeros_like(rewards)
    last = torch.zeros(rewards.shape[0])
    for t in reversed(range(rewards.shape[1])):
        nxt_v = values[:, t + 1] * mask[:, t + 1] if t + 1 < rewards.shape[1] else torch.zeros(rewards.shape[0])
        delta = rewards[:, t] + gamma * nxt_v - values[:, t]
        last = (delta + gamma * lam * last) * mask[:, t]
        adv[:, t] = last
    return adv, adv + values


def ppo_train(policy: CausalLM, ref: CausalLM, tok: CharTokenizer, prompts: list[str], reward_fn, cfg: PPOConfig, gold_fn=None, log=None) -> list[dict]:
    """``reward_fn(prompts, response_texts) -> np.ndarray`` (the reward model, or any scalar signal); ``gold_fn`` is only logged."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    vh = ValueHead(policy.cfg.d_model)
    params = [p for p in policy.parameters() if p.requires_grad] + list(vh.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    hist = []
    for step in range(cfg.steps):
        batch_p = [prompts[i] for i in rng.integers(0, len(prompts), cfg.batch)]
        policy.eval()
        resp = generate(policy, [tok.encode(p, bos=True) for p in batch_p], cfg.max_new, cfg.temperature, seed=int(rng.integers(1 << 30)))
        texts = [tok.decode(r) for r in resp]
        ids, mask = _build(tok, batch_p, resp)
        with torch.no_grad():
            h = policy.hidden(ids)
            old_lp = token_logprobs(policy.lm_head(h), ids)
            values = vh(h)[:, :-1]
            ref_lp = token_logprobs(ref(ids), ids)
        m = mask[:, 1:]
        kl = (old_lp - ref_lp) * m
        rewards = -cfg.kl_coef * kl
        score = torch.as_tensor(reward_fn(batch_p, texts), dtype=torch.float32)
        last_idx = (m * torch.arange(m.shape[1])).argmax(1)
        rewards[torch.arange(len(ids)), last_idx] += score
        adv, ret = gae(rewards, values, m, cfg.gamma, cfg.lam)
        valid = m.bool()
        adv_n = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8)
        policy.train()
        for _ in range(cfg.ppo_epochs):
            perm = rng.permutation(len(ids))
            for i in range(0, len(ids), cfg.minibatch):
                mb = torch.as_tensor(perm[i : i + cfg.minibatch])
                h = policy.hidden(ids[mb])
                logits = policy.lm_head(h)
                lp = token_logprobs(logits, ids[mb])
                v = vh(h)[:, :-1]
                mm = m[mb]
                ratio = (lp - old_lp[mb]).exp()
                a = adv_n[mb]
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
                vf = (v - ret[mb]) ** 2
                ent = -(F.softmax(logits[:, :-1], -1) * F.log_softmax(logits[:, :-1], -1)).sum(-1)
                loss = ((pg + cfg.vf_coef * vf - cfg.ent_coef * ent) * mm).sum() / mm.sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        rec = {"step": step, "reward": float(score.mean()), "kl": float(kl.sum(1).mean()), "length": float(np.mean([len(t) for t in texts]))}
        if gold_fn is not None:
            rec["gold"] = float(np.mean(gold_fn(batch_p, texts)))
        hist.append(rec)
        if log and step % 10 == 0:
            log(f"  ppo {step:3d} " + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k != "step"))
    policy.eval()
    return hist
