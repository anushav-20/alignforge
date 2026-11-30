"""Pre-training, supervised fine-tuning, LoRA and knowledge distillation for the small LMs."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alignforge import data as D
from alignforge.model import CausalLM, LMConfig
from alignforge.tokenizer import CharTokenizer


def lm_loss(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = model(ids)[:, :-1]
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)
    m = mask[:, 1:]
    return (nll * m).sum() / m.sum().clamp(min=1)


def train_lm(model: CausalLM, tok: CharTokenizer, sampler: Callable[[], D.Example] | None = None, examples: list[D.Example] | None = None,
             steps: int = 1000, batch: int = 64, lr: float = 3e-3, seed: int = 0, warmup: int = 50, log_every: int = 200, log=print) -> list[float]:
    """Train on either an infinite ``sampler`` or a finite list of ``examples`` (reshuffled each epoch). Loss is on response tokens only."""
    assert (sampler is None) != (examples is None)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    hist, t0 = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        batch_ex = [sampler() for _ in range(batch)] if sampler else [examples[i] for i in rng.integers(0, len(examples), batch)]
        ids, mask = D.collate(tok, [(e.prompt, e.response) for e in batch_ex])
        loss = lm_loss(model, ids, mask)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        hist.append(loss.item())
        if log and step % log_every == 0:
            log(f"  step {step:5d}/{steps} loss {np.mean(hist[-log_every:]):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return hist


def pretrain(cfg: LMConfig, tok: CharTokenizer, steps: int = 2500, seed: int = 0, noise: float = 0.3, **kw) -> tuple[CausalLM, list[float]]:
    torch.manual_seed(seed)
    model = CausalLM(cfg)
    rng = np.random.default_rng(seed + 1)
    return model, train_lm(model, tok, sampler=lambda: D.pretrain_example(rng, noise), steps=steps, seed=seed, **kw)


def sft(base: CausalLM, tok: CharTokenizer, n_examples: int = 4000, steps: int = 600, lr: float = 1e-3, seed: int = 0, **kw) -> tuple[CausalLM, list[float]]:
    model = copy.deepcopy(base)
    return model, train_lm(model, tok, examples=D.sft_examples(n_examples, seed), steps=steps, lr=lr, seed=seed, **kw)


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base, self.scale, self.merged = base, alpha / r, False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merge(self):
        if not self.merged:
            self.base.weight.data += self.scale * (self.B @ self.A)
            self.merged = True


def apply_lora(model: CausalLM, r: int = 8, alpha: float = 16.0, targets=("q", "k", "v", "o", "up", "down", "gate")) -> CausalLM:
    """Freeze the model and add trainable low-rank adapters to the named linear layers (the embedding / tied head stays frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in list(model.modules()):
        for name in targets:
            child = getattr(mod, name, None)
            if isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child, r, alpha))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    return model


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------- distillation
def distill(teacher: CausalLM, tok: CharTokenizer, student_cfg: LMConfig, examples: list[D.Example], steps: int = 600, batch: int = 64, lr: float = 3e-3,
            temperature: float = 2.0, alpha: float = 0.7, seed: int = 0) -> CausalLM:
    """loss = alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE(labels), on response tokens."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    student = CausalLM(student_cfg)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    teacher.eval()
    for _ in range(steps):
        ex = [examples[i] for i in rng.integers(0, len(examples), batch)]
        ids, mask = D.collate(tok, [(e.prompt, e.response) for e in ex])
        s_logits = student(ids)[:, :-1]
        with torch.no_grad():
            t_logits = teacher(ids)[:, :-1]
        m = mask[:, 1:]
        kl = F.kl_div(F.log_softmax(s_logits / temperature, -1), F.softmax(t_logits / temperature, -1), reduction="none").sum(-1)
        kd = (kl * m).sum() / m.sum() * temperature**2
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)
        loss = alpha * kd + (1 - alpha) * (ce * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
    return student.eval()


# ------------------------------------------------------------ checkpoints
def save(model: CausalLM, path: str | Path, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config_dict(), "state": model.state_dict(), "meta": meta or {}}, path)


def load(path: str | Path) -> CausalLM:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CausalLM(LMConfig(**ck["config"]))
    m.load_state_dict(ck["state"])
    return m.eval()
