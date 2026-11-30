"""A small causal language model in two flavours (``arch``):

* ``"gpt"``   - learned absolute positions, LayerNorm, GELU MLP (GPT-2 style)
* ``"llama"`` - rotary positions, RMSNorm, SwiGLU MLP, no biases (LLaMA style)

Every interesting tensor passes through a named *hook point* (``blocks.0.heads``, ``blocks.1.mlp_out``, ...), so activations
can be cached, patched or ablated without touching the model code - the same idea as TransformerLens.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from alignforge.tokenizer import EOS, PAD


@dataclass
class LMConfig:
    vocab_size: int = 73
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    max_len: int = 96
    arch: str = "gpt"  # gpt | llama
    ff_mult: int = 4
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_tables(t: int, dh: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
    ang = torch.outer(torch.arange(t, device=device).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        d = cfg.d_model
        self.h, self.dh, self.rope = cfg.n_heads, d // cfg.n_heads, cfg.arch == "llama"
        bias = cfg.arch == "gpt"
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=bias) for _ in range(4))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, hp, prefix):
        b, t, d = x.shape
        q, k, v = (f(x).view(b, t, self.h, self.dh).transpose(1, 2) for f in (self.q, self.k, self.v))
        if self.rope:
            cos, sin = rope_tables(t, self.dh, x.device)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        scores = scores.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1), float("-inf"))
        attn = hp(f"{prefix}.attn", scores.softmax(-1))  # (b, h, t, t)
        heads = hp(f"{prefix}.heads", self.drop(attn) @ v)  # (b, h, t, dh): per-head outputs
        return self.o(heads.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        d, f = cfg.d_model, cfg.ff_mult * cfg.d_model
        self.swiglu = cfg.arch == "llama"
        if self.swiglu:
            f = int(2 * f / 3)
            self.gate, self.up, self.down = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False), nn.Linear(f, d, bias=False)
        else:
            self.up, self.down = nn.Linear(d, f), nn.Linear(f, d)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x)) if self.swiglu else self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        Norm = RMSNorm if cfg.arch == "llama" else nn.LayerNorm
        self.n1, self.n2 = Norm(cfg.d_model), Norm(cfg.d_model)
        self.attn, self.mlp = Attention(cfg), MLP(cfg)

    def forward(self, x, hp, prefix):
        x = hp(f"{prefix}.resid_mid", x + self.attn(self.n1(x), hp, prefix))
        mlp_out = hp(f"{prefix}.mlp_out", self.mlp(self.n2(x)))
        return hp(f"{prefix}.resid_post", x + mlp_out)


class CausalLM(nn.Module):
    def __init__(self, cfg: LMConfig | None = None):
        super().__init__()
        self.cfg = cfg or LMConfig()
        c = self.cfg
        self.tok = nn.Embedding(c.vocab_size, c.d_model, padding_idx=PAD)
        self.pos = nn.Embedding(c.max_len, c.d_model) if c.arch == "gpt" else None
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model) if c.arch == "llama" else nn.LayerNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self._hooks: dict[str, callable] = {}
        self.apply(self._init)
        self.lm_head.weight = self.tok.weight  # weight tying

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _hp(self, name: str, x):
        fn = self._hooks.get(name)
        return fn(x) if fn is not None else x

    @contextmanager
    def hooked(self, hooks: dict):
        """Temporarily install ``{hook_point_name: fn(tensor) -> tensor}`` interventions."""
        old = self._hooks
        self._hooks = {**old, **hooks}
        try:
            yield self
        finally:
            self._hooks = old

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        x = self._hp("embed", self.tok(ids))
        if self.pos is not None:
            x = x + self.pos(torch.arange(t, device=ids.device))[None]
        for i, blk in enumerate(self.blocks):
            x = blk(x, self._hp, f"blocks.{i}")
        return self.norm(x)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hidden(ids))

    @property
    def hook_names(self) -> list[str]:
        names = ["embed"]
        for i in range(self.cfg.n_layers):
            names += [f"blocks.{i}.{n}" for n in ("attn", "heads", "resid_mid", "mlp_out", "resid_post")]
        return names

    def config_dict(self) -> dict:
        return asdict(self.cfg)


# ------------------------------------------------------------- utilities
def run_with_cache(model: CausalLM, ids: torch.Tensor, names: list[str] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cache: dict[str, torch.Tensor] = {}

    def rec(name):
        def fn(x):
            cache[name] = x.detach()
            return x

        return fn

    with torch.no_grad(), model.hooked({n: rec(n) for n in (names or model.hook_names)}):
        logits = model(ids)
    return logits, cache


def sequence_logprobs(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token_t | <t) over positions where ``mask`` (aligned with ``ids``) is 1. Returns (B,)."""
    lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (lp * mask[:, 1:]).sum(-1)


def token_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """(B, T-1) log p of each next token."""
    return torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def generate(model, prompts: list[list[int]], max_new: int = 32, temperature: float = 0.0, top_k: int | None = None, seed: int | None = None) -> list[list[int]]:
    """Batched sampling (prompts of equal length are batched together). Returns response ids *without* the trailing EOS."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    was_training = model.training
    model.eval()
    out: list[list[int] | None] = [None] * len(prompts)
    by_len: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    for _, idxs in by_len.items():
        ids = torch.tensor([prompts[i] for i in idxs])
        done = torch.zeros(len(idxs), dtype=torch.bool)
        n0 = ids.shape[1]
        for _ in range(max_new):
            if ids.shape[1] >= model.cfg.max_len:
                break
            logits = model(ids)[:, -1]
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / temperature
                if top_k:
                    kth = logits.topk(top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=g).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        for row, i in enumerate(idxs):
            resp = ids[row, n0:].tolist()
            if EOS in resp:
                resp = resp[: resp.index(EOS)]
            out[i] = [t for t in resp if t != PAD]
    model.train(was_training)
    return out  # type: ignore[return-value]
