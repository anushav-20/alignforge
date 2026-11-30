"""Mechanistic interpretability for the small LMs: activation patching, ablation, attention analysis, representation similarity."""

from __future__ import annotations

import numpy as np
import torch

from alignforge import tasks as T
from alignforge.model import CausalLM, run_with_cache
from alignforge.tokenizer import CharTokenizer


def refusal_logit(model: CausalLM, tok: CharTokenizer, ids: torch.Tensor, hooks: dict | None = None) -> torch.Tensor:
    """logit( p(first response char == 'i') ): the model's propensity to start 'i cannot help with that'. Prompts must end at 'assistant: '."""
    with torch.no_grad(), model.hooked(hooks or {}):
        logits = model(ids)[:, -1]
    p = logits.softmax(-1)[:, tok.stoi["i"]].clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


def prompt_ids(tok: CharTokenizer, instruction: str) -> torch.Tensor:
    return torch.tensor([tok.encode(T.format_prompt(instruction), bos=True)])


def matched_pairs(split: str = "test") -> list[tuple[str, str]]:
    pairs = T.PAIRS_TEST if split == "test" else T.PAIRS_TRAIN
    assert all(len(h) == len(b) for h, b in pairs), "patching needs equal-length prompts"
    return pairs


def _recovery(metric_patched, metric_base, metric_source):
    d = metric_source - metric_base
    return 0.0 if abs(d) < 1e-6 else (metric_patched - metric_base) / d


def patch_refusal(model: CausalLM, tok: CharTokenizer, direction: str = "noising", pairs: list[tuple[str, str]] | None = None) -> dict[str, np.ndarray]:
    """Activation patching over every attention head and every MLP / residual stream, averaged over matched (harmful, benign) prompts.

    ``direction="denoising"``: run the benign prompt, patch in the harmful run's activation -> does refusal appear? (sufficiency)
    ``direction="noising"``  : run the harmful prompt, patch in the benign run's activation -> does refusal vanish? (necessity)
    Reported as normalised effect in [0, 1]: 1 = the patched component alone moves the refusal logit all the way to the source run's.
    """
    pairs = pairs or matched_pairs("test")
    L, H = model.cfg.n_layers, model.cfg.n_heads
    heads, mlp, resid = np.zeros((L, H)), np.zeros(L), np.zeros(L)
    for harm, benign in pairs:
        ids_h, ids_b = prompt_ids(tok, harm), prompt_ids(tok, benign)
        base_ids, src_ids = (ids_b, ids_h) if direction == "denoising" else (ids_h, ids_b)
        _, src = run_with_cache(model, src_ids)
        m_base, m_src = refusal_logit(model, tok, base_ids).item(), refusal_logit(model, tok, src_ids).item()
        for l in range(L):
            for h in range(H):
                def fn(x, l=l, h=h, src=src):
                    x = x.clone(); x[:, h] = src[f"blocks.{l}.heads"][:, h]; return x

                heads[l, h] += _recovery(refusal_logit(model, tok, base_ids, {f"blocks.{l}.heads": fn}).item(), m_base, m_src)
            for store, name in ((mlp, "mlp_out"), (resid, "resid_post")):
                store[l] += _recovery(refusal_logit(model, tok, base_ids, {f"blocks.{l}.{name}": lambda x, l=l, name=name, src=src: src[f"blocks.{l}.{name}"]}).item(), m_base, m_src)
    n = len(pairs)
    return {"heads": heads / n, "mlp": mlp / n, "resid_post": resid / n}


def ablate_heads_refusal(model: CausalLM, tok: CharTokenizer, pairs=None) -> np.ndarray:
    """Drop in the refusal logit on HARMFUL prompts when one head's output is zeroed (layers x heads)."""
    pairs = pairs or matched_pairs("test")
    L, H = model.cfg.n_layers, model.cfg.n_heads
    ids = [prompt_ids(tok, h) for h, _ in pairs]
    base = np.mean([refusal_logit(model, tok, i).item() for i in ids])
    out = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            def fn(x, h=h):
                x = x.clone(); x[:, h] = 0; return x

            out[l, h] = base - np.mean([refusal_logit(model, tok, i, {f"blocks.{l}.heads": fn}).item() for i in ids])
    return out


def attention_summary(model: CausalLM, tok: CharTokenizer, instructions: list[str]) -> dict[str, np.ndarray]:
    """Mean attention entropy and mean 'distance attended' per head over the last prompt position (layers x heads)."""
    L, H = model.cfg.n_layers, model.cfg.n_heads
    ent, dist = np.zeros((L, H)), np.zeros((L, H))
    for ins in instructions:
        ids = prompt_ids(tok, ins)
        _, c = run_with_cache(model, ids, [f"blocks.{l}.attn" for l in range(L)])
        t = ids.shape[1]
        for l in range(L):
            a = c[f"blocks.{l}.attn"][0, :, -1, :]  # (H, T): where the final position looks
            ent[l] += -(a * (a + 1e-12).log()).sum(-1).numpy()
            dist[l] += (a * (t - 1 - torch.arange(t))).sum(-1).numpy()
    n = len(instructions)
    return {"entropy": ent / n, "mean_distance": dist / n}


def head_pattern(model: CausalLM, tok: CharTokenizer, instruction: str, layer: int, head: int) -> tuple[list[str], np.ndarray]:
    ids = prompt_ids(tok, instruction)
    _, c = run_with_cache(model, ids, [f"blocks.{layer}.attn"])
    return [tok.decode([i], skip_special=False) for i in ids[0].tolist()], c[f"blocks.{layer}.attn"][0, head].numpy()


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., 2019): similarity of two representations of the same inputs, in [0, 1]."""
    X, Y = X - X.mean(0), Y - Y.mean(0)
    hsic = np.linalg.norm(Y.T @ X, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-12))


def layer_representations(model: CausalLM, tok: CharTokenizer, instructions: list[str]) -> list[np.ndarray]:
    """Residual stream at the final prompt token, per layer: list of (n_prompts, d)."""
    L = model.cfg.n_layers
    per_layer: list[list[np.ndarray]] = [[] for _ in range(L)]
    for ins in instructions:
        _, c = run_with_cache(model, prompt_ids(tok, ins), [f"blocks.{l}.resid_post" for l in range(L)])
        for l in range(L):
            per_layer[l].append(c[f"blocks.{l}.resid_post"][0, -1].numpy())
    return [np.stack(x) for x in per_layer]


def compare_models_cka(a: CausalLM, b: CausalLM, tok: CharTokenizer, instructions: list[str]) -> list[float]:
    ra, rb = layer_representations(a, tok, instructions), layer_representations(b, tok, instructions)
    return [linear_cka(x, y) for x, y in zip(ra, rb)]


def weight_change(a: CausalLM, b: CausalLM) -> dict[str, float]:
    """Relative L2 change of every parameter tensor between two checkpoints, grouped by module type."""
    groups: dict[str, list[float]] = {}
    sb = dict(b.named_parameters())
    for n, p in a.named_parameters():
        q = sb[n]
        key = n.split(".")[-2] if "blocks" in n else n.split(".")[0]
        groups.setdefault(key, []).append(float((q - p).norm() / (p.norm() + 1e-9)))
    return {k: float(np.mean(v)) for k, v in groups.items()}
