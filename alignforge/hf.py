"""Bridge to Hugging Face models: the DPO / evaluation code only needs ``model(ids) -> logits``, which HF causal LMs provide.

``HFCausalLM`` wraps any ``transformers`` causal LM (GPT-2, LLaMA, ...) so it can be dropped into ``dpo_train`` / ``evaluate``.
Real checkpoints need network access (``from_pretrained``); ``tiny_hf_model`` builds a randomly-initialised GPT-2 / LLaMA locally, which is how
the tests exercise this path offline.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HFCausalLM(nn.Module):
    def __init__(self, hf_model, cfg_like):
        super().__init__()
        self.hf = hf_model
        self.cfg = cfg_like  # needs .max_len, .vocab_size, .d_model, .n_layers, .n_heads

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.hf(input_ids=ids).logits

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        return self.hf(input_ids=ids, output_hidden_states=True).hidden_states[-1]

    @property
    def lm_head(self):
        return self.hf.get_output_embeddings()


def load_hf_causal_lm(name_or_path: str, **kw) -> HFCausalLM:
    """Load a pretrained checkpoint (e.g. 'gpt2', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'). Requires network or a local path."""
    from types import SimpleNamespace

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(name_or_path)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, **kw)
    return HFCausalLM(model, SimpleNamespace(max_len=getattr(cfg, "max_position_embeddings", 1024), vocab_size=cfg.vocab_size,
                                              d_model=cfg.hidden_size, n_layers=cfg.num_hidden_layers, n_heads=cfg.num_attention_heads))


def tiny_hf_model(arch: str = "gpt2", vocab_size: int = 73, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, max_len: int = 96) -> HFCausalLM:
    from types import SimpleNamespace

    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

    if arch == "gpt2":
        m = GPT2LMHeadModel(GPT2Config(vocab_size=vocab_size, n_embd=d_model, n_layer=n_layers, n_head=n_heads, n_positions=max_len, n_ctx=max_len))
    elif arch == "llama":
        m = LlamaForCausalLM(LlamaConfig(vocab_size=vocab_size, hidden_size=d_model, intermediate_size=2 * d_model, num_hidden_layers=n_layers,
                                         num_attention_heads=n_heads, max_position_embeddings=max_len))
    else:
        raise ValueError(arch)
    return HFCausalLM(m, SimpleNamespace(max_len=max_len, vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads))
