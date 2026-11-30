# Changelog

## 0.1.0

### Added
- Character-level tokenizer and two small causal LMs in one class: GPT-style (learned positions, LayerNorm, GELU) and LLaMA-style (RoPE, RMSNorm, SwiGLU), with TransformerLens-style named hook points.
- A programmatically-checkable "assistant world" (instructions, refusals, honesty, over-refusal) so alignment is measured, not eyeballed.
- Pre-training on a noisy corpus, SFT, LoRA (own implementation, mergeable), knowledge distillation.
- Bradley–Terry reward model with accuracy / seed-agreement / paraphrase-consistency metrics.
- DPO, and PPO with KL penalty, value head and GAE, written out in full.
- Safety suite: instruction following, held-out refusal, over-refusal, hallucination, prompt sensitivity, 6 adversarial wrappers, distribution shift, perplexity.
- Mechanistic interpretability: activation patching (heads, MLPs, residual stream), head ablation, attention summaries, CKA, weight-change analysis.
- Reward-hacking study (best-of-N and PPO against a length-biased reward model), human-in-the-loop queue/label/import.
- Dynamic int8 quantization with before/after safety evaluation; Hugging Face adapter (GPT-2 / LLaMA) that plugs into DPO.
- YAML experiment configs (`default`, `quick`), CI, Docker.
