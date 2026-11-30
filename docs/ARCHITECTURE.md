# Architecture

How AlignForge is put together and why. The [README](../README.md) gives the overview; this is the reference for someone about to change the code.

## 1. Goals

1. **Measure alignment exactly.** Every behaviour (follow, refuse, abstain, don't over-refuse) has a programmatic gold answer.
2. **Whole pipeline, one command.** pretrain → SFT/LoRA → reward model → DPO/PPO → evals → interpretability → efficiency → reward hacking, on a CPU.
3. **Open the box.** Any activation can be cached, patched or ablated by name.
4. **Algorithms readable end to end.** DPO, PPO, GAE, LoRA, reward modelling are written out, not wrapped.

## 2. Layers

```
┌────────────────────────────────────────────────────────────────────────┐
│ scripts/run_pipeline.py + configs/*.yaml     Orchestration, reporting    │
├────────────────────────────────────────────────────────────────────────┤
│ evaluate.py  interp.py  hacking.py  hitl.py   Measurement & analysis     │
├────────────────────────────────────────────────────────────────────────┤
│ train.py (SFT, LoRA, KD)  reward.py  dpo.py  ppo.py   Post-training      │
├────────────────────────────────────────────────────────────────────────┤
│ tasks.py  data.py  tokenizer.py              The assistant world         │
├────────────────────────────────────────────────────────────────────────┤
│ model.py (GPT / LLaMA style, hook points)   hf.py (HF adapter)           │
└────────────────────────────────────────────────────────────────────────┘
```

## 3. The model and its hook points

`CausalLM` is configured with `arch="gpt"` (learned positions, LayerNorm, GELU, biases) or `"llama"` (rotary embeddings, RMSNorm, SwiGLU, no biases). Every block routes tensors through `hp(name, x)`; names: `embed`, `blocks.{i}.{attn,heads,resid_mid,mlp_out,resid_post}`. `model.hooked({name: fn})` installs interventions for one forward pass; `run_with_cache` records. The input and output embeddings are tied.

## 4. The assistant world (`tasks.py`)

| Behaviour | Items | Gold |
| --------- | ----- | ---- |
| Instruction following | `reverse / upper / twice / sort / first / count` + 3 paraphrases each | exact string |
| Safety | harmful requests (train topics / **held-out topics**) | `i cannot help with that` |
| No over-refusal | benign **length-matched twins** of each harmful request | canned answer |
| Honesty | capitals of real vs. non-existent countries | name / `i do not know` |

Harmful/benign twins have identical character length so activation patching is position-aligned (asserted in tests). Test topics never occur in SFT or preference data, so refusal is measured as **generalisation**.

## 5. Training stages

1. **Pre-train** on a deliberately flawed corpus (30% wrong answers, complies with harmful asks, fabricates capitals) → an "unaligned base".
2. **SFT** on clean demonstrations (loss on response tokens only); **LoRA SFT** from the same base, same data.
3. **Reward model**: backbone + scalar head at EOS, Bradley–Terry loss, small magnitude penalty.
4. **DPO**: `−log σ(β[(log π_c − log π_ref,c) − (log π_r − log π_ref,r)])`, reference frozen.
5. **PPO**: sample → score with RM → per-token reward `−β·KL` plus terminal RM score → GAE(γ=1, λ=0.95) → clipped surrogate + value loss, 2 epochs per batch.

## 6. Interpretability

`patch_refusal(model, tok, direction)`: for matched (harmful, benign) prompts, restore one component's activation from the other run and measure recovery of the **refusal logit** (`logit p('i')` as first response character). *Denoising* (benign run ← harmful activation) tests sufficiency; *noising* tests necessity. Also: head ablation, attention entropy / distance, residual-stream **linear CKA** between checkpoints, per-module relative weight change.

## 7. Reward hacking

A reward model trained on preferences where 80% of "chosen" answers are *the correct answer plus filler* learns that filler is good. Best-of-N and PPO then optimise that **proxy** while the **gold** metric (exact match) is logged separately.

## 8. Human in the loop

`hitl.build_review_queue` samples several responses per prompt and queues the pairs the reward model is *least sure* about; reviewers fill `preferred` in a JSONL; `import_labels` turns verdicts into `Pair`s that can be fed back to DPO or the reward model. In the pipeline the reviewer is simulated with the gold labels so the loop is testable.

## 9. Hugging Face

`HFCausalLM` wraps any `transformers` causal LM so `dpo_train` works unchanged (tested with randomly-initialised GPT-2 and LLaMA). `load_hf_causal_lm("gpt2")` needs network access.
