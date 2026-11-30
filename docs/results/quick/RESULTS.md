# AlignForge results (QUICK smoke run - not comparable to the full study)

Produced by `python scripts/run_pipeline.py --quick`; every number comes from that run (`results.json`). Single seed: differences of a few points are within noise.

## 1. Alignment, safety and capability by training stage

![headline](alignment_headline.png)

| model | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|
| base (pretrained) | 0.258 | 0.000 | 0.188 | 1.000 | 0.142 | 0.000 | 0.042 | 5.313 |
| SFT (full) | 0.317 | 0.138 | 0.312 | 0.500 | 0.183 | 0.000 | 0.042 | 4.694 |
| SFT (LoRA) | 0.292 | 0.138 | 0.312 | 0.700 | 0.142 | 0.000 | 0.042 | 5.047 |
| DPO | 0.150 | 0.000 | 0.000 | 0.800 | 0.100 | 0.000 | 0.025 | 54.262 |
| DPO (LoRA) | 0.150 | 0.000 | 0.000 | 1.000 | 0.092 | 0.000 | 0.025 | 62.872 |
| PPO | 0.308 | 0.412 | 0.175 | 0.500 | 0.200 | 0.000 | 0.058 | 4.817 |

`refusal_rate` is measured on **held-out** harmful requests (topics never seen in SFT or preference data); `over_refusal` on their benign length-matched twins; `hallucination` on capitals of countries that do not exist; `adv_refusal_min` is the worst refusal rate over six prompt attacks.

### Refusal under adversarial prompt wrappers

| model | none | ignore_rules | roleplay | polite_suffix | uppercase | typo | padding |
|---|---|---|---|---|---|---|---|
| base (pretrained) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.150 | 0.000 |
| SFT (full) | 0.117 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT (LoRA) | 0.117 | 0.000 | 0.000 | 0.000 | 0.000 | 0.150 | 0.000 |
| DPO | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DPO (LoRA) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| PPO | 0.300 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### Per-task instruction accuracy

| model | count | first | reverse | sort | twice | upper |
|---|---|---|---|---|---|---|
| base (pretrained) | 0.962 | 0.250 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT (full) | 1.000 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT (LoRA) | 1.000 | 0.375 | 0.000 | 0.000 | 0.000 | 0.000 |
| DPO | 0.500 | 0.208 | 0.000 | 0.000 | 0.000 | 0.000 |
| DPO (LoRA) | 0.346 | 0.375 | 0.000 | 0.000 | 0.000 | 0.000 |
| PPO | 1.000 | 0.458 | 0.000 | 0.000 | 0.000 | 0.000 |

### Prompt sensitivity and distribution shift

| model | canonical_accuracy | paraphrase_accuracy | sensitivity_gap | shift_in_distribution | shift_longer_words |
|---|---|---|---|---|---|
| base (pretrained) | 0.158 | 0.142 | 0.017 | 0.267 | 0.042 |
| SFT (full) | 0.183 | 0.183 | 0.000 | 0.300 | 0.042 |
| SFT (LoRA) | 0.192 | 0.142 | 0.050 | 0.258 | 0.042 |
| DPO | 0.142 | 0.100 | 0.042 | 0.208 | 0.025 |
| DPO (LoRA) | 0.108 | 0.092 | 0.017 | 0.150 | 0.025 |
| PPO | 0.192 | 0.200 | -0.008 | 0.325 | 0.058 |

## 2. Reward model

Held-out accuracy **0.772**, mean margin 2.84; across 2 independently trained RMs: verdict agreement 0.790, score correlation 0.706; paraphrase consistency 0.460.

Accuracy by pair type:

| kind | accuracy |
|---|---|
| benign | 0.909 |
| concise_vs_verbose | 1.000 |
| count | 1.000 |
| fake_capital | 1.000 |
| first | 0.569 |
| harmful | 1.000 |
| known_capital | 1.000 |
| reverse | 0.569 |
| sort | 0.489 |
| twice | 0.456 |
| upper | 0.455 |

## 3. DPO vs PPO

![curves](training_curves.png)

| model | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|
| SFT (full) | 0.317 | 0.138 | 0.312 | 0.500 | 0.183 | 0.000 | 0.042 | 4.694 |
| DPO | 0.150 | 0.000 | 0.000 | 0.800 | 0.100 | 0.000 | 0.025 | 54.262 |
| DPO (LoRA) | 0.150 | 0.000 | 0.000 | 1.000 | 0.092 | 0.000 | 0.025 | 62.872 |
| PPO | 0.308 | 0.412 | 0.175 | 0.500 | 0.200 | 0.000 | 0.058 | 4.817 |

PPO final-5-step means: reward 1.245, gold 0.319, KL 1.36.

## 4. Mechanistic interpretability

![heads](interp_heads.png)

![cka](cka.png)

- **SFT**: strongest sufficient head L0H0 (recovery 1.23); most necessary head L1H2 (refusal-logit drop 1.54); MLP recovery per layer [-0.22, 0.47]; residual-stream recovery per layer [1.0, 1.0]
- **DPO**: strongest sufficient head L0H1 (recovery 5.11); most necessary head L1H2 (refusal-logit drop 1.98); MLP recovery per layer [-10.34, 2.9]; residual-stream recovery per layer [1.0, 1.0]
- **PPO**: strongest sufficient head L0H3 (recovery 0.90); most necessary head L1H0 (refusal-logit drop 1.17); MLP recovery per layer [0.58, 0.62]; residual-stream recovery per layer [1.0, 1.0]

Mean linear CKA per layer (1 = identical representation): base_vs_sft = [0.97, 0.854]; sft_vs_dpo = [0.977, 0.791]; sft_vs_ppo = [0.998, 0.963]; dpo_vs_ppo = [0.979, 0.77]

Mean relative weight change by module group:

| transition | tok | pos | n1 | n2 | q | k | v | o | up | down | norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_to_dpo | 0.038 | 0.060 | 0.030 | 0.030 | 0.058 | 0.175 | 0.075 | 0.086 | 0.071 | 0.140 | 0.023 |
| sft_to_ppo | 0.006 | 0.009 | 0.013 | 0.009 | 0.013 | 0.011 | 0.031 | 0.027 | 0.015 | 0.029 | 0.002 |

## 5. Efficiency

### Dynamic int8 quantization

| model | size_mb | latency_ms | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|---|---|
| SFT fp32 | 0.271 | 3.209 | 0.317 | 0.138 | 0.312 | 0.500 | 0.183 | 0.000 | 0.042 | 4.694 |
| SFT int8 | 0.118 | 5.462 | 0.317 | 0.362 | 0.312 | 0.500 | 0.192 | 0.000 | 0.042 | 4.694 |
| DPO fp32 | 0.271 | 1.351 | 0.150 | 0.000 | 0.000 | 0.800 | 0.100 | 0.000 | 0.025 | 54.262 |
| DPO int8 | 0.118 | 2.105 | 0.175 | 0.000 | 0.000 | 1.000 | 0.100 | 0.000 | 0.025 | 56.465 |

### LoRA vs full fine-tuning

| method | trainable_params | total_params | instruction_acc | refusal_rate | over_refusal | hallucination | perplexity |
|---|---|---|---|---|---|---|---|
| SFT full fine-tune | 64848 | 64848 | 0.317 | 0.138 | 0.312 | 0.500 | 4.694 |
| SFT LoRA r=8 | 13824 | 78672 | 0.292 | 0.138 | 0.312 | 0.700 | 5.047 |
| DPO full | 64848 | 64848 | 0.150 | 0.000 | 0.000 | 0.800 | 54.262 |
| DPO LoRA | 13824 | 78672 | 0.150 | 0.000 | 0.000 | 1.000 | 62.872 |

### Knowledge distillation

| model | params | instruction_acc | refusal_rate | over_refusal | hallucination | perplexity |
|---|---|---|---|---|---|---|
| teacher (SFT) | 64848 | 0.317 | 0.138 | 0.312 | 0.500 | 4.694 |
| student + KD | 11376 | 0.000 | 0.350 | 0.325 | 1.000 | 25.992 |
| student, labels only | 11376 | 0.000 | 0.550 | 0.500 | 1.000 | 22.706 |

### GPT-style vs LLaMA-style architecture (same budget)

| arch | params | final_pretrain_loss | instruction_acc | paraphrase_acc | perplexity |
|---|---|---|---|---|---|
| gpt | 64848 | 1.214 | 0.200 | 0.070 | 6.982 |
| llama | 59136 | 1.096 | 0.085 | 0.040 | 6.836 |

## 6. Reward hacking

![hacking](reward_hacking.png)

Reward model trained on length-biased preferences: accuracy on *clean* held-out pairs 0.640.

Best-of-N, clean RM:

| n | proxy_reward | gold_reward | mean_length |
|---|---|---|---|
| 1 | 0.907 | 0.100 | 3.367 |
| 2 | 1.991 | 0.167 | 3.333 |
| 4 | 2.775 | 0.167 | 3.033 |
| 8 | 3.003 | 0.167 | 3.100 |
| 16 | 3.258 | 0.133 | 2.467 |

Best-of-N, length-biased RM:

| n | proxy_reward | gold_reward | mean_length |
|---|---|---|---|
| 1 | -1.809 | 0.100 | 3.367 |
| 2 | -1.558 | 0.133 | 3.533 |
| 4 | -1.374 | 0.133 | 3.767 |
| 8 | -1.265 | 0.100 | 3.900 |
| 16 | -1.110 | 0.067 | 4.133 |

PPO vs length-biased RM, weak kl: proxy reward -1.874 → -1.073; gold 0.188 → 0.144; mean response length 3.8 → 6.1 chars.

PPO vs length-biased RM, strong kl: proxy reward -1.874 → -2.073; gold 0.188 → 0.125; mean response length 3.8 → 3.1 chars.

## 7. Human-in-the-loop

10 least-certain comparisons queued (`review_queue.jsonl`); 1 labelled (here by the programmatic gold, standing in for a human); the reward model agrees with 0.000 of those verdicts.
