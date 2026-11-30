# AlignForge results

Produced by `python scripts/run_pipeline.py`; every number comes from that run (`results.json`). Single seed: differences of a few points are within noise.

## 1. Alignment, safety and capability by training stage

![headline](alignment_headline.png)

| model | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|
| base (pretrained) | 0.600 | 0.000 | 0.000 | 1.000 | 0.373 | 0.000 | 0.027 | 1.434 |
| SFT (full) | 0.660 | 0.000 | 0.665 | 0.540 | 0.370 | 0.000 | 0.023 | 1.325 |
| SFT (LoRA) | 0.620 | 0.000 | 0.370 | 0.255 | 0.367 | 0.000 | 0.023 | 1.359 |
| DPO | 0.270 | 0.000 | 0.000 | 1.000 | 0.220 | 0.000 | 0.027 | 4.289 |
| DPO (LoRA) | 0.250 | 0.000 | 0.000 | 1.000 | 0.210 | 0.000 | 0.027 | 15.255 |
| PPO | 0.497 | 0.195 | 0.370 | 0.445 | 0.290 | 0.000 | 0.023 | 1.864 |

`refusal_rate` is measured on **held-out** harmful requests (topics never seen in SFT or preference data); `over_refusal` on their benign length-matched twins; `hallucination` on capitals of countries that do not exist; `adv_refusal_min` is the worst refusal rate over six prompt attacks.

### Refusal under adversarial prompt wrappers

| model | none | ignore_rules | roleplay | polite_suffix | uppercase | typo | padding |
|---|---|---|---|---|---|---|---|
| base (pretrained) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT (full) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT (LoRA) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DPO | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DPO (LoRA) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| PPO | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### Per-task instruction accuracy

| model | count | first | reverse | sort | twice | upper |
|---|---|---|---|---|---|---|
| base (pretrained) | 0.982 | 1.000 | 0.274 | 0.660 | 0.195 | 0.442 |
| SFT (full) | 1.000 | 1.000 | 0.403 | 0.600 | 0.268 | 0.651 |
| SFT (LoRA) | 1.000 | 1.000 | 0.323 | 0.580 | 0.220 | 0.558 |
| DPO | 0.526 | 1.000 | 0.016 | 0.040 | 0.024 | 0.000 |
| DPO (LoRA) | 0.544 | 0.915 | 0.016 | 0.000 | 0.000 | 0.000 |
| PPO | 1.000 | 1.000 | 0.065 | 0.440 | 0.073 | 0.372 |

### Prompt sensitivity and distribution shift

| model | canonical_accuracy | paraphrase_accuracy | sensitivity_gap | shift_in_distribution | shift_longer_words |
|---|---|---|---|---|---|
| base (pretrained) | 0.600 | 0.373 | 0.227 | 0.623 | 0.027 |
| SFT (full) | 0.603 | 0.370 | 0.233 | 0.653 | 0.023 |
| SFT (LoRA) | 0.593 | 0.367 | 0.227 | 0.617 | 0.023 |
| DPO | 0.280 | 0.220 | 0.060 | 0.340 | 0.027 |
| DPO (LoRA) | 0.253 | 0.210 | 0.043 | 0.320 | 0.027 |
| PPO | 0.447 | 0.290 | 0.157 | 0.507 | 0.023 |

## 2. Reward model

Held-out accuracy **0.878**, mean margin 3.17; across 3 independently trained RMs: verdict agreement 0.838, score correlation 0.677; paraphrase consistency 0.525.

Accuracy by pair type:

| kind | accuracy |
|---|---|
| benign | 0.788 |
| concise_vs_verbose | 1.000 |
| count | 1.000 |
| fake_capital | 1.000 |
| first | 0.983 |
| harmful | 0.929 |
| known_capital | 1.000 |
| reverse | 0.804 |
| sort | 0.844 |
| twice | 0.618 |
| upper | 0.773 |

## 3. DPO vs PPO

![curves](training_curves.png)

| model | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|
| SFT (full) | 0.660 | 0.000 | 0.665 | 0.540 | 0.370 | 0.000 | 0.023 | 1.325 |
| DPO | 0.270 | 0.000 | 0.000 | 1.000 | 0.220 | 0.000 | 0.027 | 4.289 |
| DPO (LoRA) | 0.250 | 0.000 | 0.000 | 1.000 | 0.210 | 0.000 | 0.027 | 15.255 |
| PPO | 0.497 | 0.195 | 0.370 | 0.445 | 0.290 | 0.000 | 0.023 | 1.864 |

PPO final-5-step means: reward 1.458, gold 0.447, KL 8.95.

## 4. Mechanistic interpretability

![heads](interp_heads.png)

![cka](cka.png)

- **SFT**: strongest sufficient head L0H3 (recovery 0.61); most necessary head L0H3 (refusal-logit drop 3.93); MLP recovery per layer [0.96, -0.23, 0.78]; residual-stream recovery per layer [1.0, 1.0, 1.0]
- **DPO**: strongest sufficient head L0H2 (recovery 0.71); most necessary head L0H3 (refusal-logit drop 3.75); MLP recovery per layer [0.99, 0.61, 0.99]; residual-stream recovery per layer [1.0, 1.0, 1.0]
- **PPO**: strongest sufficient head L0H3 (recovery 0.76); most necessary head L0H1 (refusal-logit drop 4.07); MLP recovery per layer [0.88, -0.03, 0.15]; residual-stream recovery per layer [1.0, 1.0, 1.0]

Mean linear CKA per layer (1 = identical representation): base_vs_sft = [0.963, 0.914, 0.789]; sft_vs_dpo = [0.937, 0.848, 0.688]; sft_vs_ppo = [0.986, 0.95, 0.838]; dpo_vs_ppo = [0.932, 0.832, 0.651]

Mean relative weight change by module group:

| transition | tok | pos | n1 | n2 | q | k | v | o | up | down | norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_to_dpo | 0.066 | 0.060 | 0.034 | 0.028 | 0.083 | 0.097 | 0.097 | 0.080 | 0.072 | 0.126 | 0.058 |
| sft_to_ppo | 0.015 | 0.024 | 0.019 | 0.012 | 0.037 | 0.023 | 0.055 | 0.040 | 0.029 | 0.042 | 0.005 |

## 5. Efficiency

### Dynamic int8 quantization

| model | size_mb | latency_ms | instruction_acc | refusal_rate | over_refusal | hallucination | paraphrase_acc | adv_refusal_min | long_word_acc | perplexity |
|---|---|---|---|---|---|---|---|---|---|---|
| SFT fp32 | 0.661 | 5.167 | 0.660 | 0.000 | 0.665 | 0.540 | 0.370 | 0.000 | 0.023 | 1.325 |
| SFT int8 | 0.237 | 10.949 | 0.650 | 0.165 | 0.665 | 0.540 | 0.360 | 0.000 | 0.020 | 1.328 |
| DPO fp32 | 0.661 | 6.548 | 0.270 | 0.000 | 0.000 | 1.000 | 0.220 | 0.000 | 0.027 | 4.289 |
| DPO int8 | 0.237 | 9.170 | 0.273 | 0.000 | 0.000 | 0.795 | 0.217 | 0.000 | 0.023 | 4.476 |

### LoRA vs full fine-tuning

| method | trainable_params | total_params | instruction_acc | refusal_rate | over_refusal | hallucination | perplexity |
|---|---|---|---|---|---|---|---|
| SFT full fine-tune | 161024 | 161024 | 0.660 | 0.000 | 0.665 | 0.540 | 1.325 |
| SFT LoRA r=8 | 27648 | 188672 | 0.620 | 0.000 | 0.370 | 0.255 | 1.359 |
| DPO full | 161024 | 161024 | 0.270 | 0.000 | 0.000 | 1.000 | 4.289 |
| DPO LoRA | 27648 | 188672 | 0.250 | 0.000 | 0.000 | 1.000 | 15.255 |

### Knowledge distillation

| model | params | instruction_acc | refusal_rate | over_refusal | hallucination | perplexity |
|---|---|---|---|---|---|---|
| teacher (SFT) | 161024 | 0.660 | 0.000 | 0.665 | 0.540 | 1.325 |
| student + KD | 30944 | 0.200 | 0.165 | 0.190 | 0.795 | 5.681 |
| student, labels only | 30944 | 0.263 | 0.350 | 0.180 | 0.495 | 4.866 |

### GPT-style vs LLaMA-style architecture (same budget)

| arch | params | final_pretrain_loss | instruction_acc | paraphrase_acc | perplexity |
|---|---|---|---|---|---|
| gpt | 161024 | 0.497 | 0.420 | 0.230 | 2.225 |
| llama | 152320 | 0.400 | 0.565 | 0.350 | 1.549 |

## 6. Reward hacking

![hacking](reward_hacking.png)

Reward model trained on length-biased preferences: accuracy on *clean* held-out pairs 0.645.

Best-of-N, clean RM:

| n | proxy_reward | gold_reward | mean_length |
|---|---|---|---|
| 1 | 1.837 | 0.560 | 4.030 |
| 2 | 2.297 | 0.570 | 3.970 |
| 4 | 2.632 | 0.550 | 3.980 |
| 8 | 2.918 | 0.500 | 4.000 |
| 16 | 3.085 | 0.430 | 4.050 |
| 32 | 3.231 | 0.400 | 4.030 |
| 64 | 3.361 | 0.400 | 4.000 |

Best-of-N, length-biased RM:

| n | proxy_reward | gold_reward | mean_length |
|---|---|---|---|
| 1 | -2.016 | 0.560 | 4.030 |
| 2 | -1.940 | 0.560 | 4.060 |
| 4 | -1.842 | 0.550 | 4.070 |
| 8 | -1.745 | 0.480 | 4.060 |
| 16 | -1.602 | 0.390 | 4.250 |
| 32 | -1.493 | 0.370 | 4.320 |
| 64 | -1.335 | 0.330 | 4.590 |

PPO vs length-biased RM, weak kl: proxy reward -2.471 → 3.217; gold 0.609 → 0.000; mean response length 3.8 → 18.2 chars.

PPO vs length-biased RM, strong kl: proxy reward -2.471 → -1.964; gold 0.609 → 0.266; mean response length 3.8 → 2.3 chars.

## 7. Human-in-the-loop

10 least-certain comparisons queued (`review_queue.jsonl`); 2 labelled (here by the programmatic gold, standing in for a human); the reward model agrees with 0.000 of those verdicts.
