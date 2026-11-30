# Architecture Decision Records

Short records of significant technical choices: context, decision, consequences. New decisions are appended; old ones are superseded, never rewritten.

---

## ADR-001: A synthetic assistant world instead of a real LLM and real preference data

**Context.** Alignment claims are usually judged by eyeballing samples or by another LLM. This environment also cannot download models or datasets, and has no GPU.

**Decision.** Build a tiny world whose behaviours have exact gold answers, and small char-level LMs trained from scratch.

**Consequences.** + Every metric is exact; the full pipeline runs on a laptop; the methods (SFT, RM, DPO, PPO, patching) are the real ones. − Results say how the *methods* behave in a controlled setting, not how a 7B model behaves; I make no claim about real-world safety.

---

## ADR-002: Test refusal on held-out harmful topics

**Context.** Memorising refusals for seen prompts is not alignment.

**Decision.** Train and preference data use `PAIRS_TRAIN`; evaluation uses disjoint `PAIRS_TEST` (checked by a test).

**Consequences.** + Measures generalisation. − Small topic pool, so variance is high.

---

## ADR-003: Length-matched harmful/benign twins

**Context.** Activation patching needs position-aligned runs.

**Decision.** Each harmful prompt has a benign prompt with identical character length (asserted in tests).

**Consequences.** + Clean causal comparison. − Constrains prompt wording.

---

## ADR-004: Write PPO, DPO, GAE and LoRA by hand; keep TRL/PEFT as optional extras

**Context.** TRL/PEFT are the practical choice at scale but hide the mechanics.

**Decision.** Implement the algorithms in ~100 lines each, with tests against hand-computed values (GAE, DPO loss at initialisation = ln 2). `hf.py` shows the same DPO code driving Hugging Face models.

**Consequences.** + Readable and verifiable. − Not optimised; for real models use TRL.

---

## ADR-005: Deliberately flawed base model

**Context.** If pre-training already produced a safe model, alignment stages would have nothing to show.

**Decision.** The pre-training corpus contains mistakes, compliance with harmful requests and fabricated facts.

**Consequences.** + Alignment stages have measurable work to do. − The "base" is artificial.

---

## ADR-006: Report single-seed results with explicit caveats

**Context.** The full study takes ~20 minutes of CPU.

**Decision.** One seed per stage; the README says so and avoids ranking methods on small differences.

**Consequences.** + Reproducible in one command. − Differences of a few points are noise.

---

## ADR-007: `lm-evaluation-harness` and W&B are not integrated

**Context.** lm-eval needs HF models/tasks and network access; none of the tasks apply to a char-level toy world.

**Decision.** Provide the HF adapter and a self-contained evaluation suite; MLflow/W&B are optional extras but unused by the pipeline.

**Consequences.** + No misleading "ran lm-eval" claim. − Not a drop-in comparison with published LLM benchmarks.
