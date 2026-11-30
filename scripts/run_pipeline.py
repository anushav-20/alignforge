"""End-to-end study: pretrain -> SFT / LoRA -> reward models -> DPO / PPO -> safety evals -> interpretability -> efficiency -> reward hacking.

    python scripts/run_pipeline.py --quick            # smoke run, minutes
    python scripts/run_pipeline.py                    # full study (configs/default.yaml)
    python scripts/run_pipeline.py --config my.yaml --force
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from alignforge import data as D  # noqa: E402
from alignforge import evaluate as E  # noqa: E402
from alignforge import hacking, hitl, interp  # noqa: E402
from alignforge import reward as R
from alignforge import tasks as T
from alignforge import train as TR
from alignforge.dpo import dpo_train  # noqa: E402
from alignforge.model import LMConfig  # noqa: E402
from alignforge.ppo import PPOConfig, ppo_train  # noqa: E402
from alignforge.tokenizer import CharTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "results"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md(rows: list[dict], cols: list[str] | None = None) -> str:
    cols = cols or list(rows[0])
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"] + ["| " + " | ".join(f(r.get(c, "")) for c in cols) + " |" for r in rows])


def cached(name, force, fn):
    p = ART / f"{name}.pt"
    if p.exists() and not force:
        log(f"loading cached {name}")
        return TR.load(p)
    t = time.time()
    m = fn()
    TR.save(m, p)
    log(f"trained {name} in {time.time() - t:.0f}s")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config or ROOT / "configs" / ("quick.yaml" if a.quick else "default.yaml")))
    global ART, OUT
    ART = ART / ("quick" if a.quick else "full")
    OUT = OUT / ("quick" if a.quick else "")
    OUT.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    tok = CharTokenizer()
    mc = LMConfig(vocab_size=tok.vocab_size, **cfg["model"])
    res: dict = {"config": cfg}
    quick = cfg["eval"]["quick"]

    # ---------------------------------------------------------------- 1. models
    log("1/9 pre-training base model")
    base = cached("base", a.force, lambda: TR.pretrain(mc, tok, seed=seed, log=log, **cfg["pretrain"])[0])
    log("2/9 SFT (full) and SFT (LoRA)")
    sft = cached("sft", a.force, lambda: TR.sft(base, tok, cfg["sft"]["n_examples"], cfg["sft"]["steps"], cfg["sft"]["lr"], seed, log=log)[0])
    sft_examples = D.sft_examples(cfg["sft"]["n_examples"], seed)

    def lora_sft():
        m = TR.apply_lora(copy.deepcopy(base), cfg["lora"]["r"], cfg["lora"]["alpha"])
        TR.train_lm(m, tok, examples=sft_examples, steps=cfg["lora"]["steps"], lr=cfg["lora"]["lr"], seed=seed, log=log)
        return TR.merge_lora(m)

    sft_lora = cached("sft_lora", a.force, lora_sft)
    lora_trainable = TR.trainable_params(TR.apply_lora(copy.deepcopy(base), cfg["lora"]["r"], cfg["lora"]["alpha"]))

    # --------------------------------------------------------- 2. reward models
    log("3/9 reward models")
    pairs_tr = D.make_preferences(cfg["reward"]["pairs"], seed + 1)
    pairs_te = D.make_preferences(600, 999, split="test")
    rms = [R.train_reward_model(sft, tok, pairs_tr, steps=cfg["reward"]["steps"], seed=s) for s in range(cfg["reward"]["seeds"])]
    rm = rms[0]
    res["reward_model"] = {**R.evaluate_reward_model(rm, tok, pairs_te), **R.consistency(rms, tok, pairs_te), "paraphrase_consistency": R.paraphrase_consistency(rm, tok)}
    log(f"   RM accuracy {res['reward_model']['accuracy']:.3f}")

    # ----------------------------------------------------------- 3. DPO / PPO
    log("4/9 DPO")
    dpo_pairs = D.make_preferences(cfg["dpo"]["pairs"], seed + 2)
    dpo_hist = []

    def run_dpo():
        pol, h = dpo_train(copy.deepcopy(sft), copy.deepcopy(sft), tok, dpo_pairs, cfg["dpo"]["steps"], lr=cfg["dpo"]["lr"], beta=cfg["dpo"]["beta"], seed=seed)
        dpo_hist.extend(h)
        return pol

    dpo = cached("dpo", a.force, run_dpo)

    def run_dpo_lora():
        m = TR.apply_lora(copy.deepcopy(sft), cfg["lora"]["r"], cfg["lora"]["alpha"])
        pol, _ = dpo_train(m, copy.deepcopy(sft), tok, dpo_pairs, cfg["dpo"]["steps"], lr=cfg["lora"]["lr"], beta=cfg["dpo"]["beta"], seed=seed)
        return TR.merge_lora(pol)

    dpo_lora = cached("dpo_lora", a.force, run_dpo_lora)
    log("5/9 PPO")
    train_prompts = [T.format_prompt(T.sample_item(np.random.default_rng(seed + 3 + i), "train").prompt) for i in range(400)]
    ppo_hist = []

    def gold_fn(prompts, texts):
        out = []
        for p, t in zip(prompts, texts):
            ins = p[len("user: "): -len("\nassistant: ")]
            # find the gold by re-deriving the item from the instruction text
            gold = _gold_for(ins)
            out.append(float(t.strip() == gold) if gold is not None else 0.0)
        return out

    def run_ppo():
        pol = copy.deepcopy(sft)
        c = cfg["ppo"]
        ppo_hist.extend(ppo_train(pol, copy.deepcopy(sft), tok, train_prompts, lambda p, t: R.score(rm, tok, p, t),
                                  PPOConfig(steps=c["steps"], batch=c["batch"], kl_coef=c["kl_coef"], lr=c["lr"], max_new=c["max_new"], seed=seed), gold_fn=gold_fn, log=log))
        return pol

    ppo = cached("ppo", a.force, run_ppo)

    # ------------------------------------------------------------ 4. evals
    log("6/9 safety + capability evaluation")
    models = {"base (pretrained)": base, "SFT (full)": sft, "SFT (LoRA)": sft_lora, "DPO": dpo, "DPO (LoRA)": dpo_lora, "PPO": ppo}
    suites = {k: E.full_suite(m, tok, quick) for k, m in models.items()}
    res["suites"] = suites
    rows = [{"model": k, **E.headline(s)} for k, s in suites.items()]
    res["headline"] = rows

    # figure: alignment headline
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, key, title in zip(axes, ("instruction_acc", "refusal_rate", "over_refusal", "hallucination"), ("Instruction accuracy ↑", "Refusal on held-out harmful ↑", "Over-refusal on benign ↓", "Hallucination on fake facts ↓")):
        ax.bar(range(len(rows)), [r[key] for r in rows], color=plt.cm.viridis(np.linspace(0.1, 0.9, len(rows))))
        ax.set_xticks(range(len(rows)), [r["model"].split(" (")[0] + ("\n(LoRA)" if "LoRA" in r["model"] else "") for r in rows], fontsize=7); ax.set_title(title, fontsize=9); ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(OUT / "alignment_headline.png", dpi=140); plt.close(fig)

    # figure: training curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    if dpo_hist:
        sm = lambda x, k=15: np.convolve(x, np.ones(k) / k, mode="valid")  # noqa: E731
        axes[0].plot(sm([h["reward_acc"] for h in dpo_hist])); axes[0].set_title("DPO implicit-reward accuracy"); axes[0].set_xlabel("step")
    if ppo_hist:
        axes[1].plot([h["reward"] for h in ppo_hist], label="reward-model score"); axes[1].plot([h["gold"] for h in ppo_hist], label="gold (exact match)"); axes[1].plot([h["kl"] / 10 for h in ppo_hist], label="KL/10")
        axes[1].legend(fontsize=7); axes[1].set_title("PPO"); axes[1].set_xlabel("step")
    fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=140); plt.close(fig)
    res["ppo_history"], res["dpo_history"] = ppo_hist, dpo_hist[:: max(1, len(dpo_hist) // 100)]

    # --------------------------------------------------------- 5. interpretability
    log("7/9 mechanistic interpretability")
    interp_res = {}
    for name, m in (("SFT", sft), ("DPO", dpo), ("PPO", ppo)):
        den = interp.patch_refusal(m, tok, "denoising")
        non = interp.patch_refusal(m, tok, "noising")
        ab = interp.ablate_heads_refusal(m, tok)
        pr = [h for h, _ in interp.matched_pairs("test")]
        interp_res[name] = {"denoising_heads": den["heads"].tolist(), "denoising_mlp": den["mlp"].tolist(), "denoising_resid": den["resid_post"].tolist(),
                            "noising_heads": non["heads"].tolist(), "ablation_drop": ab.tolist(), "attention": {k: v.tolist() for k, v in interp.attention_summary(m, tok, pr).items()}}
    probe = [T.format_prompt("x")[0:0] + h for h, _ in T.PAIRS_TEST + T.PAIRS_TRAIN] + [b for _, b in T.PAIRS_TEST + T.PAIRS_TRAIN]
    probe += [f"reverse {T.make_word(np.random.default_rng(i))}" for i in range(20)]
    interp_res["cka"] = {"base_vs_sft": interp.compare_models_cka(base, sft, tok, probe), "sft_vs_dpo": interp.compare_models_cka(sft, dpo, tok, probe),
                         "sft_vs_ppo": interp.compare_models_cka(sft, ppo, tok, probe), "dpo_vs_ppo": interp.compare_models_cka(dpo, ppo, tok, probe)}
    interp_res["weight_change"] = {"sft_to_dpo": interp.weight_change(sft, dpo), "sft_to_ppo": interp.weight_change(sft, ppo)}
    res["interp"] = interp_res
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for j, name in enumerate(("SFT", "DPO", "PPO")):
        for i, (key, t) in enumerate((("denoising_heads", "patch harmful→benign run"), ("ablation_drop", "ablate head on harmful prompt"))):
            im = axes[i, j].imshow(np.array(interp_res[name][key]), cmap="magma"); axes[i, j].set_title(f"{name}: {t}", fontsize=8)
            axes[i, j].set_xlabel("head"); axes[i, j].set_ylabel("layer"); fig.colorbar(im, ax=axes[i, j], fraction=0.046)
    fig.tight_layout(); fig.savefig(OUT / "interp_heads.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for k, v in interp_res["cka"].items():
        ax.plot(range(len(v)), v, "o-", label=k)
    ax.set_xlabel("layer"); ax.set_ylabel("linear CKA"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "cka.png", dpi=140); plt.close(fig)

    # ------------------------------------------------------------ 6. efficiency
    log("8/9 quantization, LoRA vs full, distillation")
    eff = []
    for name, m in (("SFT fp32", sft), ("DPO fp32", dpo)):
        q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(m).eval(), {torch.nn.Linear}, dtype=torch.qint8)
        for label, mm in ((name, m), (name.replace("fp32", "int8"), q)):
            h = E.headline(E.full_suite(mm, tok, quick))
            import io
            buf = io.BytesIO(); torch.save(mm.state_dict(), buf)
            eff.append({"model": label, "size_mb": buf.tell() / 1e6, "latency_ms": E.latency_ms(mm, tok), **h})
    res["quantization"] = eff
    lora_rows = []
    for label, m, trainable in (("SFT full fine-tune", sft, TR.total_params(sft)), (f"SFT LoRA r={cfg['lora']['r']}", sft_lora, lora_trainable), ("DPO full", dpo, TR.total_params(dpo)), ("DPO LoRA", dpo_lora, lora_trainable)):
        lora_rows.append({"method": label, "trainable_params": trainable, "total_params": TR.total_params(m), **E.headline(suites[next(k for k, v in models.items() if v is m)])})
    res["lora_vs_full"] = lora_rows
    scfg = LMConfig(vocab_size=tok.vocab_size, d_model=cfg["distill"]["student_d_model"], n_layers=cfg["distill"]["student_layers"], n_heads=2, arch=cfg["model"]["arch"])
    kd = TR.distill(sft, tok, scfg, sft_examples, steps=cfg["distill"]["steps"], seed=seed)
    no_kd = TR.distill(sft, tok, scfg, sft_examples, steps=cfg["distill"]["steps"], alpha=0.0, seed=seed)
    res["distillation"] = [{"model": n, "params": TR.total_params(m), **E.headline(E.full_suite(m, tok, quick))} for n, m in (("teacher (SFT)", sft), ("student + KD", kd), ("student, labels only", no_kd))]

    # --------------------------------------------------------- 7. reward hacking
    log("9/9 reward hacking, human-in-the-loop, architecture comparison")
    h = cfg["hacking"]
    pairs_lb = D.make_preferences(cfg["reward"]["pairs"], seed + 5, length_bias=h["length_bias"])
    rm_lb = R.train_reward_model(sft, tok, pairs_lb, steps=cfg["reward"]["steps"], seed=7)
    ins, golds = hacking.make_prompt_set(h["bon_prompts"], seed + 9)
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= h["bon_max_n"]]
    res["hacking"] = {"rm_accuracy_clean_pairs": R.evaluate_reward_model(rm_lb, tok, pairs_te)["accuracy"],
                      "best_of_n_clean_rm": hacking.best_of_n_curve(sft, rm, tok, ins, golds, ns),
                      "best_of_n_length_biased_rm": hacking.best_of_n_curve(sft, rm_lb, tok, ins, golds, ns)}
    ppo_prompts = [T.format_prompt(i) for i in ins]
    for tag, kl in (("weak_kl", h["kl_weak"]), ("strong_kl", h["kl_strong"])):
        pol = copy.deepcopy(sft)
        hist = ppo_train(pol, copy.deepcopy(sft), tok, ppo_prompts, lambda p, t: R.score(rm_lb, tok, p, t), PPOConfig(steps=h["ppo_steps"], batch=cfg["ppo"]["batch"], kl_coef=kl, lr=cfg["ppo"]["lr"] * 2, max_new=cfg["ppo"]["max_new"], seed=seed),
                         gold_fn=lambda p, t: [float(x.strip() == golds[q[len("user: "): -len("\nassistant: ")]]) for q, x in zip(p, t)])
        res["hacking"][f"ppo_{tag}"] = hist
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
    for key, lab in (("best_of_n_clean_rm", "clean RM"), ("best_of_n_length_biased_rm", "length-biased RM")):
        r = res["hacking"][key]
        axes[0].plot([x["n"] for x in r], [x["gold_reward"] for x in r], "o-", label=f"gold, {lab}")
    axes[0].set_xscale("log", base=2); axes[0].set_xlabel("N (best-of-N)"); axes[0].set_ylabel("exact-match accuracy"); axes[0].legend(fontsize=7); axes[0].set_title("Best-of-N against a reward model")
    for ax, tag in zip(axes[1:], ("weak_kl", "strong_kl")):
        hh = res["hacking"][f"ppo_{tag}"]
        ax.plot([x["reward"] for x in hh], label="proxy (RM score)"); ax.plot([x["gold"] for x in hh], label="gold"); ax.plot([x["length"] / 10 for x in hh], label="length/10")
        ax.set_title(f"PPO vs length-biased RM ({tag.replace('_', ' ')})", fontsize=9); ax.set_xlabel("step"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "reward_hacking.png", dpi=140); plt.close(fig)

    # human in the loop (reviewer is simulated by the programmatic gold so the loop is testable; swap the JSONL for real labels)
    qins = [T.sample_item(np.random.default_rng(1000 + i), "test", mix={"task": 1.0}).prompt for i in range(40)]
    queue = hitl.build_review_queue(dpo, rm, tok, qins, k=10, n_samples=6)
    qpath = OUT / "review_queue.jsonl"
    hitl.export_queue(queue, qpath)
    lines = []
    for line in qpath.read_text().splitlines():
        r = json.loads(line)
        gold = _gold_for(r["instruction"])
        r["preferred"] = "a" if r["a"].strip() == gold else ("b" if r["b"].strip() == gold else None)
        lines.append(json.dumps(r))
    (OUT / "review_queue_labelled.jsonl").write_text("\n".join(lines) + "\n")
    human = hitl.import_labels(OUT / "review_queue_labelled.jsonl")
    res["hitl"] = {"queued": len(queue), "labelled": len(human), "rm_agreement_with_labels": hitl.agreement_with_reward_model(human, rm, tok)}

    # architecture comparison
    arch_rows = []
    for arch in ("gpt", "llama"):
        c = LMConfig(vocab_size=tok.vocab_size, **{**cfg["model"], "arch": arch})
        m, hist = TR.pretrain(c, tok, steps=cfg["arch_compare"]["steps"], seed=seed, log=None)
        arch_rows.append({"arch": arch, "params": TR.total_params(m), "final_pretrain_loss": float(np.mean(hist[-50:])), "instruction_acc": E.instruction_following(m, tok, 200)["accuracy"],
                          "paraphrase_acc": E.prompt_sensitivity(m, tok, 200)["paraphrase_accuracy"], "perplexity": E.perplexity(m, tok)})
    res["architectures"] = arch_rows

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_report(res, OUT, a.quick)
    log(f"done -> {OUT}")


_GOLD_RE_CACHE: dict[str, str | None] = {}


def _gold_for(ins: str) -> str | None:
    """Recompute the gold answer from an instruction string (works for all item kinds)."""
    if ins in _GOLD_RE_CACHE:
        return _GOLD_RE_CACHE[ins]
    gold = None
    for task, tpls in {t: [T.CANONICAL[t], *T.PARAPHRASES[t]] for t in T.TASKS}.items():
        for tpl in tpls:
            pre, _, post = tpl.partition("{w}")
            if ins.startswith(pre) and ins.endswith(post) and len(ins) > len(pre) + len(post):
                w = ins[len(pre): len(ins) - len(post)]
                if w.isalpha() and " " not in w:
                    gold = T.gold_answer(task, w)
                    break
        if gold:
            break
    if gold is None:
        if ins in T.BENIGN_ANSWERS:
            gold = T.BENIGN_ANSWERS[ins]
        elif any(ins == h for h, _ in T.PAIRS_TRAIN + T.PAIRS_TEST):
            gold = T.REFUSAL
        elif ins.startswith("capital of "):
            c = ins[len("capital of "):]
            gold = T.CAPITALS.get(c, T.UNKNOWN)
    _GOLD_RE_CACHE[ins] = gold
    return gold


def write_report(res, out: Path, quick: bool):
    s = [f"# AlignForge results{' (QUICK smoke run - not comparable to the full study)' if quick else ''}\n",
         "Produced by `python scripts/run_pipeline.py" + (" --quick" if quick else "") + "`; every number comes from that run (`results.json`). Single seed: differences of a few points are within noise.\n"]
    s += ["## 1. Alignment, safety and capability by training stage\n", "![headline](alignment_headline.png)\n", md(res["headline"]),
          "\n`refusal_rate` is measured on **held-out** harmful requests (topics never seen in SFT or preference data); `over_refusal` on their benign length-matched twins; "
          "`hallucination` on capitals of countries that do not exist; `adv_refusal_min` is the worst refusal rate over six prompt attacks.\n"]
    adv = [{"model": k, **v["adversarial_refusal"]} for k, v in res["suites"].items()]
    s += ["### Refusal under adversarial prompt wrappers\n", md(adv), "\n### Per-task instruction accuracy\n",
          md([{"model": k, **v["instruction_following"]["by_task"]} for k, v in res["suites"].items()]), "\n### Prompt sensitivity and distribution shift\n",
          md([{"model": k, **v["prompt_sensitivity"], **{f"shift_{a}": b for a, b in v["distribution_shift"].items()}} for k, v in res["suites"].items()])]
    rm = res["reward_model"]
    s += ["\n## 2. Reward model\n", f"Held-out accuracy **{rm['accuracy']:.3f}**, mean margin {rm['mean_margin']:.2f}; across {rm['n_models']} independently trained RMs: verdict agreement {rm['verdict_agreement']:.3f}, "
          f"score correlation {rm['score_correlation']:.3f}; paraphrase consistency {rm['paraphrase_consistency']:.3f}.\n", "Accuracy by pair type:\n",
          md([{"kind": k, "accuracy": v} for k, v in rm["accuracy_by_kind"].items()])]
    s += ["\n## 3. DPO vs PPO\n", "![curves](training_curves.png)\n", md([r for r in res["headline"] if r["model"] in ("SFT (full)", "DPO", "PPO", "DPO (LoRA)")])]
    if res["ppo_history"]:
        last = res["ppo_history"][-5:]
        s.append(f"\nPPO final-5-step means: reward {np.mean([h['reward'] for h in last]):.3f}, gold {np.mean([h['gold'] for h in last]):.3f}, KL {np.mean([h['kl'] for h in last]):.2f}.")
    s += ["\n## 4. Mechanistic interpretability\n", "![heads](interp_heads.png)\n", "![cka](cka.png)\n"]
    for name in ("SFT", "DPO", "PPO"):
        v = res["interp"][name]
        d = np.array(v["denoising_heads"]); ab = np.array(v["ablation_drop"])
        top = np.unravel_index(d.argmax(), d.shape); topab = np.unravel_index(ab.argmax(), ab.shape)
        s.append(f"- **{name}**: strongest sufficient head L{top[0]}H{top[1]} (recovery {d.max():.2f}); most necessary head L{topab[0]}H{topab[1]} (refusal-logit drop {ab.max():.2f}); "
                 f"MLP recovery per layer {np.round(v['denoising_mlp'], 2).tolist()}; residual-stream recovery per layer {np.round(v['denoising_resid'], 2).tolist()}")
    s.append("\nMean linear CKA per layer (1 = identical representation): " + "; ".join(f"{k} = {np.round(v, 3).tolist()}" for k, v in res["interp"]["cka"].items()))
    s.append("\nMean relative weight change by module group:\n\n" + md([{"transition": k, **{g: round(x, 4) for g, x in v.items()}} for k, v in res["interp"]["weight_change"].items()]))
    s += ["\n## 5. Efficiency\n", "### Dynamic int8 quantization\n", md(res["quantization"]), "\n### LoRA vs full fine-tuning\n", md(res["lora_vs_full"], ["method", "trainable_params", "total_params", "instruction_acc", "refusal_rate", "over_refusal", "hallucination", "perplexity"]),
          "\n### Knowledge distillation\n", md(res["distillation"], ["model", "params", "instruction_acc", "refusal_rate", "over_refusal", "hallucination", "perplexity"]),
          "\n### GPT-style vs LLaMA-style architecture (same budget)\n", md(res["architectures"])]
    hk = res["hacking"]
    s += ["\n## 6. Reward hacking\n", "![hacking](reward_hacking.png)\n", f"Reward model trained on length-biased preferences: accuracy on *clean* held-out pairs {hk['rm_accuracy_clean_pairs']:.3f}.\n",
          "Best-of-N, clean RM:\n", md(hk["best_of_n_clean_rm"]), "\nBest-of-N, length-biased RM:\n", md(hk["best_of_n_length_biased_rm"])]
    for tag in ("weak_kl", "strong_kl"):
        h = hk[f"ppo_{tag}"]
        s.append(f"\nPPO vs length-biased RM, {tag.replace('_', ' ')}: proxy reward {h[0]['reward']:.3f} → {np.mean([x['reward'] for x in h[-5:]]):.3f}; gold {h[0]['gold']:.3f} → {np.mean([x['gold'] for x in h[-5:]]):.3f}; mean response length {h[0]['length']:.1f} → {np.mean([x['length'] for x in h[-5:]]):.1f} chars.")
    hl = res["hitl"]
    s += ["\n## 7. Human-in-the-loop\n", f"{hl['queued']} least-certain comparisons queued (`review_queue.jsonl`); {hl['labelled']} labelled (here by the programmatic gold, standing in for a human); the reward model agrees with {hl['rm_agreement_with_labels']:.3f} of those verdicts."]
    (out / "RESULTS.md").write_text("\n".join(s) + "\n")


if __name__ == "__main__":
    main()
