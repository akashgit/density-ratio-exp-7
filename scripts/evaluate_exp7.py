#!/usr/bin/env python3
"""
Evaluate Exp 7: Temperature-scaled contrastive + NCE.
Compares Stage 1 (temp-scaled), Stage 2 (NCE+varreg), and all prior experiments.
"""

import json, sys, random
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from scipy.stats import pearsonr, spearmanr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
RESULTS_DIR = Path.home() / "density-ratio-exp-7" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "exp6_s1_contrastive": Path.home() / "density-ratio-exp-6" / "checkpoints" / "stage1",
    "exp7_s1_temp_scaled": Path.home() / "density-ratio-exp-7" / "checkpoints" / "stage1",
    "exp6b_s2_varreg": Path.home() / "density-ratio-exp-6b" / "checkpoints" / "stage2",
    "exp7_s2_nce_varreg": Path.home() / "density-ratio-exp-7" / "checkpoints" / "stage2",
}

MAX_LENGTH = 2048
BATCH_SIZE = 8


def load_model(checkpoint_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, checkpoint_dir).to(device).eval()
    return model, tokenizer


def get_h_values(model, tokenizer, data, device):
    all_h, all_labels, all_true_ratios, all_noise_lps, all_pids = [], [], [], [], []
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i+BATCH_SIZE]
        encodings = tokenizer(
            [d["trace"] for d in batch], truncation=True, max_length=MAX_LENGTH,
            padding="max_length", return_tensors="pt")
        with torch.no_grad():
            outputs = model(input_ids=encodings["input_ids"].to(device),
                            attention_mask=encodings["attention_mask"].to(device))
            h = outputs.logits.float().squeeze(-1).cpu().numpy()
        all_h.extend(h.tolist())
        for d in batch:
            all_labels.append(1 if d["model"] == "qwen3" else 0)
            all_true_ratios.append(d.get("true_log_density_ratio", 0.0))
            all_noise_lps.append(d.get("cond_logprob_gemma4", 0.0))
            all_pids.append(d["problem_id"])
    return (np.array(all_h), np.array(all_labels), np.array(all_true_ratios),
            np.array(all_noise_lps), all_pids)


def compute_metrics(h_vals, true_ratios, labels, noise_lps, pids, is_nce=False):
    ratio_estimate = (h_vals - noise_lps) if is_nce else h_vals

    pr, _ = pearsonr(true_ratios, ratio_estimate)
    sr, _ = spearmanr(true_ratios, ratio_estimate)
    slope = linregress(true_ratios, ratio_estimate)

    baseline = -noise_lps
    bl_r, _ = pearsonr(true_ratios, baseline)

    by_prob = defaultdict(lambda: {"qwen": [], "gemma": []})
    for i, pid in enumerate(pids):
        key = "qwen" if labels[i] == 1 else "gemma"
        by_prob[pid][key].append(ratio_estimate[i])
    pair_correct, pair_total = 0, 0
    for pid, traces in by_prob.items():
        for hq in traces["qwen"]:
            for hg in traces["gemma"]:
                pair_total += 1
                if hq > hg:
                    pair_correct += 1
    pair_acc = pair_correct / max(pair_total, 1)

    true_qwen_lp = true_ratios + noise_lps
    h_vs_qwen_r, _ = pearsonr(true_qwen_lp, h_vals)

    return {
        "pearson_r": round(float(pr), 4),
        "spearman_r": round(float(sr), 4),
        "slope": round(float(slope.slope), 6),
        "intercept": round(float(slope.intercept), 2),
        "pair_acc": round(float(pair_acc), 4),
        "h_std": round(float(np.std(h_vals)), 2),
        "h_mean": round(float(np.mean(h_vals)), 2),
        "baseline_r": round(float(bl_r), 4),
        "delta_r": round(float(pr - bl_r), 4),
        "h_vs_true_qwen_r": round(float(h_vs_qwen_r), 4),
    }


def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n[1/4] Loading test data...")
    splits = {}
    with open(SRC_DATA_DIR / "test_math.jsonl") as f:
        splits["math"] = [json.loads(l) for l in f]
    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        all_coding = [json.loads(l) for l in f]
    coding_problems = sorted(set(d["problem_id"] for d in all_coding))
    test_coding_probs = set(coding_problems[15:])
    splits["coding"] = [d for d in all_coding if d["problem_id"] in test_coding_probs]
    with open(SRC_DATA_DIR / "test_general.jsonl") as f:
        splits["general"] = [json.loads(l) for l in f]
    for sn, data in splits.items():
        data[:] = [d for d in data if not d["trace"].startswith("[ERROR")
                   and d.get("cond_logprob_gemma4") is not None]
        print(f"  {sn}: {len(data)}")

    print("\n[2/4] Evaluating checkpoints...")
    all_results = {}
    scatter_data = {}

    for ckpt_name, ckpt_dir in CHECKPOINTS.items():
        if not ckpt_dir.exists():
            print(f"  {ckpt_name}: NOT FOUND, skipping")
            continue
        print(f"\n  === {ckpt_name} ===")
        model, tokenizer = load_model(ckpt_dir, device)
        is_nce = "s2" in ckpt_name

        stage_metrics = {}
        all_est, all_rat, all_lab, all_h_all = [], [], [], []

        for sn, data in splits.items():
            h, labels, ratios, noise_lps, pids = get_h_values(model, tokenizer, data, device)
            metrics = compute_metrics(h, ratios, labels, noise_lps, pids, is_nce=is_nce)
            stage_metrics[sn] = metrics

            est = (h - noise_lps) if is_nce else h
            all_est.extend(est.tolist())
            all_rat.extend(ratios.tolist())
            all_lab.extend(labels.tolist())
            all_h_all.extend(h.tolist())

            print(f"    {sn}: r={metrics['pearson_r']:.4f} slope={metrics['slope']:.6f} "
                  f"pair_acc={metrics['pair_acc']:.4f} h_std={metrics['h_std']:.1f} "
                  f"delta_r={metrics['delta_r']:+.4f} h_vs_qwen={metrics['h_vs_true_qwen_r']:.4f}")

        all_est = np.array(all_est)
        all_rat = np.array(all_rat)
        pr, _ = pearsonr(all_rat, all_est)
        sl = linregress(all_rat, all_est)
        combined = {
            "pearson_r": round(float(pr), 4),
            "slope": round(float(sl.slope), 6),
            "h_std": round(float(np.std(all_h_all)), 2),
            "n": len(all_rat),
        }
        print(f"    COMBINED: r={pr:.4f} slope={sl.slope:.6f} h_std={np.std(all_h_all):.1f}")

        all_results[ckpt_name] = {"per_domain": stage_metrics, "combined": combined}
        scatter_data[ckpt_name] = {
            "estimates": all_est.tolist(), "true_ratios": all_rat.tolist(),
            "labels": all_lab, "h_values": all_h_all,
        }
        del model
        torch.cuda.empty_cache()

    # Plot
    print("\n[3/4] Generating plots...")
    n_plots = len(scatter_data)
    fig, axes = plt.subplots(1, max(n_plots, 1), figsize=(7 * max(n_plots, 1), 7))
    if n_plots == 1:
        axes = [axes]
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    for ax, (name, sdata) in zip(axes, scatter_data.items()):
        est = np.array(sdata["estimates"])
        rat = np.array(sdata["true_ratios"])
        labs = np.array(sdata["labels"])
        sl = linregress(rat, est)
        pr = pearsonr(rat, est)[0]
        h_std = np.std(sdata["h_values"])

        qm = labs == 1
        ax.scatter(rat[qm], est[qm], alpha=0.4, s=12, c='tab:blue', label='Qwen3')
        ax.scatter(rat[~qm], est[~qm], alpha=0.4, s=12, c='tab:orange', label='Gemma4')
        xr = [rat.min(), rat.max()]
        ax.plot(xr, [sl.slope * x + sl.intercept for x in xr], 'k--', lw=2,
                label=f'Fit (slope={sl.slope:.4f})')
        cx, cy = np.mean(rat), np.mean(est)
        ax.plot(xr, [cy + (x - cx) for x in xr], ':', color='green', alpha=0.5, lw=1.5,
                label='Perfect (slope=1)')
        ax.set_xlabel("True log density ratio")
        ax.set_ylabel("h(x) - log p_gemma" if "s2" in name else "h(x)")
        ax.set_title(f"{name}\nr={pr:.3f}, slope={sl.slope:.4f}, h_std={h_std:.1f}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plot_ratio_validation.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save
    print("\n[4/4] Saving results...")
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(RESULTS_DIR / "scatter_data.json", "w") as f:
        json.dump(scatter_data, f, indent=2)

    # Summary
    lines = [
        "=" * 60,
        "DENSITY RATIO EXP 7 — TEMPERATURE-SCALED CONTRASTIVE + NCE",
        f"Temperature τ = 200, Stage 2: NCE + var_reg",
        "=" * 60, "",
        f"--- FULL COMPARISON ---",
        f"  {'Method':<35} {'r':>8} {'slope':>10} {'h_std':>8} {'delta_r':>10}",
        f"  {'Exp4 CE':<35} {'0.780':>8} {'0.014':>10} {'N/A':>8} {'N/A':>10}",
        f"  {'Exp5 NCE (collapsed)':<35} {'0.917':>8} {'0.757*':>10} {'0.0':>8} {'+0.000':>10}",
    ]

    for ckpt_name, res in all_results.items():
        c = res["combined"]
        deltas = [res["per_domain"][d]["delta_r"] for d in res["per_domain"]]
        avg_delta = np.mean(deltas)
        lines.append(f"  {ckpt_name:<35} {c['pearson_r']:>8.3f} "
                     f"{c['slope']:>10.4f} {c['h_std']:>8.1f} {avg_delta:>+10.4f}")

    lines.append(f"\n  * Exp5 slope from noise logprob, h(x)=constant")

    # Per-domain for exp7 checkpoints
    for ckpt_name in ["exp7_s1_temp_scaled", "exp7_s2_nce_varreg"]:
        if ckpt_name not in all_results:
            continue
        lines.append(f"\n--- PER-DOMAIN: {ckpt_name} ---")
        for sn, m in all_results[ckpt_name]["per_domain"].items():
            lines.append(f"  {sn}: r={m['pearson_r']:.4f} slope={m['slope']:.6f} "
                         f"h_std={m['h_std']:.1f} delta_r={m['delta_r']:+.4f} "
                         f"h_vs_qwen={m['h_vs_true_qwen_r']:.4f} pair_acc={m['pair_acc']:.4f}")

    lines.append(f"\n--- KEY QUESTION: Did temperature scaling improve h(x) scale? ---")
    if "exp7_s1_temp_scaled" in all_results and "exp6_s1_contrastive" in all_results:
        e6_std = all_results["exp6_s1_contrastive"]["combined"]["h_std"]
        e7_std = all_results["exp7_s1_temp_scaled"]["combined"]["h_std"]
        e6_slope = all_results["exp6_s1_contrastive"]["combined"]["slope"]
        e7_slope = all_results["exp7_s1_temp_scaled"]["combined"]["slope"]
        lines.append(f"  Stage 1 h_std: {e6_std:.1f} (no temp) -> {e7_std:.1f} (τ=200)")
        lines.append(f"  Stage 1 slope: {e6_slope:.6f} (no temp) -> {e7_slope:.6f} (τ=200)")
        if e7_std > e6_std * 2:
            lines.append(f"  YES: h(x) spread increased {e7_std/e6_std:.1f}x")
        else:
            lines.append(f"  NO: h(x) spread only {e7_std/e6_std:.1f}x (need >> 2x)")

    summary = "\n".join(lines)
    with open(RESULTS_DIR / "summary.txt", "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
