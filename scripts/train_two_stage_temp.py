#!/usr/bin/env python3
"""
Two-stage density ratio estimator with temperature-scaled contrastive loss.

Stage 1: BCE((h(x_A) - h(x_B)) / τ, 1) * τ
  - τ prevents sigmoid saturation until |diff| > 20τ
  - Multiplying by τ preserves gradient magnitude at initialization
  - h(x) learns at the true density ratio scale, not compressed to [-20, +20]

Stage 2: NCE + variance regularization (same as Exp 6b)
  - Loads Stage 1 checkpoint
  - Fine-tunes with NCE loss anchored by noise logprob
  - Var reg keeps h(x) from collapsing
"""

import json, os, sys, random
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from sklearn.metrics import accuracy_score

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
BASE_DIR = Path.home() / "density-ratio-exp-7"
STAGE1_CHECKPOINT = BASE_DIR / "checkpoints" / "stage1"
STAGE2_CHECKPOINT = BASE_DIR / "checkpoints" / "stage2"
RESULTS_DIR = BASE_DIR / "results"

for d in [STAGE1_CHECKPOINT, STAGE2_CHECKPOINT, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 2048
VAL_SPLIT = 0.2

# Stage 1: temperature-scaled contrastive
S1_BATCH_SIZE = 4
S1_LEARNING_RATE = 2e-4
S1_EPOCHS = 10
S1_PATIENCE = 4
TEMPERATURE = 200.0  # sigmoid saturates at |diff| > 20*200 = 4000

# Stage 2: NCE + var reg (same as 6b)
S2_BATCH_SIZE = 8
S2_LEARNING_RATE = 2e-5
S2_EPOCHS = 15
S2_PATIENCE = 5
VAR_REG_LAMBDA = 1.0
VAR_REG_MIN = 100.0

LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]

LABEL_MAP = {"qwen3": 1, "gemma4": 0}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ContrastivePairDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=MAX_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pairs = []

        by_problem = defaultdict(lambda: {"qwen3": [], "gemma4": []})
        for ex in examples:
            by_problem[ex["problem_id"]][ex["model"]].append(ex)

        for pid, traces in by_problem.items():
            for q in traces["qwen3"]:
                for g in traces["gemma4"]:
                    self.pairs.append((q, g))
        random.shuffle(self.pairs)
        print(f"    {len(self.pairs)} contrastive pairs from {len(by_problem)} problems")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        q_ex, g_ex = self.pairs[idx]
        q_enc = self.tokenizer(q_ex["trace"], truncation=True, max_length=self.max_length,
                               padding="max_length", return_tensors="pt")
        g_enc = self.tokenizer(g_ex["trace"], truncation=True, max_length=self.max_length,
                               padding="max_length", return_tensors="pt")
        return {
            "q_input_ids": q_enc["input_ids"].squeeze(0),
            "q_attention_mask": q_enc["attention_mask"].squeeze(0),
            "g_input_ids": g_enc["input_ids"].squeeze(0),
            "g_attention_mask": g_enc["attention_mask"].squeeze(0),
        }


class NCETraceDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=MAX_LENGTH):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(ex["trace"], truncation=True, max_length=self.max_length,
                             padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(LABEL_MAP[ex["model"]], dtype=torch.float32),
            "noise_logprob": torch.tensor(ex["cond_logprob_gemma4"], dtype=torch.float32),
        }


def train_stage1(model, tokenizer, train_traces, val_traces, device):
    print("\n" + "=" * 60)
    print(f"STAGE 1: Temperature-Scaled Contrastive (τ={TEMPERATURE})")
    print(f"Sigmoid saturates at |diff| > {20 * TEMPERATURE:.0f}")
    print(f"Loss = τ * BCE((h_A - h_B) / τ, 1)")
    print("=" * 60)

    train_dataset = ContrastivePairDataset(train_traces, tokenizer)
    val_dataset = ContrastivePairDataset(val_traces, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=S1_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=S1_BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=S1_LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * S1_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    patience_counter = 0
    training_log = []

    for epoch in range(S1_EPOCHS):
        model.train()
        total_loss, total_acc, n_batches = 0, 0, 0
        epoch_h_all = []

        for step, batch in enumerate(train_loader):
            q_out = model(input_ids=batch["q_input_ids"].to(device),
                          attention_mask=batch["q_attention_mask"].to(device))
            h_q = q_out.logits.float().squeeze(-1)

            g_out = model(input_ids=batch["g_input_ids"].to(device),
                          attention_mask=batch["g_attention_mask"].to(device))
            h_g = g_out.logits.float().squeeze(-1)

            diff = h_q - h_g
            # Temperature-scaled BCE: τ * BCE(diff/τ, 1)
            # Preserves gradient magnitude, extends saturation to |diff| > 20τ
            scaled_diff = diff / TEMPERATURE
            loss = TEMPERATURE * nn.functional.binary_cross_entropy_with_logits(
                scaled_diff, torch.ones_like(scaled_diff))
            acc = (diff > 0).float().mean()

            total_loss += loss.item()
            total_acc += acc.item()
            n_batches += 1
            epoch_h_all.extend(h_q.detach().cpu().tolist() + h_g.detach().cpu().tolist())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (step + 1) % 10 == 0:
                h_range = max(h_q.max().item(), h_g.max().item()) - min(h_q.min().item(), h_g.min().item())
                print(f"  S1 Epoch {epoch+1}/{S1_EPOCHS}, Step {step+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}, Pair acc: {acc.item():.3f}, "
                      f"h_range: {h_range:.1f}, diff_mean: {diff.mean().item():.1f}")

        train_loss = total_loss / n_batches
        train_acc = total_acc / n_batches
        h_std = np.std(epoch_h_all)
        h_mean = np.mean(epoch_h_all)
        h_min = np.min(epoch_h_all)
        h_max = np.max(epoch_h_all)

        model.eval()
        val_loss_t, val_acc_t, val_n = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                q_out = model(input_ids=batch["q_input_ids"].to(device),
                              attention_mask=batch["q_attention_mask"].to(device))
                g_out = model(input_ids=batch["g_input_ids"].to(device),
                              attention_mask=batch["g_attention_mask"].to(device))
                diff = q_out.logits.float().squeeze(-1) - g_out.logits.float().squeeze(-1)
                scaled_diff = diff / TEMPERATURE
                loss_v = TEMPERATURE * nn.functional.binary_cross_entropy_with_logits(
                    scaled_diff, torch.ones_like(scaled_diff))
                val_loss_t += loss_v.item()
                val_acc_t += (diff > 0).float().mean().item()
                val_n += 1

        val_loss = val_loss_t / max(val_n, 1)
        val_acc = val_acc_t / max(val_n, 1)

        epoch_log = {
            "stage": 1, "epoch": epoch + 1,
            "train_loss": round(train_loss, 4), "train_pair_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4), "val_pair_acc": round(val_acc, 4),
            "h_std": round(float(h_std), 2),
            "h_mean": round(float(h_mean), 2),
            "h_range": [round(float(h_min), 2), round(float(h_max), 2)],
        }
        training_log.append(epoch_log)

        print(f"\n  S1 Epoch {epoch+1}: loss={train_loss:.4f} pair_acc={train_acc:.3f} "
              f"val_loss={val_loss:.4f} val_pair_acc={val_acc:.3f}"
              f"\n    h(x): mean={h_mean:.1f} std={h_std:.1f} range=[{h_min:.1f}, {h_max:.1f}]")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  >>> Saving Stage 1 checkpoint (val_loss={val_loss:.4f})")
            model.save_pretrained(STAGE1_CHECKPOINT)
            tokenizer.save_pretrained(STAGE1_CHECKPOINT)
        else:
            patience_counter += 1
            if patience_counter >= S1_PATIENCE:
                print(f"  Early stopping Stage 1 at epoch {epoch+1}.")
                break

    print(f"\n  Stage 1 complete. h_std={h_std:.1f} (target: >> 15, ideally 100+)")
    return training_log


def train_stage2(model, tokenizer, train_traces, val_traces, device):
    print("\n" + "=" * 60)
    print("STAGE 2: NCE Fine-Tune + Variance Regularization")
    print(f"LR: {S2_LEARNING_RATE}, var_reg: lambda={VAR_REG_LAMBDA}, min_var={VAR_REG_MIN}")
    print("=" * 60)

    train_dataset = NCETraceDataset(train_traces, tokenizer)
    val_dataset = NCETraceDataset(val_traces, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=S2_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=S2_BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=S2_LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * S2_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    patience_counter = 0
    training_log = []

    for epoch in range(S2_EPOCHS):
        model.train()
        total_loss, total_nce, total_var = 0, 0, 0
        n_batches = 0
        epoch_h_values = []
        all_preds, all_labels = [], []

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            noise_lp = batch["noise_logprob"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            h_x = outputs.logits.float().squeeze(-1)

            logit = h_x - noise_lp
            nce_loss = nn.functional.binary_cross_entropy_with_logits(logit, labels)
            h_var = h_x.var()
            var_penalty = VAR_REG_LAMBDA * torch.clamp(VAR_REG_MIN - h_var, min=0.0)
            loss = nce_loss + var_penalty

            total_loss += loss.item()
            total_nce += nce_loss.item()
            total_var += var_penalty.item()
            n_batches += 1
            epoch_h_values.extend(h_x.detach().cpu().tolist())

            preds = (logit > 0).float()
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (step + 1) % 5 == 0:
                print(f"  S2 Epoch {epoch+1}/{S2_EPOCHS}, Step {step+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f} (NCE: {nce_loss.item():.4f}, "
                      f"VarPen: {var_penalty.item():.4f}) h_mean: {h_x.mean().item():.1f}")

        train_loss = total_loss / n_batches
        train_nce = total_nce / n_batches
        train_var = total_var / n_batches
        train_acc = accuracy_score(all_labels, all_preds)
        h_std = np.std(epoch_h_values)
        h_mean = np.mean(epoch_h_values)

        model.eval()
        val_loss_t, val_n = 0, 0
        val_h_values = []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(input_ids=batch["input_ids"].to(device),
                                attention_mask=batch["attention_mask"].to(device))
                h_x = outputs.logits.float().squeeze(-1)
                logit = h_x - batch["noise_logprob"].to(device)
                labels_b = batch["labels"].to(device)
                nce_l = nn.functional.binary_cross_entropy_with_logits(logit, labels_b)
                h_var = h_x.var()
                var_p = VAR_REG_LAMBDA * torch.clamp(VAR_REG_MIN - h_var, min=0.0)
                val_loss_t += (nce_l + var_p).item()
                val_n += 1
                val_h_values.extend(h_x.cpu().tolist())

        val_loss = val_loss_t / max(val_n, 1)
        val_h_std = np.std(val_h_values)

        collapse_warning = ""
        if h_std < 5.0:
            collapse_warning = " *** h(x) COMPRESSING ***"

        epoch_log = {
            "stage": 2, "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_nce": round(train_nce, 4),
            "train_var_penalty": round(train_var, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "h_mean": round(float(h_mean), 2),
            "h_std": round(float(h_std), 2),
            "val_h_std": round(float(val_h_std), 2),
        }
        training_log.append(epoch_log)

        print(f"\n  S2 Epoch {epoch+1}: loss={train_loss:.4f} (nce={train_nce:.4f} var={train_var:.4f})"
              f" acc={train_acc:.3f}"
              f"\n    val_loss={val_loss:.4f} h_std={h_std:.1f} val_h_std={val_h_std:.1f}{collapse_warning}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  >>> Saving Stage 2 checkpoint (val_loss={val_loss:.4f})")
            model.save_pretrained(STAGE2_CHECKPOINT)
            tokenizer.save_pretrained(STAGE2_CHECKPOINT)
        else:
            patience_counter += 1
            if patience_counter >= S2_PATIENCE:
                print(f"  Early stopping Stage 2 at epoch {epoch+1}.")
                break

    print(f"\n  Stage 2 complete. h_std={h_std:.1f}")
    return training_log


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    print(f"\n[1/5] Loading data from {SRC_DATA_DIR}...")

    with open(SRC_DATA_DIR / "train.jsonl") as f:
        train_data = [json.loads(l) for l in f]

    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        coding_data = [json.loads(l) for l in f]

    coding_problems = sorted(set(d["problem_id"] for d in coding_data))
    train_coding_probs = set(coding_problems[:15])
    coding_train = [d for d in coding_data if d["problem_id"] in train_coding_probs]
    print(f"  Adding {len(coding_train)} coding traces to training")
    train_data.extend(coding_train)

    train_data = [d for d in train_data if not d["trace"].startswith("[ERROR")
                  and d.get("cond_logprob_gemma4") is not None]
    print(f"  Total training traces: {len(train_data)}")

    all_problems = sorted(set(d["problem_id"] for d in train_data))
    random.shuffle(all_problems)
    n_val = max(1, int(len(all_problems) * VAL_SPLIT))
    val_problems = set(all_problems[:n_val])
    train_problems = set(all_problems[n_val:])

    train_traces = [d for d in train_data if d["problem_id"] in train_problems]
    val_traces = [d for d in train_data if d["problem_id"] in val_problems]
    print(f"  Train: {len(train_traces)} traces ({len(train_problems)} problems)")
    print(f"  Val: {len(val_traces)} traces ({len(val_problems)} problems)")

    # ---- Stage 1: Temperature-scaled contrastive ----
    print("\n[2/5] Building model for Stage 1...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES, lora_dropout=0.05, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)

    print("\n[3/5] Stage 1: Temperature-scaled contrastive...")
    stage1_log = train_stage1(model, tokenizer, train_traces, val_traces, device)

    # ---- Stage 2: NCE + var reg from Stage 1 checkpoint ----
    print("\n[4/5] Loading Stage 1 checkpoint for Stage 2...")
    del model
    torch.cuda.empty_cache()

    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, STAGE1_CHECKPOINT, is_trainable=True)
    model = model.to(device)

    model.eval()
    h_check = []
    with torch.no_grad():
        for ex in train_traces[:30]:
            enc = tokenizer(ex["trace"], truncation=True, max_length=MAX_LENGTH,
                            padding="max_length", return_tensors="pt")
            out = model(input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device))
            h_check.append(out.logits.float().item())
    h_check_std = np.std(h_check)
    h_check_range = max(h_check) - min(h_check)
    print(f"  Stage 1 checkpoint: h_std={h_check_std:.2f}, h_range={h_check_range:.1f}")

    stage2_log = train_stage2(model, tokenizer, train_traces, val_traces, device)

    # ---- Save ----
    print("\n[5/5] Saving training results...")
    results = {
        "hyperparameters": {
            "model": MODEL_NAME, "max_length": MAX_LENGTH,
            "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
            "temperature": TEMPERATURE,
            "stage1": {"batch_size": S1_BATCH_SIZE, "lr": S1_LEARNING_RATE,
                       "epochs": S1_EPOCHS, "loss": f"τ*BCE(diff/τ, 1), τ={TEMPERATURE}"},
            "stage2": {"batch_size": S2_BATCH_SIZE, "lr": S2_LEARNING_RATE,
                       "epochs": S2_EPOCHS, "loss": "NCE + var_reg",
                       "var_reg_lambda": VAR_REG_LAMBDA, "var_reg_min": VAR_REG_MIN},
            "seed": SEED,
        },
        "stage1_log": stage1_log,
        "stage2_log": stage2_log,
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "training_curves.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nDone! Run evaluate script next.")


if __name__ == "__main__":
    main()
