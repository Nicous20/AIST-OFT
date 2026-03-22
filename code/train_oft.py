"""
OFT (Orthogonal Fine-Tuning) for Sentiment Classification on SST-2
Using distilbert-base-uncased as the base model
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from peft import OFTConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, classification_report

# ─── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "sst2"
MAX_LENGTH = 128
BATCH_SIZE = 32
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.1
RESULTS_DIR = "/home/ubuntu/oft-project/results"
FIGURES_DIR = "/home/ubuntu/oft-project/figures"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

device = torch.device("cpu")
print(f"Using device: {device}")

# ─── Load Dataset ───────────────────────────────────────────────────────────────
print("\n[1/6] Loading SST-2 dataset...")
dataset = load_dataset("glue", "sst2")
train_dataset = dataset["train"]
val_dataset = dataset["validation"]

# Use a subset for faster training on CPU
TRAIN_SUBSET = 3000
VAL_SUBSET = 500
train_dataset = train_dataset.shuffle(seed=42).select(range(TRAIN_SUBSET))
val_dataset = val_dataset.shuffle(seed=42).select(range(VAL_SUBSET))

print(f"  Train samples: {len(train_dataset)}")
print(f"  Val   samples: {len(val_dataset)}")

# ─── Tokenizer ──────────────────────────────────────────────────────────────────
print("\n[2/6] Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(examples):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

train_dataset = train_dataset.map(tokenize_fn, batched=True)
val_dataset = val_dataset.map(tokenize_fn, batched=True)

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ─── Base Model ─────────────────────────────────────────────────────────────────
base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2
)

# ─── Zero-shot Evaluation (before fine-tuning) ──────────────────────────────────
print("\n[3/6] Evaluating base model (before fine-tuning)...")

def evaluate(model, loader, desc="Eval"):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_preds, all_labels

base_model.to(device)
pre_loss, pre_acc, _, _ = evaluate(base_model, val_loader, "Pre-finetune")
print(f"  Pre-finetune  | Loss: {pre_loss:.4f} | Accuracy: {pre_acc:.4f}")

# ─── Apply OFT ──────────────────────────────────────────────────────────────────
print("\n[4/6] Applying OFT (Orthogonal Fine-Tuning)...")

oft_config = OFTConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,                        # block size (OFT rank)
    oft_block_size=0,           # use r instead
    target_modules=["q_lin", "v_lin"],   # DistilBERT attention projections
    module_dropout=0.0,
    init_weights=True,
    coft=False,                 # standard OFT (not constrained OFT)
    eps=6e-5,
    fan_in_fan_out=False,
)

model = get_peft_model(base_model, oft_config)
model.print_trainable_parameters()

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"  Trainable params: {trainable_params:,} / {total_params:,} "
      f"({100 * trainable_params / total_params:.2f}%)")

# ─── Training ───────────────────────────────────────────────────────────────────
print("\n[5/6] Training OFT model...")

optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
total_steps = len(train_loader) * NUM_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

train_losses = []
val_losses = []
val_accs = []
step_losses = []   # per-step loss for smooth curve

model.to(device)
global_step = 0
best_val_acc = 0.0

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    t0 = time.time()

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        epoch_loss += loss.item()
        step_losses.append({"step": global_step, "loss": loss.item()})
        global_step += 1

        if (step + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch} | Step {step+1}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | Elapsed: {elapsed:.1f}s")

    avg_train_loss = epoch_loss / len(train_loader)
    val_loss, val_acc, _, _ = evaluate(model, val_loader)
    train_losses.append(avg_train_loss)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        model.save_pretrained(f"{RESULTS_DIR}/best_model")
        tokenizer.save_pretrained(f"{RESULTS_DIR}/best_model")

    print(f"\n  === Epoch {epoch}/{NUM_EPOCHS} ===")
    print(f"  Train Loss: {avg_train_loss:.4f}")
    print(f"  Val   Loss: {val_loss:.4f}")
    print(f"  Val   Acc : {val_acc:.4f}")
    print(f"  Best  Acc : {best_val_acc:.4f}\n")

# ─── Final Evaluation ───────────────────────────────────────────────────────────
print("\n[6/6] Final evaluation on validation set...")
final_loss, final_acc, final_preds, final_labels = evaluate(model, val_loader)
report = classification_report(final_labels, final_preds, target_names=["Negative", "Positive"])
print(report)

# ─── Save Results ───────────────────────────────────────────────────────────────
results = {
    "model": MODEL_NAME,
    "dataset": f"SST-2 (train={TRAIN_SUBSET}, val={VAL_SUBSET})",
    "method": "OFT (Orthogonal Fine-Tuning)",
    "oft_config": {
        "r": 8,
        "target_modules": ["q_lin", "v_lin"],
        "coft": False,
        "eps": 6e-5,
    },
    "training": {
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "total_steps": global_step,
    },
    "trainable_params": trainable_params,
    "total_params": total_params,
    "trainable_ratio": trainable_params / total_params,
    "pre_finetune": {"loss": pre_loss, "accuracy": pre_acc},
    "post_finetune": {"loss": final_loss, "accuracy": final_acc},
    "best_val_accuracy": best_val_acc,
    "epoch_train_losses": train_losses,
    "epoch_val_losses": val_losses,
    "epoch_val_accs": val_accs,
    "step_losses": step_losses,
    "classification_report": report,
    "timestamp": datetime.now().isoformat(),
}

with open(f"{RESULTS_DIR}/results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/results.json")

# ─── Plot Training Curves ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("OFT Fine-tuning on SST-2 (DistilBERT)", fontsize=14, fontweight="bold")

# Step-level loss curve
steps = [s["step"] for s in step_losses]
losses = [s["loss"] for s in step_losses]
# Smooth with moving average
window = 10
smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
axes[0].plot(steps, losses, alpha=0.3, color="steelblue", linewidth=0.8, label="Raw")
axes[0].plot(steps[window-1:], smoothed, color="steelblue", linewidth=2, label=f"MA-{window}")
axes[0].set_xlabel("Training Step")
axes[0].set_ylabel("Loss")
axes[0].set_title("Training Loss (per step)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Epoch loss comparison
epochs_x = list(range(1, NUM_EPOCHS + 1))
axes[1].plot(epochs_x, train_losses, "o-", color="steelblue", label="Train Loss", linewidth=2)
axes[1].plot(epochs_x, val_losses, "s--", color="coral", label="Val Loss", linewidth=2)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_title("Train vs Validation Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(epochs_x)

# Accuracy comparison (before vs after)
axes[2].bar(["Pre-finetune\n(Base Model)", "Post-finetune\n(OFT)"],
            [pre_acc, final_acc],
            color=["lightcoral", "steelblue"],
            edgecolor="black", linewidth=0.8)
axes[2].set_ylabel("Accuracy")
axes[2].set_title("Accuracy: Before vs After OFT")
axes[2].set_ylim([0, 1.0])
for i, v in enumerate([pre_acc, final_acc]):
    axes[2].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=11, fontweight="bold")
axes[2].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/training_curves.png", dpi=150, bbox_inches="tight")
print(f"Figures saved to {FIGURES_DIR}/training_curves.png")

# Epoch val accuracy
fig2, ax = plt.subplots(figsize=(6, 4))
ax.plot(epochs_x, val_accs, "o-", color="steelblue", linewidth=2, markersize=8)
ax.axhline(y=pre_acc, color="coral", linestyle="--", linewidth=1.5, label=f"Base model: {pre_acc:.4f}")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.set_title("Validation Accuracy over Epochs (OFT)")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xticks(epochs_x)
plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/val_accuracy.png", dpi=150, bbox_inches="tight")
print(f"Figures saved to {FIGURES_DIR}/val_accuracy.png")

print("\n=== Training Complete ===")
print(f"Pre-finetune  accuracy: {pre_acc:.4f}")
print(f"Post-finetune accuracy: {final_acc:.4f}")
print(f"Improvement:            +{(final_acc - pre_acc):.4f}")
print(f"Trainable parameters:   {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
