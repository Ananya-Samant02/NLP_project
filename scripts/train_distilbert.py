"""
scripts/train_distilbert.py
─────────────────────────────────────────────────────────────
Fine-tune DistilBERT for binary fake-news classification.

Fallback behaviour
──────────────────
If data/processed/ splits are missing, automatically uses the
200-sample hardcoded dataset so the script always runs.
Note: a 200-sample fine-tune is a demo only — accuracy will
be lower than training on the full WELFake dataset.

Expected training time (full data, 8000 samples)
─────────────────────────────────────────────────
  CPU  : ~25–45 minutes
  GPU  : ~3–8 minutes

Run from the project root:
    python scripts/train_distilbert.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, classification_report, confusion_matrix,
)

from backend.utils.helpers import (
    load_config, setup_logging, resolve_path,
    set_seed, get_device, get_device_name, save_json,
)
from backend.models.distilbert_model import DistilBERTModel

logger = setup_logging("train_distilbert")


# ── Dataset ───────────────────────────────────────────────────────────────────

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True,
            max_length=max_length, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ── Data loading with fallback ────────────────────────────────────────────────

def load_splits_with_fallback(cfg, seed):
    train_path = resolve_path("data/processed/train.csv")
    val_path   = resolve_path("data/processed/val.csv")
    test_path  = resolve_path("data/processed/test.csv")

    if train_path.exists() and val_path.exists() and test_path.exists():
        logger.info("Loading processed dataset splits from data/processed/")

        def _load(p):
            df = pd.read_csv(p)
            df = df.dropna(subset=["text", "label"])
            df = df[df["text"].str.strip() != ""]
            df["label"] = df["label"].astype(int)
            return df.reset_index(drop=True)

        df_train = _load(train_path)
        df_val   = _load(val_path)
        df_test  = _load(test_path)

        # Apply configured subset sizes
        train_n = cfg["data"].get("distilbert_train_size", 8000)
        val_n   = cfg["data"].get("distilbert_val_size", 1000)
        test_n  = cfg["data"].get("test_sample_size")

        def _sample(df, n):
            if n and len(df) > n:
                per_class = n // 2
                parts = []
                for lv in df["label"].unique():
                    subset = df[df["label"] == lv]
                    parts.append(subset.sample(min(len(subset), per_class), random_state=seed))
                return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
            return df

        df_train = _sample(df_train, train_n)
        df_val   = _sample(df_val,   val_n)
        df_test  = _sample(df_test,  test_n)
        return df_train, df_val, df_test, False

    else:
        logger.warning("=" * 60)
        logger.warning("Processed data not found — using hardcoded fallback dataset.")
        logger.warning("Fallback has 200 samples — accuracy will be lower than full training.")
        logger.warning("=" * 60)
        from backend.utils.fallback_data import get_fallback_splits
        df_train, df_val, df_test = get_fallback_splits(seed)
        return df_train, df_val, df_test, True


# ── Training / evaluation loops ───────────────────────────────────────────────

def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    n_batches = len(loader)
    for i, batch in enumerate(loader, 1):
        optimizer.zero_grad()
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labs = batch["labels"].to(device)
        out  = model(input_ids=ids, attention_mask=mask, labels=labs)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += out.loss.item()
        # Progress every 10% of batches
        if i % max(1, n_batches // 10) == 0 or i == n_batches:
            logger.info(f"    batch {i}/{n_batches}  loss={out.loss.item():.4f}")
    return total_loss / n_batches


def eval_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)
            out  = model(input_ids=ids, attention_mask=mask, labels=labs)
            total_loss += out.loss.item()
            preds = torch.argmax(out.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labs.cpu().numpy())
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return avg_loss, acc, f1, all_labels, all_preds


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    cfg    = load_config()
    db_cfg = cfg["distilbert"]
    seed   = set_seed()
    device = get_device()

    logger.info("=" * 60)
    logger.info("Training DistilBERT Fine-tuned Model")
    logger.info(f"Device        : {get_device_name()}")
    logger.info(f"Random seed   : {seed}")
    logger.info(f"Model         : {db_cfg['model_name']}")
    logger.info(f"Epochs        : {db_cfg['num_epochs']}")
    logger.info(f"Batch size    : {db_cfg['batch_size']}")
    logger.info(f"Learning rate : {db_cfg['learning_rate']}")
    logger.info(f"Max length    : {db_cfg['max_length']}")
    logger.info("=" * 60)

    # ── Load data ────────────────────────────────────────────────────────────
    df_train, df_val, df_test, using_fallback = load_splits_with_fallback(cfg, seed)

    logger.info(f"Training samples  : {len(df_train)}")
    logger.info(f"Validation samples: {len(df_val)}")
    logger.info(f"Test samples      : {len(df_test)}")
    logger.info(f"Fallback data used: {using_fallback}")

    if using_fallback:
        logger.info("NOTE: Training on 200 fallback samples. For real accuracy run download+prepare first.")

    # ── Load base model ───────────────────────────────────────────────────────
    wrapper = DistilBERTModel()
    wrapper.load_pretrained_base()
    tokenizer = wrapper.tokenizer
    model_nn  = wrapper.model

    # ── Datasets & loaders ────────────────────────────────────────────────────
    max_len    = db_cfg["max_length"]
    batch_size = db_cfg["batch_size"]

    logger.info("Tokenising datasets (this may take a moment)...")
    train_ds = FakeNewsDataset(df_train["text"].tolist(), df_train["label"].tolist(), tokenizer, max_len)
    val_ds   = FakeNewsDataset(df_val["text"].tolist(),   df_val["label"].tolist(),   tokenizer, max_len)
    test_ds  = FakeNewsDataset(df_test["text"].tolist(),  df_test["label"].tolist(),  tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size)

    # ── Optimizer & scheduler ─────────────────────────────────────────────────
    num_epochs   = db_cfg["num_epochs"]
    total_steps  = len(train_loader) * num_epochs
    warmup_steps = db_cfg.get("warmup_steps", 100)

    optimizer = AdamW(
        model_nn.parameters(),
        lr=float(db_cfg["learning_rate"]),
        weight_decay=db_cfg.get("weight_decay", 0.01),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    history       = []
    best_val_f1   = 0.0
    best_epoch    = 0
    t_total_start = time.time()

    for epoch in range(1, num_epochs + 1):
        logger.info(f"\nEpoch {epoch}/{num_epochs}")
        t0 = time.time()

        train_loss              = train_epoch(model_nn, train_loader, optimizer, scheduler, device)
        val_loss, val_acc, val_f1, _, _ = eval_epoch(model_nn, val_loader, device)

        elapsed = time.time() - t0
        remaining = elapsed * (num_epochs - epoch)
        logger.info(f"  Train loss : {train_loss:.4f}")
        logger.info(f"  Val loss   : {val_loss:.4f}")
        logger.info(f"  Val acc    : {val_acc:.4f}")
        logger.info(f"  Val F1     : {val_f1:.4f}")
        logger.info(f"  Time       : {elapsed:.0f}s  |  Est. remaining: {remaining:.0f}s")

        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4), "val_accuracy": round(val_acc, 4),
            "val_f1": round(val_f1, 4), "epoch_time_s": round(elapsed, 1),
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch  = epoch
            wrapper.save()
            logger.info(f"  ✓ Best model saved (val F1={val_f1:.4f})")

    total_time = time.time() - t_total_start
    logger.info(f"\nTraining complete in {total_time/60:.1f} min. Best epoch: {best_epoch}")

    # ── Final test evaluation ─────────────────────────────────────────────────
    logger.info("Evaluating on test set (final)...")
    best_wrapper = DistilBERTModel.load()
    t_inf = time.time()
    _, test_acc, test_f1, y_true, y_pred = eval_epoch(best_wrapper.model, test_loader, device)
    inf_ms = (time.time() - t_inf) / max(len(df_test), 1) * 1000

    test_prec   = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    test_rec    = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    test_report = classification_report(y_true, y_pred, target_names=["FAKE", "REAL"], zero_division=0)
    test_cm     = confusion_matrix(y_true, y_pred).tolist()

    logger.info(f"Test accuracy : {test_acc:.4f}")
    logger.info(f"Test F1       : {test_f1:.4f}")
    logger.info("Test classification report:\n" + test_report)

    # ── Save metrics ──────────────────────────────────────────────────────────
    metrics_out = {
        "model": "DistilBERT (fine-tuned)",
        "base_model": db_cfg["model_name"],
        "using_fallback_data": using_fallback,
        "training_samples": len(df_train),
        "total_training_time_minutes": round(total_time / 60, 2),
        "inference_time_ms_per_sample": round(inf_ms, 4),
        "best_epoch": best_epoch,
        "training_history": history,
        "test": {
            "accuracy": float(test_acc), "precision": test_prec,
            "recall": test_rec, "f1": float(test_f1),
            "confusion_matrix": test_cm,
            "classification_report": test_report,
        },
        "config": {k: v for k, v in db_cfg.items()},
    }
    metrics_path = resolve_path(cfg["distilbert"]["metrics_path"])
    save_json(metrics_out, str(metrics_path))
    logger.info(f"Metrics saved → {metrics_path}")

    logger.info("=" * 60)
    logger.info("DistilBERT training complete.")
    logger.info(f"  Test Accuracy : {test_acc:.4f}")
    logger.info(f"  Test F1       : {test_f1:.4f}")
    logger.info("Next step: python scripts/evaluate.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
