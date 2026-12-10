"""
scripts/train_baseline.py
─────────────────────────────────────────────────────────────
Train the TF-IDF + Logistic Regression baseline model.

Fallback behaviour
──────────────────
If data/processed/train.csv is missing, the script automatically
falls back to the 200-sample hardcoded dataset in
backend/utils/fallback_data.py so the project remains runnable
without any external data download.

Run from the project root:
    python scripts/train_baseline.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

from backend.utils.helpers import (
    load_config, setup_logging, resolve_path, set_seed, save_json,
)
from backend.models.baseline import BaselineModel

logger = setup_logging("train_baseline")


# ── Data loading with fallback ────────────────────────────────────────────────

def load_splits_with_fallback(cfg, seed):
    """
    Load train/val/test splits from processed CSVs.
    Falls back to hardcoded data if files are missing.
    Returns (df_train, df_val, df_test, using_fallback: bool).
    """
    train_path = resolve_path("data/processed/train.csv")
    val_path   = resolve_path("data/processed/val.csv")
    test_path  = resolve_path("data/processed/test.csv")

    if train_path.exists() and val_path.exists() and test_path.exists():
        logger.info("Loading processed dataset splits from data/processed/")
        df_train = _load_csv(train_path)
        df_val   = _load_csv(val_path)
        df_test  = _load_csv(test_path)
        return df_train, df_val, df_test, False
    else:
        logger.warning("=" * 60)
        logger.warning("Processed data not found — using hardcoded fallback dataset.")
        logger.warning("Run python scripts/download_data.py + prepare_data.py for full training.")
        logger.warning("=" * 60)
        from backend.utils.fallback_data import get_fallback_splits
        df_train, df_val, df_test = get_fallback_splits(seed)
        return df_train, df_val, df_test, True


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip() != ""]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified sample of n rows — takes n//2 from each class."""
    if n is None or len(df) <= n:
        return df
    per_class = n // 2
    # Sample each class separately and concatenate — avoids pandas 2.x
    # groupby/apply behaviour that can drop the groupby key column.
    parts = []
    for label_val in df["label"].unique():
        subset = df[df["label"] == label_val]
        parts.append(subset.sample(min(len(subset), per_class), random_state=seed))
    sampled = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info(f"  Sampled {len(sampled)} rows (from {len(df)})")
    return sampled


# ── Metrics helper ────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["FAKE", "REAL"], zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    cfg  = load_config()
    seed = set_seed()

    logger.info("=" * 60)
    logger.info("Training Baseline: TF-IDF + Logistic Regression")
    logger.info(f"Random seed: {seed}")
    logger.info("=" * 60)

    # ── Load data ────────────────────────────────────────────────────────────
    df_train, df_val, df_test, using_fallback = load_splits_with_fallback(cfg, seed)

    if not using_fallback:
        train_n = cfg["data"].get("train_sample_size")
        val_n   = cfg["data"].get("val_sample_size")
        test_n  = cfg["data"].get("test_sample_size")
        df_train = _sample(df_train, train_n, seed)
        df_val   = _sample(df_val,   val_n,   seed)
        df_test  = _sample(df_test,  test_n,  seed)

    X_train, y_train = df_train["text"].tolist(), df_train["label"].tolist()
    X_val,   y_val   = df_val["text"].tolist(),   df_val["label"].tolist()
    X_test,  y_test  = df_test["text"].tolist(),  df_test["label"].tolist()

    logger.info(f"Training samples  : {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    logger.info(f"Test samples      : {len(X_test)}")
    logger.info(f"Fallback data used: {using_fallback}")

    # ── Train ────────────────────────────────────────────────────────────────
    model = BaselineModel()
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    logger.info(f"Training completed in {train_time:.1f}s")

    # ── Validation ───────────────────────────────────────────────────────────
    logger.info("Evaluating on validation set...")
    y_val_pred = np.argmax(model.predict_proba(X_val), axis=1)
    val_m = compute_metrics(y_val, y_val_pred)
    logger.info(f"Val accuracy: {val_m['accuracy']:.4f}  |  Val F1: {val_m['f1']:.4f}")
    logger.info("Val classification report:\n" + val_m["classification_report"])

    # ── Test (evaluated once — not used for tuning) ──────────────────────────
    logger.info("Evaluating on test set (final)...")
    t_inf = time.time()
    y_test_proba = model.predict_proba(X_test)
    inf_ms = (time.time() - t_inf) / max(len(X_test), 1) * 1000
    y_test_pred = np.argmax(y_test_proba, axis=1)
    test_m = compute_metrics(y_test, y_test_pred)
    logger.info(f"Test accuracy: {test_m['accuracy']:.4f}  |  Test F1: {test_m['f1']:.4f}")
    logger.info("Test classification report:\n" + test_m["classification_report"])

    # ── Top features ─────────────────────────────────────────────────────────
    top_features = model.get_top_features(n=20)
    logger.info("Top 10 REAL-associated words:")
    for feat, score in top_features["real"][:10]:
        logger.info(f"  +{score:.4f}  {feat}")
    logger.info("Top 10 FAKE-associated words:")
    for feat, score in top_features["fake"][:10]:
        logger.info(f"   {score:.4f}  {feat}")

    # ── Save model ───────────────────────────────────────────────────────────
    model.save()

    # ── Save metrics ─────────────────────────────────────────────────────────
    metrics_out = {
        "model": "TF-IDF + Logistic Regression",
        "using_fallback_data": using_fallback,
        "training_samples": len(X_train),
        "training_time_seconds": round(train_time, 2),
        "inference_time_ms_per_sample": round(inf_ms, 4),
        "validation": {k: v for k, v in val_m.items() if k != "classification_report"},
        "test": test_m,
        "top_features": top_features,
        "config": cfg["baseline"],
    }
    metrics_path = resolve_path(cfg["baseline"]["metrics_path"])
    save_json(metrics_out, str(metrics_path))
    logger.info(f"Metrics saved → {metrics_path}")

    logger.info("=" * 60)
    logger.info("Baseline training complete.")
    logger.info(f"  Test Accuracy : {test_m['accuracy']:.4f}")
    logger.info(f"  Test F1       : {test_m['f1']:.4f}")
    logger.info("Next step: python scripts/train_distilbert.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
