"""
scripts/evaluate.py
─────────────────────────────────────────────────────────────
Generate a side-by-side comparison of both models:
  - Baseline: TF-IDF + Logistic Regression
  - Advanced: DistilBERT (fine-tuned)

Outputs
───────
  artifacts/metrics/model_comparison.json
  artifacts/metrics/confusion_matrices.png

Run from the project root:
    python scripts/evaluate.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from backend.utils.helpers import (
    load_config, setup_logging, resolve_path, set_seed, save_json, load_json
)

logger = setup_logging("evaluate")


def load_metrics(path: Path) -> dict:
    if not path.exists():
        logger.warning(f"Metrics file not found: {path}")
        return {}
    return load_json(str(path))


def plot_confusion_matrices(bl_cm, db_cm, out_path: Path) -> None:
    """Plot side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ["FAKE", "REAL"]

    for ax, cm, title in zip(
        axes,
        [np.array(bl_cm), np.array(db_cm)],
        ["TF-IDF + Logistic Regression", "DistilBERT (fine-tuned)"],
    ):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    plt.suptitle(
        "Confusion Matrices — Fake News Detection",
        fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches="tight", dpi=150)
    plt.close()
    logger.info(f"Confusion matrix plot saved → {out_path}")


def plot_metrics_comparison(comparison: dict, out_path: Path) -> None:
    """Bar chart comparing key metrics across both models."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    models = list(comparison.keys())
    x = np.arange(len(metrics))
    width = 0.35
    colors = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model_name, model_metrics) in enumerate(comparison.items()):
        values = [model_metrics.get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width, values, width, label=model_name, color=colors[i], alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9,
            )

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Test Set Performance", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([m.capitalize() for m in metrics], fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    bar_path = out_path.parent / "metrics_comparison.png"
    plt.savefig(str(bar_path), bbox_inches="tight", dpi=150)
    plt.close()
    logger.info(f"Metrics comparison plot saved → {bar_path}")


def main():
    cfg = load_config()
    set_seed()

    logger.info("=" * 60)
    logger.info("Model Evaluation & Comparison")
    logger.info("=" * 60)

    baseline_metrics = load_metrics(resolve_path(cfg["baseline"]["metrics_path"]))
    distilbert_metrics = load_metrics(resolve_path(cfg["distilbert"]["metrics_path"]))

    comparison = {}

    if baseline_metrics:
        bl_test = baseline_metrics.get("test", {})
        comparison["TF-IDF + LR"] = {
            "accuracy": bl_test.get("accuracy", 0),
            "precision": bl_test.get("precision", 0),
            "recall": bl_test.get("recall", 0),
            "f1": bl_test.get("f1", 0),
            "inference_time_ms": baseline_metrics.get("inference_time_ms_per_sample", 0),
            "training_time_s": baseline_metrics.get("training_time_seconds", 0),
        }

    if distilbert_metrics:
        db_test = distilbert_metrics.get("test", {})
        comparison["DistilBERT"] = {
            "accuracy": db_test.get("accuracy", 0),
            "precision": db_test.get("precision", 0),
            "recall": db_test.get("recall", 0),
            "f1": db_test.get("f1", 0),
            "inference_time_ms": distilbert_metrics.get("inference_time_ms_per_sample", 0),
            "training_time_min": distilbert_metrics.get("total_training_time_minutes", 0),
        }

    if not comparison:
        logger.error(
            "No metrics found. Train models first:\n"
            "  python scripts/train_baseline.py\n"
            "  python scripts/train_distilbert.py"
        )
        return

    # ── Print comparison table ───────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("MODEL COMPARISON (Test Set)")
    logger.info("=" * 50)
    header = f"{'Metric':<20}" + "".join(f"{m:<20}" for m in comparison.keys())
    logger.info(header)
    logger.info("-" * (20 + 20 * len(comparison)))
    for metric in ["accuracy", "precision", "recall", "f1"]:
        row = f"{metric.capitalize():<20}"
        for model_data in comparison.values():
            row += f"{model_data.get(metric, 'N/A'):<20.4f}"
        logger.info(row)
    logger.info("=" * 50)

    # ── Save comparison JSON ──────────────────────────────────────────────
    out_path = resolve_path(cfg["evaluation"]["comparison_path"])
    save_json(comparison, str(out_path))
    logger.info(f"Comparison saved → {out_path}")

    # ── Plots ─────────────────────────────────────────────────────────────
    cm_path = resolve_path(cfg["evaluation"]["confusion_matrix_path"])

    bl_cm = baseline_metrics.get("test", {}).get("confusion_matrix", [[0, 0], [0, 0]]) if baseline_metrics else [[0, 0], [0, 0]]
    db_cm = distilbert_metrics.get("test", {}).get("confusion_matrix", [[0, 0], [0, 0]]) if distilbert_metrics else [[0, 0], [0, 0]]

    if baseline_metrics or distilbert_metrics:
        try:
            plot_confusion_matrices(bl_cm, db_cm, cm_path)
            plot_metrics_comparison(comparison, cm_path)
        except Exception as e:
            logger.warning(f"Plot generation error (non-fatal): {e}")

    logger.info("=" * 60)
    logger.info("Evaluation complete.")
    logger.info("Next step: streamlit run frontend/app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
