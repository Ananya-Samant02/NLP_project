"""
scripts/prepare_data.py
─────────────────────────────────────────────────────────────
Data preparation pipeline:

1.  Load raw WELFake CSV
2.  Validate schema and data types
3.  Handle missing values
4.  Remove duplicates
5.  Normalise labels  → 0 = FAKE, 1 = REAL
6.  Combine title + text into a single 'text' column
7.  Clean text (lowercase, remove URLs, stopwords, etc.)
8.  Stratified train / validation / test split
9.  Analyse class distribution
10. Save processed splits to data/processed/

IMPORTANT — data leakage prevention
─────────────────────────────────────
The TF-IDF vectorizer is fitted ONLY on the training set.
The test set is never touched during training or validation.
Random seed is fixed for reproducibility.

Run from the project root:
    python scripts/prepare_data.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from backend.utils.helpers import load_config, setup_logging, resolve_path, set_seed
from backend.preprocessing.text_cleaner import TextCleaner

logger = setup_logging("prepare_data")


# ── Label mapping ────────────────────────────────────────────────────────────
# WELFake: 0 = Fake, 1 = Real
# We keep this convention throughout the project.
LABEL_MAP = {0: "FAKE", 1: "REAL"}
LABEL_INT_MAP = {"FAKE": 0, "REAL": 1}


def load_raw_welfake(raw_path: Path) -> pd.DataFrame:
    """Load and perform initial validation of the raw WELFake CSV."""
    logger.info(f"Loading raw WELFake from {raw_path}")

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw WELFake dataset not found at {raw_path}.\n"
            "Please run: python scripts/download_data.py"
        )

    df = pd.read_csv(raw_path)
    logger.info(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

    # ── Validate required columns ────────────────────────────────────────────
    # WELFake may have columns: Unnamed: 0 / serial_number, title, text, label
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    # Identify text and label columns
    text_col = None
    for candidate in ["text", "content", "article", "body"]:
        if candidate in df.columns:
            text_col = candidate
            break

    title_col = None
    for candidate in ["title", "headline"]:
        if candidate in df.columns:
            title_col = candidate
            break

    label_col = None
    for candidate in ["label", "fake", "class", "target"]:
        if candidate in df.columns:
            label_col = candidate
            break

    if label_col is None:
        raise ValueError(f"Could not find a label column. Available: {list(df.columns)}")

    logger.info(f"Identified columns — text: {text_col}, title: {title_col}, label: {label_col}")

    # ── Combine title + text ─────────────────────────────────────────────────
    if title_col and text_col:
        # Concatenate title and text with a separator
        df["combined_text"] = (
            df[title_col].fillna("").astype(str)
            + " "
            + df[text_col].fillna("").astype(str)
        )
    elif text_col:
        df["combined_text"] = df[text_col].fillna("").astype(str)
    elif title_col:
        df["combined_text"] = df[title_col].fillna("").astype(str)
    else:
        raise ValueError("No text or title column found.")

    # ── Normalise label ───────────────────────────────────────────────────────
    # Ensure label is integer 0/1
    df["label"] = pd.to_numeric(df[label_col], errors="coerce")

    # Drop rows where label is NaN or not in {0, 1}
    before = len(df)
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)
    after = len(df)
    if before != after:
        logger.info(f"Dropped {before - after} rows with invalid labels.")

    # Keep only necessary columns
    df = df[["combined_text", "label"]].copy()
    df.rename(columns={"combined_text": "text"}, inplace=True)

    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline applied to the dataframe."""
    logger.info("Applying missing value handling...")

    # Drop rows with empty text
    before = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    logger.info(f"Removed {before - len(df)} rows with missing/empty text.")

    logger.info("Removing duplicate entries...")
    before = len(df)
    df = df.drop_duplicates(subset=["text"])
    logger.info(f"Removed {before - len(df)} duplicate rows.")

    logger.info("Cleaning text...")
    cleaner = TextCleaner()
    df["text"] = cleaner.clean_batch(df["text"].tolist())

    # Drop any rows that became empty after cleaning
    before = len(df)
    df = df[df["text"].str.strip() != ""]
    logger.info(f"Removed {before - len(df)} rows that became empty after cleaning.")

    df = df.reset_index(drop=True)
    logger.info(f"Final cleaned dataset: {len(df)} rows.")
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/val/test split.

    Leakage prevention
    ──────────────────
    1. Test set is separated first and never used in any further step
       until final evaluation.
    2. Validation set is carved from the remaining training data.
    3. All splits use the same random seed for reproducibility.
    """
    # First split off the test set
    df_trainval, df_test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )

    # Adjust val_size relative to trainval size
    relative_val_size = val_size / (1.0 - test_size)

    df_train, df_val = train_test_split(
        df_trainval,
        test_size=relative_val_size,
        stratify=df_trainval["label"],
        random_state=seed,
    )

    return df_train, df_val, df_test


def analyse_distribution(df: pd.DataFrame, split_name: str) -> None:
    """Log class distribution statistics."""
    counts = df["label"].value_counts()
    total = len(df)
    logger.info(f"  {split_name}:")
    for label_int, label_name in LABEL_MAP.items():
        count = counts.get(label_int, 0)
        pct = 100 * count / total if total > 0 else 0
        logger.info(f"    {label_name} (label={label_int}): {count} ({pct:.1f}%)")
    logger.info(f"    Total: {total}")


def compute_text_statistics(df: pd.DataFrame, split_name: str) -> None:
    """Log token count statistics for the text column."""
    lengths = df["text"].str.split().str.len()
    logger.info(
        f"  {split_name} text length (tokens): "
        f"mean={lengths.mean():.1f}, "
        f"median={lengths.median():.0f}, "
        f"min={lengths.min()}, "
        f"max={lengths.max()}"
    )


def main():
    cfg = load_config()
    seed = set_seed()

    logger.info("=" * 60)
    logger.info("Data Preparation Pipeline")
    logger.info(f"Random seed: {seed}")
    logger.info("=" * 60)

    # ── Load ────────────────────────────────────────────────────────────────
    raw_path = resolve_path("data/raw/welfake.csv")
    df = load_raw_welfake(raw_path)

    # ── Clean ───────────────────────────────────────────────────────────────
    df = clean_dataframe(df)

    # ── Split ───────────────────────────────────────────────────────────────
    test_size = cfg["data"]["test_size"]
    val_size = cfg["data"]["val_size"]

    df_train, df_val, df_test = split_data(df, test_size, val_size, seed)

    # ── Analyse distribution ─────────────────────────────────────────────────
    logger.info("Class distribution:")
    analyse_distribution(df_train, "Train")
    analyse_distribution(df_val, "Validation")
    analyse_distribution(df_test, "Test")

    logger.info("Text statistics:")
    compute_text_statistics(df_train, "Train")

    # ── Save ────────────────────────────────────────────────────────────────
    processed_dir = resolve_path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)

    logger.info(f"Saved train  → {train_path}  ({len(df_train)} rows)")
    logger.info(f"Saved val    → {val_path}  ({len(df_val)} rows)")
    logger.info(f"Saved test   → {test_path}  ({len(df_test)} rows)")

    logger.info("=" * 60)
    logger.info("Data preparation complete.")
    logger.info("Next step: python scripts/train_baseline.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
