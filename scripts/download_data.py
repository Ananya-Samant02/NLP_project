"""
scripts/download_data.py
─────────────────────────────────────────────────────────────
Downloads the WELFake and LIAR datasets from Hugging Face
and saves them as CSV/TSV files in data/raw/.

Run from the project root:
    python scripts/download_data.py

No manual downloads required — both datasets are public and
available via the Hugging Face `datasets` library.

Datasets used
─────────────
WELFake  — davanstrien/WELFake  (CC BY 4.0)
           72,134 news articles, binary labels (0=fake, 1=real)
           Columns: Unnamed: 0, title, text, label

LIAR     — ucsbai/liar  (academic use)
           12,836 short political statements, 6-class labels
           Used here for demo examples and secondary validation.
"""

import sys
import os

# Allow running from project root without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from backend.utils.helpers import load_config, setup_logging, resolve_path

logger = setup_logging("download_data")


def download_welfake(raw_dir: Path) -> Path:
    """Download WELFake dataset and save to CSV."""
    from datasets import load_dataset  # type: ignore

    out_path = raw_dir / "welfake.csv"
    if out_path.exists():
        logger.info(f"WELFake already downloaded at {out_path}. Skipping.")
        return out_path

    logger.info("Downloading WELFake dataset from Hugging Face...")
    logger.info("This may take a few minutes (~180 MB download).")

    try:
        ds = load_dataset("davanstrien/WELFake", split="train")
    except Exception as e:
        logger.error(f"Failed to download WELFake: {e}")
        raise

    df = ds.to_pandas()
    logger.info(f"WELFake downloaded: {len(df)} rows, columns: {list(df.columns)}")

    # Normalise column names
    df.columns = [c.lower().strip() for c in df.columns]

    # Rename columns to standard names if needed
    col_map = {}
    if "label" not in df.columns:
        # Try common alternatives
        for candidate in ["Label", "fake", "class"]:
            if candidate.lower() in df.columns:
                col_map[candidate.lower()] = "label"
                break

    if col_map:
        df.rename(columns=col_map, inplace=True)

    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"WELFake saved to {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def download_liar(raw_dir: Path) -> Path:
    """Download LIAR dataset and save to CSV."""
    from datasets import load_dataset  # type: ignore

    out_path = raw_dir / "liar.csv"
    if out_path.exists():
        logger.info(f"LIAR already downloaded at {out_path}. Skipping.")
        return out_path

    logger.info("Downloading LIAR dataset from Hugging Face (~2.5 MB)...")

    try:
        ds = load_dataset("ucsbai/liar")
    except Exception as e:
        logger.error(f"Failed to download LIAR: {e}")
        raise

    # Combine all splits
    import pandas as pd
    frames = []
    for split_name in ds.keys():
        split_df = ds[split_name].to_pandas()
        split_df["split"] = split_name
        frames.append(split_df)

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"LIAR downloaded: {len(df)} rows, columns: {list(df.columns)}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"LIAR saved to {out_path}  ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def verify_downloads(raw_dir: Path) -> bool:
    """Quick sanity check that the downloaded files look correct."""
    import pandas as pd

    all_ok = True

    welfake_path = raw_dir / "welfake.csv"
    if welfake_path.exists():
        try:
            df = pd.read_csv(welfake_path, nrows=5)
            logger.info(f"WELFake verification OK — columns: {list(df.columns)}")
        except Exception as e:
            logger.error(f"WELFake verification failed: {e}")
            all_ok = False
    else:
        logger.error("WELFake file missing.")
        all_ok = False

    liar_path = raw_dir / "liar.csv"
    if liar_path.exists():
        try:
            df = pd.read_csv(liar_path, nrows=5)
            logger.info(f"LIAR verification OK — columns: {list(df.columns)}")
        except Exception as e:
            logger.error(f"LIAR verification failed: {e}")
            all_ok = False
    else:
        logger.error("LIAR file missing.")
        all_ok = False

    return all_ok


def main():
    # Ensure NLTK stopwords are available (needed by preprocessing)
    try:
        import nltk
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        logger.info("NLTK data ready.")
    except Exception as e:
        logger.warning(f"NLTK download warning (non-fatal): {e}")

    cfg = load_config()
    raw_dir = resolve_path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Dataset Download Script")
    logger.info("=" * 60)

    download_welfake(raw_dir)
    download_liar(raw_dir)

    ok = verify_downloads(raw_dir)

    if ok:
        logger.info("=" * 60)
        logger.info("All datasets downloaded and verified successfully.")
        logger.info("Next step: python scripts/prepare_data.py")
        logger.info("=" * 60)
    else:
        logger.error("One or more downloads failed. Check the log above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
