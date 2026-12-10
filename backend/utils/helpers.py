"""
backend/utils/helpers.py
─────────────────────────────────────────────────────────────
Shared utility functions used across the project:
  - config loading
  - logging setup
  - path resolution
  - seed setting
  - safe device detection
"""

import os
import sys
import logging
import yaml
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


# ── Project root ────────────────────────────────────────────────────────────
def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    # This file lives at backend/utils/helpers.py
    # So project root is three levels up.
    return Path(__file__).resolve().parent.parent.parent


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root."""
    return get_project_root() / relative_path


# ── Config ──────────────────────────────────────────────────────────────────
_config_cache: Optional[Dict[str, Any]] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load the YAML configuration file.
    Results are cached so the file is only read once per process.
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    if config_path is None:
        env_path = os.environ.get("CONFIG_PATH", "configs/config.yaml")
        config_path = str(resolve_path(env_path))

    with open(config_path, "r", encoding="utf-8") as fh:
        _config_cache = yaml.safe_load(fh)

    return _config_cache


# ── Logging ─────────────────────────────────────────────────────────────────
def setup_logging(name: str = "fakenews", level: Optional[str] = None) -> logging.Logger:
    """
    Configure and return a named logger.
    Log level can be overridden via config or the DEBUG env variable.
    """
    cfg = load_config()
    log_cfg = cfg.get("logging", {})

    if level is None:
        debug_env = os.environ.get("DEBUG", "false").lower() == "true"
        level = "DEBUG" if debug_env else log_cfg.get("log_level", "INFO")

    log_dir = resolve_path(log_cfg.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "project.log"

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(numeric_level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(numeric_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(numeric_level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ── Reproducibility ─────────────────────────────────────────────────────────
def set_seed(seed: Optional[int] = None) -> int:
    """Set random seeds for reproducibility. Returns the seed used."""
    if seed is None:
        cfg = load_config()
        seed = cfg.get("project", {}).get("seed", 42)

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    return seed


# ── Device detection ────────────────────────────────────────────────────────
def get_device():
    """
    Detect the best available device.
    Respects the FORCE_CPU environment variable.
    Returns a torch.device object.
    """
    try:
        import torch
        force_cpu = os.environ.get("FORCE_CPU", "false").lower() == "true"
        if not force_cpu and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        return device
    except ImportError:
        return None


def get_device_name() -> str:
    """Return a human-readable device string."""
    device = get_device()
    if device is None:
        return "cpu"
    if str(device) == "cuda":
        try:
            import torch
            return f"cuda ({torch.cuda.get_device_name(0)})"
        except Exception:
            return "cuda"
    return "cpu"


# ── JSON utilities ───────────────────────────────────────────────────────────
def save_json(data: Dict[str, Any], path: str) -> None:
    """Save a dictionary as a JSON file, creating parent dirs if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def load_json(path: str) -> Dict[str, Any]:
    """Load a JSON file and return its contents."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ── Input validation ─────────────────────────────────────────────────────────
def validate_input_text(text: str, max_chars: Optional[int] = None) -> str:
    """
    Validate and sanitise user-supplied text.
    - Strips leading/trailing whitespace
    - Raises ValueError for empty input
    - Raises ValueError if input exceeds max_chars
    Returns the cleaned text.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("Input text is empty. Please enter a news headline or article.")

    if max_chars is None:
        cfg = load_config()
        max_chars = cfg.get("data", {}).get("max_input_chars", 5000)

    if len(text) > max_chars:
        raise ValueError(
            f"Input is too long ({len(text)} characters). "
            f"Please limit input to {max_chars} characters."
        )

    return text


# ── Artifact path helpers ────────────────────────────────────────────────────
def get_baseline_model_path() -> Path:
    cfg = load_config()
    return resolve_path(cfg["baseline"]["model_path"])


def get_vectorizer_path() -> Path:
    cfg = load_config()
    return resolve_path(cfg["baseline"]["vectorizer_path"])


def get_distilbert_model_dir() -> Path:
    cfg = load_config()
    return resolve_path(cfg["distilbert"]["model_dir"])


def models_exist() -> Dict[str, bool]:
    """Return which trained models are available."""
    return {
        "baseline": get_baseline_model_path().exists() and get_vectorizer_path().exists(),
        "distilbert": (get_distilbert_model_dir() / "config.json").exists(),
    }
