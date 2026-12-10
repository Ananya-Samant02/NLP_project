"""
backend/models/distilbert_model.py
DistilBERT-based binary classifier for fake news detection.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from backend.utils.helpers import load_config, setup_logging, resolve_path, get_device

logger = setup_logging("distilbert_model")

LABEL_MAP = {0: "FAKE", 1: "REAL"}

# DistilBERT does not use token_type_ids — strip them if the tokenizer adds them
_DISTILBERT_KEYS = {"input_ids", "attention_mask"}


def _clean_inputs(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if k in _DISTILBERT_KEYS}


class DistilBERTModel:

    def __init__(self):
        cfg = load_config()["distilbert"]
        self.model_name = cfg["model_name"]
        self.num_labels = cfg["num_labels"]
        self.max_length = cfg["max_length"]
        self._model_dir = resolve_path(cfg["model_dir"])
        self.device     = get_device()
        self.tokenizer  = None
        self.model      = None

    def load_pretrained_base(self) -> None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        logger.info(f"Loading base model: {self.model_name}")
        logger.info(f"Device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels,
        )
        self.model.to(self.device)
        logger.info("Base model loaded.")

    def predict(self, text: str) -> Tuple[str, float, np.ndarray]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        self.model.eval()
        with torch.no_grad():
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True,
                padding=True, max_length=self.max_length,
            )
            inputs = _clean_inputs(inputs)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            proba = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        predicted_int = int(np.argmax(proba))
        return LABEL_MAP[predicted_int], float(proba[predicted_int]), proba

    def predict_batch(self, texts: list, batch_size: int = 32) -> list:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        self.model.eval()
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            with torch.no_grad():
                inputs = self.tokenizer(
                    batch, return_tensors="pt", truncation=True,
                    padding=True, max_length=self.max_length,
                )
                inputs = _clean_inputs(inputs)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                probas  = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            for proba in probas:
                predicted_int = int(np.argmax(proba))
                results.append((LABEL_MAP[predicted_int], float(proba[predicted_int]), proba))
        return results

    def save(self, model_dir: Optional[Path] = None) -> None:
        model_dir = model_dir or self._model_dir
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(model_dir))
        self.tokenizer.save_pretrained(str(model_dir))
        logger.info(f"DistilBERT model saved → {model_dir}")

    @classmethod
    def load(cls, model_dir: Optional[Path] = None) -> "DistilBERTModel":
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        cfg       = load_config()["distilbert"]
        model_dir = model_dir or resolve_path(cfg["model_dir"])
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"DistilBERT model not found at {model_dir}.\n"
                "Please run: python scripts/train_distilbert.py"
            )
        instance            = cls.__new__(cls)
        instance.max_length = cfg["max_length"]
        instance._model_dir = model_dir
        instance.device     = get_device()
        logger.info(f"Loading fine-tuned DistilBERT from {model_dir}")
        logger.info(f"Device: {instance.device}")
        instance.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        instance.model     = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        instance.model.to(instance.device)
        instance.model.eval()
        logger.info("DistilBERT model loaded.")
        return instance
