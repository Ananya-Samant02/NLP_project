"""
backend/models/baseline.py
─────────────────────────────────────────────────────────────
TF-IDF + Logistic Regression baseline model.

This module provides the BaselineModel class which wraps:
  - sklearn TfidfVectorizer
  - sklearn LogisticRegression

Design choices
──────────────
- TF-IDF is fitted ONLY on training data (no leakage).
- The vectorizer and model are saved/loaded separately so the
  Streamlit app can load them at startup without retraining.
- Serialisation uses joblib (safe, efficient for sklearn objects).
- class_weight='balanced' compensates for any class imbalance.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from backend.utils.helpers import load_config, setup_logging, resolve_path

logger = setup_logging("baseline_model")

LABEL_MAP = {0: "FAKE", 1: "REAL"}


class BaselineModel:
    """
    TF-IDF + Logistic Regression classifier for fake news detection.

    Usage
    ─────
    Training:
        model = BaselineModel()
        model.fit(X_train, y_train)
        model.save()

    Inference:
        model = BaselineModel.load()
        label, confidence, proba = model.predict("Some news text...")
    """

    def __init__(self):
        cfg = load_config()
        bl_cfg = cfg["baseline"]

        self.vectorizer = TfidfVectorizer(
            max_features=bl_cfg["tfidf_max_features"],
            ngram_range=(bl_cfg["tfidf_ngram_min"], bl_cfg["tfidf_ngram_max"]),
            sublinear_tf=bl_cfg["tfidf_sublinear_tf"],
            min_df=bl_cfg["tfidf_min_df"],
            max_df=bl_cfg["tfidf_max_df"],
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-zA-Z]\w+\b",
        )

        self.classifier = LogisticRegression(
            C=bl_cfg["lr_C"],
            max_iter=bl_cfg["lr_max_iter"],
            class_weight=bl_cfg["lr_class_weight"],
            solver=bl_cfg["lr_solver"],
            random_state=load_config()["project"]["seed"],
        )

        self._is_fitted = False
        self._vectorizer_path = resolve_path(bl_cfg["vectorizer_path"])
        self._model_path = resolve_path(bl_cfg["model_path"])

    # ── Training ────────────────────────────────────────────────────────────

    def fit(self, X_train: list, y_train: list) -> "BaselineModel":
        """
        Fit the TF-IDF vectorizer and Logistic Regression classifier.

        IMPORTANT: X_train must contain only training texts.
        Never pass validation or test texts here.
        """
        logger.info("Fitting TF-IDF vectorizer on training data...")
        X_tfidf = self.vectorizer.fit_transform(X_train)
        logger.info(
            f"TF-IDF matrix: {X_tfidf.shape[0]} samples × "
            f"{X_tfidf.shape[1]} features"
        )

        logger.info("Training Logistic Regression classifier...")
        self.classifier.fit(X_tfidf, y_train)
        self._is_fitted = True
        logger.info("Baseline model training complete.")
        return self

    # ── Inference ────────────────────────────────────────────────────────────

    def predict_proba(self, texts: list) -> np.ndarray:
        """Return class probability matrix (N × 2)."""
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")
        X = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X)

    def predict(
        self, text: str
    ) -> Tuple[str, float, np.ndarray]:
        """
        Predict a single text.

        Returns
        ───────
        label       : "FAKE" or "REAL"
        confidence  : probability of the predicted class (0–1)
        proba       : full probability array [P(FAKE), P(REAL)]
        """
        proba = self.predict_proba([text])[0]
        predicted_int = int(np.argmax(proba))
        label = LABEL_MAP[predicted_int]
        confidence = float(proba[predicted_int])
        return label, confidence, proba

    def predict_batch(self, texts: list) -> list:
        """Predict a list of texts. Returns list of (label, confidence, proba)."""
        probas = self.predict_proba(texts)
        results = []
        for proba in probas:
            predicted_int = int(np.argmax(proba))
            label = LABEL_MAP[predicted_int]
            confidence = float(proba[predicted_int])
            results.append((label, confidence, proba))
        return results

    # ── Serialisation ────────────────────────────────────────────────────────

    def save(
        self,
        model_path: Optional[Path] = None,
        vectorizer_path: Optional[Path] = None,
    ) -> None:
        """Save the model and vectorizer to disk using joblib."""
        model_path = model_path or self._model_path
        vectorizer_path = vectorizer_path or self._vectorizer_path

        model_path.parent.mkdir(parents=True, exist_ok=True)
        vectorizer_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.classifier, model_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        logger.info(f"Model saved      → {model_path}")
        logger.info(f"Vectorizer saved → {vectorizer_path}")

    @classmethod
    def load(
        cls,
        model_path: Optional[Path] = None,
        vectorizer_path: Optional[Path] = None,
    ) -> "BaselineModel":
        """Load a previously trained model from disk."""
        cfg = load_config()["baseline"]
        model_path = model_path or resolve_path(cfg["model_path"])
        vectorizer_path = vectorizer_path or resolve_path(cfg["vectorizer_path"])

        if not model_path.exists():
            raise FileNotFoundError(
                f"Baseline model not found at {model_path}.\n"
                "Please run: python scripts/train_baseline.py"
            )
        if not vectorizer_path.exists():
            raise FileNotFoundError(
                f"TF-IDF vectorizer not found at {vectorizer_path}.\n"
                "Please run: python scripts/train_baseline.py"
            )

        instance = cls.__new__(cls)
        instance.classifier = joblib.load(model_path)
        instance.vectorizer = joblib.load(vectorizer_path)
        instance._is_fitted = True
        instance._model_path = model_path
        instance._vectorizer_path = vectorizer_path
        logger.info(f"Baseline model loaded from {model_path}")
        return instance

    # ── Feature importance ────────────────────────────────────────────────────

    def get_top_features(self, n: int = 20) -> dict:
        """
        Return the top N features most associated with each class.
        Uses the Logistic Regression coefficients.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        coef = self.classifier.coef_[0]  # shape: (n_features,)

        # Positive coef → associated with class 1 (REAL)
        # Negative coef → associated with class 0 (FAKE)
        top_real_idx = np.argsort(coef)[-n:][::-1]
        top_fake_idx = np.argsort(coef)[:n]

        return {
            "real": [(feature_names[i], float(coef[i])) for i in top_real_idx],
            "fake": [(feature_names[i], float(coef[i])) for i in top_fake_idx],
        }
