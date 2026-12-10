"""
tests/test_baseline.py
Tests for the TF-IDF + Logistic Regression baseline model.
Uses synthetic training data so no large CSV is required.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from backend.models.baseline import BaselineModel


@pytest.fixture(scope="module")
def trained_model():
    """Train a small model on synthetic data."""
    from backend.utils.fallback_data import FALLBACK_TEXTS
    texts  = [t for t, _ in FALLBACK_TEXTS]
    labels = [l for _, l in FALLBACK_TEXTS]
    m = BaselineModel()
    m.fit(texts, labels)
    return m


class TestBaselineModel:

    def test_training_runs(self, trained_model):
        assert trained_model._is_fitted

    def test_predict_returns_valid_label(self, trained_model):
        label, conf, proba = trained_model.predict("government policy officially announced")
        assert label in ("FAKE", "REAL")
        assert 0.0 <= conf <= 1.0
        assert len(proba) == 2

    def test_probabilities_sum_to_one(self, trained_model):
        _, _, proba = trained_model.predict("scientists publish research journal")
        assert abs(sum(proba) - 1.0) < 1e-6

    def test_confidence_is_max_proba(self, trained_model):
        label, conf, proba = trained_model.predict("government health policy")
        assert abs(conf - max(proba)) < 1e-6

    def test_batch_predict(self, trained_model):
        texts   = ["official government policy announced", "shocking secret exposed"]
        results = trained_model.predict_batch(texts)
        assert len(results) == 2
        for label, conf, proba in results:
            assert label in ("FAKE", "REAL")
            assert 0.0 <= conf <= 1.0

    def test_predict_proba_shape(self, trained_model):
        proba = trained_model.predict_proba(["text one", "text two", "text three"])
        assert proba.shape == (3, 2)

    def test_top_features(self, trained_model):
        features = trained_model.get_top_features(n=5)
        assert "real" in features and "fake" in features
        assert len(features["real"]) <= 5
        assert len(features["fake"]) <= 5

    def test_missing_model_raises(self):
        from pathlib import Path
        with pytest.raises(FileNotFoundError):
            BaselineModel.load(
                model_path=Path("/nonexistent/model.joblib"),
                vectorizer_path=Path("/nonexistent/vec.joblib"),
            )

    def test_save_and_load_roundtrip(self, trained_model, tmp_path):
        mp  = tmp_path / "model.joblib"
        vp  = tmp_path / "vec.joblib"
        trained_model.save(model_path=mp, vectorizer_path=vp)
        assert mp.exists() and vp.exists()

        loaded = BaselineModel.load(model_path=mp, vectorizer_path=vp)
        orig_label, _, _   = trained_model.predict("government policy health")
        loaded_label, _, _ = loaded.predict("government policy health")
        assert orig_label == loaded_label
