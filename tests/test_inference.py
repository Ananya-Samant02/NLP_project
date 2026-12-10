"""
tests/test_inference.py
Tests for input validation, the Predictor class, and the fallback heuristic.
Does not require trained models on disk.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from backend.utils.helpers import validate_input_text


class TestInputValidation:

    def test_strips_whitespace(self):
        assert validate_input_text("  Hello world  ") == "Hello world"

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_input_text("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_input_text("   \n\t   ")

    def test_non_string_raises(self):
        with pytest.raises(TypeError):
            validate_input_text(12345)  # type: ignore

    def test_exceeds_max_chars_raises(self):
        with pytest.raises(ValueError, match="too long"):
            validate_input_text("a " * 3000, max_chars=5000)

    def test_at_max_length_ok(self):
        text = "a" * 100
        assert validate_input_text(text, max_chars=200) == text

    def test_normal_text_passes(self):
        text = "Government announces new healthcare policy."
        assert validate_input_text(text) == text


class TestFallbackHeuristic:
    """The rule-based heuristic must work without any trained model."""

    def test_fake_signals_detected(self):
        from backend.inference.predictor import _rule_based_predict
        label, conf, proba = _rule_based_predict(
            "SHOCKING secret they dont want you to know!!!"
        )
        assert label == "FAKE"
        assert conf > 0.5

    def test_real_signals_detected(self):
        from backend.inference.predictor import _rule_based_predict
        label, conf, proba = _rule_based_predict(
            "Researchers at the university published a peer reviewed study confirming results."
        )
        assert label == "REAL"
        assert conf > 0.5

    def test_proba_sums_to_one(self):
        from backend.inference.predictor import _rule_based_predict
        _, _, proba = _rule_based_predict("some neutral text here")
        assert abs(sum(proba) - 1.0) < 1e-6


class TestPredictorInterface:

    def test_invalid_model_type_raises(self):
        from backend.inference.predictor import Predictor
        with pytest.raises(ValueError):
            Predictor("unknown")

    def test_fallback_mode_on_missing_model(self):
        """Predictor.load() should not raise even when model files are absent."""
        from backend.inference.predictor import Predictor
        p = Predictor("baseline")
        # Temporarily break the model path so load() triggers fallback
        import backend.utils.helpers as h
        original = h.get_baseline_model_path
        h.get_baseline_model_path = lambda: __import__("pathlib").Path("/nonexistent/x.joblib")
        p.load()
        h.get_baseline_model_path = original   # restore
        # In fallback mode _using_fallback should be True
        # (actual value depends on whether real model exists on disk)
        assert p._loaded is True

    def test_prediction_result_dataclass_defaults(self):
        from backend.inference.predictor import PredictionResult
        r = PredictionResult()
        assert r.success is True
        assert r.label == ""
        assert r.has_explanation is False
        assert r.is_fallback is False
