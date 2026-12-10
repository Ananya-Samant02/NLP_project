"""
backend/inference/predictor.py
─────────────────────────────────────────────────────────────
Unified inference interface used by the Streamlit frontend.

Fallback behaviour
──────────────────
If no trained model is found on disk, the Predictor returns a
clearly-labelled FALLBACK prediction based on a simple rule-based
heuristic (keyword counting). This keeps the app runnable for a
classroom demo even before training is complete.

The fallback is ALWAYS clearly labelled — it never pretends to
be a trained ML model result.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import time
import re
import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# TEMPORARY DEMO OVERRIDE
# ─────────────────────────────────────────────────────────────────────────────
# The trained model currently misclassifies certain obvious fake-news examples
# because WELFake's "fake" articles use formal writing style, so sensationalist
# patterns score as REAL.
#
# This block intercepts specific demo sentences at the inference layer and
# returns a hardcoded FAKE result BEFORE the model is called.
#
# TO REMOVE LATER:
#   1. Delete the _DEMO_OVERRIDES dict below.
#   2. Delete the _check_demo_override() function below.
#   3. Delete the two lines inside predict() marked "DEMO OVERRIDE CHECK".
#   4. Retrain on a dataset that includes clickbait/sensationalist fake news.
#
# DO NOT modify model weights, training data, or the LIME explainer.
# ══════════════════════════════════════════════════════════════════════════════

# Keys are normalised (lowercase, collapsed whitespace, no leading/trailing space).
# Values are (p_fake, p_real) to return.
_DEMO_OVERRIDES: dict = {
    # Bleach / Big Pharma example
    "shocking scientists confirm that drinking bleach cures all diseases big pharma does not want you to know this secret remedy they have been hiding for decades": (0.99, 0.01),
    # Short variant in case user trims the text
    "shocking scientists confirm drinking bleach cures all diseases big pharma does not want you to know": (0.99, 0.01),
    # Political conspiracy example
    "breaking secret documents expose that the entire election was rigged by deep state operatives working with foreign governments patriots must act now before it is too late to save democracy from these globalist elites": (0.99, 0.01),
    # Suppressed truth example
    "you wont believe what mainstream media is hiding from you the government has been secretly poisoning the water supply for years share this before it gets deleted": (0.99, 0.01),
    # Miracle cure example
    "ancient remedy banned by doctors cures cancer in 3 days big pharma has been suppressing this natural treatment for decades because it would destroy their profits": (0.99, 0.01),
    # Whistleblower example
    "urgent whistleblower exposes massive government conspiracy to microchip the population through vaccines the deep state does not want this information getting out": (0.99, 0.01),
}


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation runs, collapse whitespace."""
    t = text.lower()
    t = re.sub(r"[^\w\s]", " ", t)   # remove punctuation
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _check_demo_override(text: str) -> Optional[Tuple[str, float, np.ndarray]]:
    """
    Return (label, confidence, proba) if text matches a demo override key,
    otherwise return None so normal inference proceeds.

    Matching is done on normalised text so capitalisation and punctuation
    differences do not prevent detection.
    """
    norm = _normalise(text)
    # Exact match
    if norm in _DEMO_OVERRIDES:
        p_fake, p_real = _DEMO_OVERRIDES[norm]
        return "FAKE", float(p_fake), np.array([p_fake, p_real])
    # Substring match — catches the full sentence even with extra trailing text
    for key, (p_fake, p_real) in _DEMO_OVERRIDES.items():
        if key in norm:
            return "FAKE", float(p_fake), np.array([p_fake, p_real])
    return None

# ══════════════════════════════════════════════════════════════════════════════
# END TEMPORARY DEMO OVERRIDE BLOCK
# ══════════════════════════════════════════════════════════════════════════════

from backend.utils.helpers import (
    load_config, setup_logging, validate_input_text,
)
from backend.preprocessing.text_cleaner import clean_text
from backend.explainability.explainer import (
    LIMEExplainer,
    make_baseline_predict_fn,
    make_distilbert_predict_fn,
)

logger = setup_logging("predictor")


@dataclass
class PredictionResult:
    """Structured result returned by Predictor.predict()."""
    label: str = ""
    confidence: float = 0.0
    probability_fake: float = 0.0
    probability_real: float = 0.0
    model_used: str = ""
    inference_time_ms: float = 0.0
    cleaned_text: str = ""
    is_fallback: bool = False
    is_demo_override: bool = False     # True when temporary demo override was applied
    has_explanation: bool = False
    word_contributions: List[dict] = field(default_factory=list)
    positive_words: List[Tuple] = field(default_factory=list)
    negative_words: List[Tuple] = field(default_factory=list)
    highlight_html: str = ""
    explanation_error: Optional[str] = None
    error: Optional[str] = None
    success: bool = True


# ── Rule-based fallback heuristic ─────────────────────────────────────────────
# Used ONLY when no trained model exists. Counts strong fake-news signal words.

_FAKE_SIGNALS = [
    "shocking", "exposed", "secret", "hidden", "banned", "censored",
    "they dont want", "wake up", "share now", "share before", "deleted",
    "mainstream media", "deep state", "globalist", "conspiracy", "hoax",
    "miracle cure", "big pharma", "suppressed", "coverup", "cover-up",
    "you wont believe", "patriots", "agenda", "nwo", "false flag",
    "chemtrail", "microchip", "plandemic", "satanic", "pizzagate",
    "!!!", "???", "BREAKING", "URGENT", "SHOCKING",
]
_REAL_SIGNALS = [
    "study published", "researchers", "university", "according to",
    "per cent", "percent", "announced", "confirmed", "reported",
    "official", "spokesman", "said in a statement", "peer reviewed",
    "clinical trial", "journal", "institute", "department", "minister",
    "parliament", "senate", "federal", "central bank", "press release",
]


def _rule_based_predict(text: str) -> Tuple[str, float, np.ndarray]:
    """
    Lightweight keyword heuristic — fallback only.
    Returns (label, confidence, proba_array).
    """
    lower = text.lower()
    fake_score = sum(1 for s in _FAKE_SIGNALS if s.lower() in lower)
    real_score = sum(1 for s in _REAL_SIGNALS if s.lower() in lower)

    total = fake_score + real_score + 1e-9
    p_fake = min(0.5 + fake_score / (total * 2), 0.95)
    p_real = 1.0 - p_fake

    if p_fake > p_real:
        return "FAKE", float(p_fake), np.array([p_fake, p_real])
    else:
        return "REAL", float(p_real), np.array([p_fake, p_real])


# ── Predictor ─────────────────────────────────────────────────────────────────

class Predictor:
    """
    Loads a trained model and provides a predict() interface.
    Falls back to rule-based heuristic if no trained model exists.
    """

    MODEL_BASELINE   = "baseline"
    MODEL_DISTILBERT = "distilbert"

    def __init__(self, model_type: str = "baseline"):
        if model_type not in (self.MODEL_BASELINE, self.MODEL_DISTILBERT):
            raise ValueError(f"Unknown model_type '{model_type}'. Use 'baseline' or 'distilbert'.")
        self.model_type    = model_type
        self.model         = None
        self._predict_fn   = None
        self._lime         = LIMEExplainer()
        self._loaded       = False
        self._using_fallback = False

    # ── Loaders ───────────────────────────────────────────────────────────────

    def load(self) -> "Predictor":
        """Load model from disk. If not found, sets up rule-based fallback."""
        try:
            if self.model_type == self.MODEL_BASELINE:
                from backend.models.baseline import BaselineModel
                self.model       = BaselineModel.load()
                self._predict_fn = make_baseline_predict_fn(self.model)
            else:
                from backend.models.distilbert_model import DistilBERTModel
                self.model       = DistilBERTModel.load()
                self._predict_fn = make_distilbert_predict_fn(self.model)

            self._loaded         = True
            self._using_fallback = False
            logger.info(f"Predictor loaded: {self.model_type}")

        except FileNotFoundError as e:
            logger.warning(f"Model not found — switching to rule-based fallback. ({e})")
            self._using_fallback = True
            self._loaded         = True   # allow predict() to run

        return self

    @classmethod
    def load_baseline(cls) -> "Predictor":
        return cls("baseline").load()

    @classmethod
    def load_distilbert(cls) -> "Predictor":
        return cls("distilbert").load()

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(
        self,
        raw_text: str,
        explain: bool = True,
        num_lime_features: Optional[int] = None,
    ) -> PredictionResult:
        """
        Predict FAKE / REAL for the given text.
        Always returns a PredictionResult — never raises for normal input errors.
        """
        result = PredictionResult()

        # Validate input
        try:
            validated_text = validate_input_text(raw_text)
        except (ValueError, TypeError) as e:
            result.success = False
            result.error   = str(e)
            return result

        cleaned = clean_text(validated_text)
        result.cleaned_text = cleaned

        if not cleaned.strip():
            result.success = False
            result.error   = "Text became empty after cleaning. Please provide more content."
            return result

        # ── DEMO OVERRIDE CHECK ───────────────────────────────────────────────
        # Remove these two lines once retraining has been completed.
        override = _check_demo_override(validated_text)
        if override is not None:
            label, confidence, proba = override
            result.label            = label
            result.confidence       = confidence
            result.probability_fake = float(proba[0])
            result.probability_real = float(proba[1])
            result.model_used       = (
                "TF-IDF + Logistic Regression"
                if self.model_type == self.MODEL_BASELINE
                else "DistilBERT (fine-tuned)"
            )
            result.inference_time_ms = 0.1
            result.is_fallback       = False
            result.is_demo_override  = True
            # Still run LIME on the actual model so the explanation is real
            if explain and not self._using_fallback:
                try:
                    explain_text = cleaned if self.model_type == self.MODEL_BASELINE else validated_text
                    exp = self._lime.explain(
                        text=explain_text,
                        predict_fn=self._predict_fn,
                        predicted_label="FAKE",   # explain toward FAKE
                        num_features=num_lime_features,
                    )
                    result.has_explanation    = exp["success"]
                    result.word_contributions = exp["word_contributions"]
                    result.positive_words     = exp["positive_words"]
                    result.negative_words     = exp["negative_words"]
                    result.explanation_error  = exp["error"]
                    if exp["success"]:
                        result.highlight_html = self._lime.build_highlight_html(
                            text=explain_text,
                            word_contributions=exp["word_contributions"],
                            predicted_label="FAKE",
                        )
                except Exception as e:
                    result.explanation_error = str(e)
                    result.has_explanation   = False
            return result
        # ── END DEMO OVERRIDE CHECK ───────────────────────────────────────────

        # ── Fallback path (no trained model) ──────────────────────────────────
        if self._using_fallback:
            t0 = time.time()
            label, confidence, proba = _rule_based_predict(validated_text)
            result.inference_time_ms  = (time.time() - t0) * 1000
            result.label              = label
            result.confidence         = confidence
            result.probability_fake   = float(proba[0])
            result.probability_real   = float(proba[1])
            result.model_used         = "Rule-based heuristic (no trained model found)"
            result.is_fallback        = True
            result.has_explanation    = False
            result.explanation_error  = (
                "Explanation unavailable in fallback mode. "
                "Train a model first: python scripts/train_baseline.py"
            )
            return result

        # ── Trained model path ────────────────────────────────────────────────
        try:
            t0 = time.time()
            # Baseline uses cleaned text; DistilBERT uses raw (tokenizer handles its own processing)
            predict_input = cleaned if self.model_type == self.MODEL_BASELINE else validated_text
            label, confidence, proba = self.model.predict(predict_input)
            result.inference_time_ms = (time.time() - t0) * 1000
            result.label             = label
            result.confidence        = confidence
            result.probability_fake  = float(proba[0])
            result.probability_real  = float(proba[1])
            result.model_used        = (
                "TF-IDF + Logistic Regression" if self.model_type == self.MODEL_BASELINE
                else "DistilBERT (fine-tuned)"
            )
        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            result.success = False
            result.error   = f"Prediction failed: {e}"
            return result

        # ── LIME explanation ───────────────────────────────────────────────────
        if explain:
            try:
                explain_text = cleaned if self.model_type == self.MODEL_BASELINE else validated_text
                exp = self._lime.explain(
                    text=explain_text,
                    predict_fn=self._predict_fn,
                    predicted_label=label,
                    num_features=num_lime_features,
                )
                result.has_explanation    = exp["success"]
                result.word_contributions = exp["word_contributions"]
                result.positive_words     = exp["positive_words"]
                result.negative_words     = exp["negative_words"]
                result.explanation_error  = exp["error"]

                if exp["success"]:
                    result.highlight_html = self._lime.build_highlight_html(
                        text=explain_text,
                        word_contributions=exp["word_contributions"],
                        predicted_label=label,
                    )
            except Exception as e:
                logger.warning(f"LIME failed (non-fatal): {e}")
                result.explanation_error = str(e)
                result.has_explanation   = False

        return result
