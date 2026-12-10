"""
backend/explainability/explainer.py
─────────────────────────────────────────────────────────────
LIME-based explainability for both baseline and DistilBERT models.

What LIME does
──────────────
1. Takes the original text.
2. Creates N perturbed versions by randomly masking words.
3. Runs every version through the model to get probabilities.
4. Fits a local linear model on those (perturbed_text → prob) pairs.
5. The linear coefficients are the word importance scores.

This is model-agnostic: the same explainer works for TF-IDF+LR
and DistilBERT because both expose a predict_fn(List[str]) → ndarray.

Fallback
────────
If LIME fails (import error, timeout, any exception), the explainer
returns a graceful error dict so the UI can still show the prediction.
"""

from typing import List, Callable, Optional
import numpy as np

from backend.utils.helpers import load_config, setup_logging

logger = setup_logging("explainability")

LABEL_NAMES = ["FAKE", "REAL"]


class LIMEExplainer:
    """
    Wraps lime.lime_text.LimeTextExplainer for text classification.
    One instance can be reused across multiple predict calls.
    """

    def __init__(self):
        cfg = load_config().get("explainability", {})
        self.num_features = cfg.get("lime_num_features", 10)
        self.num_samples  = cfg.get("lime_num_samples", 500)
        self._explainer   = None          # lazy init

    # ── Lazy initialisation ───────────────────────────────────────────────────

    def _get_explainer(self):
        if self._explainer is None:
            from lime.lime_text import LimeTextExplainer  # type: ignore
            self._explainer = LimeTextExplainer(
                class_names=LABEL_NAMES,
                random_state=load_config()["project"]["seed"],
            )
        return self._explainer

    # ── Main explain method ───────────────────────────────────────────────────

    def explain(
        self,
        text: str,
        predict_fn: Callable,
        predicted_label: str,
        num_features: Optional[int] = None,
        num_samples: Optional[int] = None,
    ) -> dict:
        """
        Generate a LIME explanation for one text.

        Parameters
        ──────────
        text            : text to explain (cleaned for baseline, raw for DistilBERT)
        predict_fn      : function(List[str]) → np.ndarray shape (N, 2)
                          columns: [P(FAKE), P(REAL)]
        predicted_label : "FAKE" or "REAL"
        num_features    : override config default
        num_samples     : override config default (fewer = faster but noisier)

        Returns
        ───────
        dict:
          success           : bool
          word_contributions: list of {word, score, direction, abs_score}
          positive_words    : [(word, score), ...] toward predicted label
          negative_words    : [(word, score), ...] away from predicted label
          label_explained   : str
          error             : str or None
        """
        num_features = num_features or self.num_features
        num_samples  = num_samples  or self.num_samples

        if predicted_label not in LABEL_NAMES:
            return self._error_result(predicted_label, f"Unknown label: {predicted_label}")

        label_idx = LABEL_NAMES.index(predicted_label)

        try:
            exp = self._get_explainer().explain_instance(
                text,
                predict_fn,
                num_features=num_features,
                num_samples=num_samples,
                labels=[label_idx],
            )

            word_scores = exp.as_list(label=label_idx)
            # word_scores: list of (word, score)
            # positive score → toward predicted_label
            # negative score → away from predicted_label

            contributions = []
            positive_words = []
            negative_words = []

            for word, score in word_scores:
                score_f = float(score)
                abs_s   = abs(score_f)
                direction = "toward_predicted" if score_f > 0 else "against_predicted"
                contributions.append({
                    "word": word,
                    "score": round(score_f, 4),
                    "direction": direction,
                    "abs_score": round(abs_s, 4),
                })
                if score_f > 0:
                    positive_words.append((word, round(score_f, 4)))
                else:
                    negative_words.append((word, round(score_f, 4)))

            # Sort by absolute contribution strength
            contributions.sort(key=lambda x: x["abs_score"], reverse=True)

            return {
                "success": True,
                "word_contributions": contributions,
                "positive_words": positive_words,
                "negative_words": negative_words,
                "label_explained": predicted_label,
                "num_features": num_features,
                "error": None,
            }

        except Exception as e:
            logger.error(f"LIME explanation failed: {e}", exc_info=True)
            return self._error_result(predicted_label, str(e))

    # ── HTML highlighting ─────────────────────────────────────────────────────

    def build_highlight_html(
        self,
        text: str,
        word_contributions: list,
        predicted_label: str,
    ) -> str:
        """
        Return an HTML string with words colour-highlighted by contribution.

        Colour scheme (independent of predicted_label):
          Positive score (toward FAKE) → red tint
          Positive score (toward REAL) → green tint
          Negative score               → opposite colour

        In practice this means:
          If predicted=FAKE: words pushing toward FAKE → red, others → green
          If predicted=REAL: words pushing toward REAL → green, others → red
        """
        if not word_contributions:
            return f"<p>{text}</p>"

        word_map = {item["word"].lower(): item["score"] for item in word_contributions}
        max_abs  = max(abs(v) for v in word_map.values()) or 1.0

        parts = []
        for token in text.split():
            clean = token.lower().strip(".,!?;:'\"()")
            score = word_map.get(clean)

            if score is not None:
                alpha    = round(min(abs(score) / max_abs * 0.65, 0.7), 2)
                if predicted_label == "FAKE":
                    color = f"rgba(220,50,50,{alpha})" if score > 0 else f"rgba(50,180,50,{alpha})"
                else:
                    color = f"rgba(50,180,50,{alpha})" if score > 0 else f"rgba(220,50,50,{alpha})"

                parts.append(
                    f'<span style="background:{color};padding:2px 3px;'
                    f'border-radius:3px;" title="score:{score:+.4f}">{token}</span>'
                )
            else:
                parts.append(token)

        return "<p style='line-height:2;'>" + " ".join(parts) + "</p>"

    # ── Helper ────────────────────────────────────────────────────────────────

    @staticmethod
    def _error_result(label: str, error: str) -> dict:
        return {
            "success": False,
            "word_contributions": [],
            "positive_words": [],
            "negative_words": [],
            "label_explained": label,
            "num_features": 0,
            "error": error,
        }


# ── predict_fn factories ──────────────────────────────────────────────────────

def make_baseline_predict_fn(model):
    """
    Returns a LIME-compatible predict function for the TF-IDF+LR model.
    Input:  List[str]  (already cleaned text)
    Output: np.ndarray shape (N, 2)  → [P(FAKE), P(REAL)]
    """
    def predict_fn(texts: List[str]) -> np.ndarray:
        return model.predict_proba(texts)
    return predict_fn


def make_distilbert_predict_fn(model):
    """
    Returns a LIME-compatible predict function for DistilBERT.
    Input:  List[str]  (raw text — tokenizer handles preprocessing)
    Output: np.ndarray shape (N, 2)  → [P(FAKE), P(REAL)]

    Uses small internal batches (8) because LIME sends many short
    perturbed texts and we don't want to OOM on CPU.
    """
    import torch

    def predict_fn(texts: List[str]) -> np.ndarray:
        model.model.eval()
        results = []
        batch_size = 8
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            with torch.no_grad():
                inputs = model.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=model.max_length,
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                out    = model.model(**inputs)
                proba  = torch.softmax(out.logits, dim=-1).cpu().numpy()
                results.append(proba)
        return np.vstack(results)

    return predict_fn
