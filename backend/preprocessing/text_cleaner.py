"""
backend/preprocessing/text_cleaner.py
─────────────────────────────────────────────────────────────
Text preprocessing pipeline for the fake-news detection system.

Design principles
─────────────────
1. Same TextCleaner at training AND inference — no fit step, no leakage.
2. All cleaning steps individually toggleable via config.
3. Deterministic: same input → same output.

IMPORTANT — fake-news signal preservation
──────────────────────────────────────────
Fake news articles contain strong lexical signals that must survive
preprocessing so the TF-IDF model can learn from them:

  - Exclamation marks (!!!) → converted to token "exclam"
  - ALL-CAPS words           → prefixed with "caps_" before lowercasing
  - Question marks (??)      → converted to token "questmark"

These synthetic tokens let the TF-IDF vectorizer treat
"SHOCKING!!!" differently from "shocking" — which is exactly the
distinction we want the model to learn.

Steps (in order)
────────────────
1.  Inject caps_ prefix for ALL-CAPS words
2.  Inject exclam / questmark tokens
3.  Lowercase
4.  Remove HTML tags
5.  Remove URLs
6.  Normalise whitespace
7.  Remove digits (optional)
8.  Remove remaining punctuation
9.  Tokenise
10. Remove stopwords (optional)
11. Apply minimum token length filter
12. Rejoin
"""

import re
from typing import List, Optional

from backend.utils.helpers import load_config, setup_logging

logger = setup_logging("preprocessing")

# ── Lazy NLTK initialisation ──────────────────────────────────────────────────
_stopwords_set: Optional[set] = None


def _get_stopwords() -> set:
    global _stopwords_set
    if _stopwords_set is None:
        try:
            from nltk.corpus import stopwords
            _stopwords_set = set(stopwords.words("english"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            _stopwords_set = set(stopwords.words("english"))
    return _stopwords_set


# ── Compiled regex patterns ───────────────────────────────────────────────────
_RE_URL        = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_HTML       = re.compile(r"<[^>]+>")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_PUNCT      = re.compile(r"[^\w\s]")
_RE_DIGITS     = re.compile(r"\d+")
# Match a word that is ALL CAPS (3+ chars, may include digits/hyphens)
_RE_CAPS_WORD  = re.compile(r"\b([A-Z]{3,})\b")
# Runs of exclamation / question marks
_RE_EXCLAM     = re.compile(r"!+")
_RE_QUEST      = re.compile(r"\?+")


class TextCleaner:
    """
    Stateless text cleaning pipeline.
    Parameters loaded from config.yaml by default; can be overridden.
    """

    def __init__(
        self,
        lowercase: Optional[bool] = None,
        remove_urls: Optional[bool] = None,
        remove_html: Optional[bool] = None,
        remove_punctuation: Optional[bool] = None,
        remove_numbers: Optional[bool] = None,
        remove_stopwords: Optional[bool] = None,
        min_token_length: Optional[int] = None,
        max_text_length: Optional[int] = None,
        preserve_caps_signals: Optional[bool] = None,
    ):
        cfg = load_config().get("preprocessing", {})

        self.lowercase            = lowercase            if lowercase            is not None else cfg.get("lowercase", True)
        self.remove_urls          = remove_urls          if remove_urls          is not None else cfg.get("remove_urls", True)
        self.remove_html          = remove_html          if remove_html          is not None else cfg.get("remove_html", True)
        self.remove_punctuation   = remove_punctuation   if remove_punctuation   is not None else cfg.get("remove_punctuation", True)
        self.remove_numbers       = remove_numbers       if remove_numbers       is not None else cfg.get("remove_numbers", False)
        self.remove_stopwords     = remove_stopwords     if remove_stopwords     is not None else cfg.get("remove_stopwords", True)
        self.min_token_length     = min_token_length     if min_token_length     is not None else cfg.get("min_token_length", 2)
        self.max_text_length      = max_text_length      if max_text_length      is not None else cfg.get("max_text_length", 512)
        # Preserve ALL-CAPS and !!! signals — True by default
        self.preserve_caps_signals = preserve_caps_signals if preserve_caps_signals is not None else cfg.get("preserve_caps_signals", True)

    # ── Public API ────────────────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """Apply the full cleaning pipeline. Returns cleaned string."""
        if not isinstance(text, str) or not text.strip():
            return ""

        # Truncate very long texts (chars, not tokens)
        text = text[: self.max_text_length * 6]

        # ── Step 1: Inject fake-news signal tokens BEFORE lowercasing ─────────
        if self.preserve_caps_signals:
            # Replace ALL-CAPS words with caps_WORD so TF-IDF sees them differently
            text = _RE_CAPS_WORD.sub(lambda m: f"caps_{m.group(1)} {m.group(1)}", text)
            # Replace !!! → " exclam " and ??? → " questmark "
            text = _RE_EXCLAM.sub(" exclam ", text)
            text = _RE_QUEST.sub(" questmark ", text)

        # ── Step 2: Standard cleaning ─────────────────────────────────────────
        if self.lowercase:
            text = text.lower()

        if self.remove_html:
            text = _RE_HTML.sub(" ", text)

        if self.remove_urls:
            text = _RE_URL.sub(" ", text)

        text = _RE_WHITESPACE.sub(" ", text).strip()

        if self.remove_numbers:
            text = _RE_DIGITS.sub(" ", text)

        if self.remove_punctuation:
            text = _RE_PUNCT.sub(" ", text)

        # ── Step 3: Token filtering ───────────────────────────────────────────
        tokens = text.split()

        if self.remove_stopwords:
            stops  = _get_stopwords()
            # Keep synthetic signal tokens even if they look like stopwords
            tokens = [t for t in tokens if t not in stops or t.startswith("caps_") or t in ("exclam", "questmark")]

        if self.min_token_length > 0:
            # Allow short signal tokens through
            tokens = [t for t in tokens if len(t) >= self.min_token_length or t in ("exclam", "questmark")]

        return " ".join(tokens)

    def clean_batch(self, texts: List[str]) -> List[str]:
        """Apply clean() to a list of texts."""
        return [self.clean(t) for t in texts]

    def __repr__(self) -> str:
        return (
            f"TextCleaner(lowercase={self.lowercase}, "
            f"remove_stopwords={self.remove_stopwords}, "
            f"preserve_caps_signals={self.preserve_caps_signals})"
        )


# ── Module-level convenience function ────────────────────────────────────────
_default_cleaner: Optional[TextCleaner] = None


def clean_text(text: str) -> str:
    """Clean a single text using the default config-driven TextCleaner."""
    global _default_cleaner
    if _default_cleaner is None:
        _default_cleaner = TextCleaner()
    return _default_cleaner.clean(text)
