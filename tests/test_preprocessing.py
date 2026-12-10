"""
tests/test_preprocessing.py
Tests for the text cleaning pipeline.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from backend.preprocessing.text_cleaner import TextCleaner, clean_text


class TestTextCleaner:

    def setup_method(self):
        self.cleaner = TextCleaner(
            lowercase=True,
            remove_urls=True,
            remove_html=True,
            remove_punctuation=True,
            remove_numbers=False,
            remove_stopwords=True,
            min_token_length=2,
        )

    def test_lowercase(self):
        result = self.cleaner.clean("Hello WORLD Fake NEWS")
        assert result == result.lower()

    def test_removes_url(self):
        result = self.cleaner.clean("Visit https://example.com for more")
        assert "http" not in result
        assert "example" not in result

    def test_removes_html(self):
        result = self.cleaner.clean("<b>Breaking</b> <p>news</p>")
        assert "<b>" not in result
        assert "breaking" in result

    def test_removes_punctuation(self):
        result = self.cleaner.clean("Hello, world!!! This is... a test.")
        assert "," not in result
        assert "!" not in result

    def test_removes_stopwords(self):
        result = self.cleaner.clean("this is a very important article about the government")
        for stop in ["this", "is", "a", "the"]:
            assert stop not in result.split()

    def test_min_token_length(self):
        cleaner = TextCleaner(lowercase=True, remove_stopwords=False,
                              remove_punctuation=True, min_token_length=3)
        result  = cleaner.clean("a is be on go running fast")
        assert all(len(t) >= 3 for t in result.split())

    def test_empty_string(self):
        assert self.cleaner.clean("") == ""

    def test_non_string_returns_empty(self):
        assert self.cleaner.clean(123) == ""  # type: ignore

    def test_whitespace_only(self):
        assert self.cleaner.clean("   \n\t  ") == ""

    def test_normal_text_preserves_content(self):
        result = self.cleaner.clean("scientists discover new cancer treatment hospital study")
        assert len(result.strip()) > 0

    def test_batch_cleaning_length(self):
        texts   = ["First text https://url.com", "<b>Second</b> text", ""]
        results = self.cleaner.clean_batch(texts)
        assert len(results) == 3
        assert isinstance(results[0], str)
        assert results[2] == ""

    def test_deterministic(self):
        text = "Breaking news: Government announces new healthcare policy"
        assert self.cleaner.clean(text) == self.cleaner.clean(text)


class TestCleanTextFunction:
    def test_returns_string(self):
        assert isinstance(clean_text("Hello world"), str)

    def test_empty(self):
        assert isinstance(clean_text(""), str)
