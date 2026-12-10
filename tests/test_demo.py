"""
tests/test_demo.py
─────────────────────────────────────────────────────────────
Tests for the classroom demo examples.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pytest
from pathlib import Path
from backend.utils.helpers import resolve_path


class TestDemoCases:

    @pytest.fixture
    def demo_cases(self):
        path = resolve_path("demo_examples/demo_cases.json")
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data["examples"]

    def test_demo_file_exists(self):
        path = resolve_path("demo_examples/demo_cases.json")
        assert path.exists(), "demo_cases.json not found"

    def test_demo_cases_not_empty(self, demo_cases):
        assert len(demo_cases) > 0

    def test_all_cases_have_required_fields(self, demo_cases):
        required = {"id", "title", "text", "expected_label"}
        for case in demo_cases:
            missing = required - set(case.keys())
            assert not missing, f"Case {case.get('id')} missing fields: {missing}"

    def test_all_expected_labels_valid(self, demo_cases):
        valid_labels = {"FAKE", "REAL"}
        for case in demo_cases:
            assert case["expected_label"] in valid_labels, (
                f"Case {case['id']} has invalid expected_label: {case['expected_label']}"
            )

    def test_all_texts_non_empty(self, demo_cases):
        for case in demo_cases:
            assert case["text"].strip() != "", f"Case {case['id']} has empty text"

    def test_all_ids_unique(self, demo_cases):
        ids = [case["id"] for case in demo_cases]
        assert len(ids) == len(set(ids)), "Duplicate demo case IDs found"

    def test_has_both_fake_and_real_examples(self, demo_cases):
        labels = {case["expected_label"] for case in demo_cases}
        assert "FAKE" in labels, "No FAKE examples in demo cases"
        assert "REAL" in labels, "No REAL examples in demo cases"

    def test_no_empty_titles(self, demo_cases):
        for case in demo_cases:
            assert case.get("title", "").strip() != "", (
                f"Case {case['id']} has empty title"
            )
