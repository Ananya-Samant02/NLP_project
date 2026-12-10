"""
frontend/pages/demo.py
Classroom Demo Mode — predefined examples run through the live trained model.
"""

import json
import streamlit as st
from backend.utils.helpers import resolve_path
from frontend.components.prediction_card import render_prediction_card
from frontend.components.explanation_view import render_explanation


def _load_cases():
    path = resolve_path("demo_examples/demo_cases.json")
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh).get("examples", [])


def render_demo_page(predictor, load_error, model_key):
    st.title("🎓 Classroom Demo Mode")
    st.markdown(
        """<div style='background:#fff3cd;border:1px solid #f0c040;
        border-left:5px solid #f39c12;padding:14px 18px;border-radius:8px;margin-bottom:20px;'>
        <strong>📢 Demo Mode Active</strong><br>
        Predefined examples for classroom presentation.
        Each runs through the <em>actual trained ML model</em> — predictions are live, never hardcoded.
        The <em>Expected</em> label shows what the example was designed to demonstrate.
        </div>""",
        unsafe_allow_html=True,
    )

    if load_error:
        st.error(f"**Model not available:** {load_error}\n\nRun `python scripts/train_baseline.py` first.")
        return

    cases = _load_cases()
    if not cases:
        st.error("Demo file not found: `demo_examples/demo_cases.json`")
        return

    titles = [f"Example {c['id']}: {c['title']}" for c in cases]
    sel    = st.selectbox("Select a demonstration example:", titles, key="demo_sel")
    case   = cases[titles.index(sel)]

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"**Category:** {case.get('category','').capitalize()}")
    with m2:
        exp  = case.get("expected_label", "?")
        bc   = "#cc0000" if exp == "FAKE" else "#008844"
        st.markdown(
            f"**Expected:** <span style='background:{bc};color:white;"
            f"padding:2px 8px;border-radius:4px;font-weight:bold;'>{exp}</span>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(f"**Confidence range:** {case.get('expected_confidence_range','N/A')}")

    st.markdown("**Demo text:**")
    st.markdown(
        f"""<div style='background:#f8f9fa;border:1px solid #dee2e6;
        padding:14px 18px;border-radius:8px;font-size:15px;line-height:1.7;'>
        {case['text']}</div>""",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("▶️ Run Model on This Example", type="primary", key="demo_run"):
        with st.spinner("Running model…"):
            result = predictor.predict(raw_text=case["text"], explain=True)

        if result.success:
            agrees = result.label == exp
            if agrees:
                st.success(f"✅ Model agrees: **{result.label}** matches expected **{exp}**.")
            else:
                st.warning(
                    f"⚠️ Model predicted **{result.label}** but expected is **{exp}**. "
                    "This demonstrates a model limitation — a useful teaching point!"
                )

        render_prediction_card(result, is_demo=True)
        render_explanation(result)

        note = case.get("explanation_note", "")
        if note:
            st.markdown("---")
            st.markdown("**📝 Teaching note:**")
            st.info(note)

    st.markdown("---")
    st.caption(
        "⚠️ Demo Mode uses the same trained model as the Detect page. "
        "Results are genuine model outputs. The 'Expected' label is a guideline for demonstration only."
    )
