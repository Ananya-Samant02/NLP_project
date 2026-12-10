"""
frontend/app.py
─────────────────────────────────────────────────────────────
Main Streamlit application entry point.

Run from the project root (venv activated):
    streamlit run frontend/app.py
"""

import sys
import os

# ── Path fix — must happen before ANY project import ─────────────────────────
# __file__ is  .../NlpProject/frontend/app.py
# project root is one level up from frontend/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# ── Page config — must be first Streamlit call ───────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Page imports — after path fix ─────────────────────────────────────────────
# Use direct module imports (not package-relative) so they work
# whether Streamlit resolves __file__ from frontend/ or project root.
import importlib, types

def _load_page(rel_path: str):
    """Import a page module by its file path relative to project root."""
    abs_path = os.path.join(_PROJECT_ROOT, rel_path)
    spec     = importlib.util.spec_from_file_location(rel_path, abs_path)
    mod      = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_detect_mod   = _load_page("frontend/_pages/detect.py")
_demo_mod     = _load_page("frontend/_pages/demo.py")
_eval_mod     = _load_page("frontend/_pages/evaluation.py")
_info_mod     = _load_page("frontend/_pages/model_info.py")
_about_mod    = _load_page("frontend/_pages/about.py")

render_detect_page    = _detect_mod.render_detect_page
render_demo_page      = _demo_mod.render_demo_page
render_evaluation_page= _eval_mod.render_evaluation_page
render_model_info_page= _info_mod.render_model_info_page
render_about_page     = _about_mod.render_about_page


# ── Cached model loaders ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading baseline model…")
def _load_baseline():
    from backend.inference.predictor import Predictor
    try:
        return Predictor.load_baseline(), None
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner="Loading DistilBERT model…")
def _load_distilbert():
    from backend.inference.predictor import Predictor
    try:
        return Predictor.load_distilbert(), None
    except Exception as e:
        return None, str(e)


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown(
            "<h2 style='color:#1f77b4;margin:0;'>🔍 FakeNews<br>Detect</h2>"
            "<p style='color:#888;font-size:12px;margin:4px 0 16px;'>"
            "NorthCap University · Sem 7 NLP</p>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        pages = {
            "🔍 Detect":     "detect",
            "🎓 Demo Mode":  "demo",
            "📊 Evaluation": "evaluation",
            "ℹ️ Model Info": "model_info",
            "📖 About":      "about",
        }
        label = st.radio("Navigate", list(pages.keys()), label_visibility="collapsed")

        st.markdown("---")
        st.markdown("**Active model**")
        model_choice = st.selectbox(
            "model",
            ["TF-IDF + Logistic Regression", "DistilBERT (fine-tuned)"],
            key="model_choice",
            label_visibility="collapsed",
            help="TF-IDF+LR is instant. DistilBERT takes a few seconds per prediction on CPU.",
        )

        st.markdown("---")
        st.caption("⚠️ Predicts text patterns — does not verify facts.")

    return pages[label], model_choice


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    page, model_choice = sidebar()

    if "DistilBERT" in model_choice:
        predictor, load_error = _load_distilbert()
        model_key = "distilbert"
    else:
        predictor, load_error = _load_baseline()
        model_key = "baseline"

    if page == "detect":
        render_detect_page(predictor, load_error, model_key)
    elif page == "demo":
        render_demo_page(predictor, load_error, model_key)
    elif page == "evaluation":
        render_evaluation_page()
    elif page == "model_info":
        render_model_info_page()
    elif page == "about":
        render_about_page()


if __name__ == "__main__":
    main()
