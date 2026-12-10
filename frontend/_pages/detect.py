"""
frontend/pages/detect.py
Main detection page — text input → prediction + LIME explanation.
"""

import streamlit as st
from frontend.components.prediction_card import render_prediction_card
from frontend.components.explanation_view import render_explanation

_EXAMPLES = [
    (
        "Real — policy announcement",
        "The government announced a new infrastructure spending plan worth $2 billion, "
        "aiming to repair roads and bridges in rural areas. The policy was confirmed by "
        "the Ministry of Transport in an official press release.",
    ),
    (
        "Fake — health misinformation",
        "SHOCKING: Scientists CONFIRM that drinking bleach cures all diseases! "
        "Big Pharma does NOT want you to know this secret remedy they have been "
        "hiding for decades!!!",
    ),
    (
        "Real — scientific research",
        "Researchers at Johns Hopkins University published a peer-reviewed study in "
        "Nature Medicine showing a new vaccine candidate reduced infection rates by "
        "78% in clinical trials involving 5,000 participants.",
    ),
    (
        "Fake — political conspiracy",
        "BREAKING: Secret documents EXPOSE that the entire election was rigged by "
        "deep state operatives working with foreign governments. Patriots must ACT NOW "
        "before it is too late to save democracy from these globalist elites!!!",
    ),
]


def render_detect_page(predictor, load_error, model_key):
    st.title("🔍 Fake News Detection")
    st.markdown(
        "Enter a news **headline** or short **article** and click **Analyze** "
        "to get a prediction and word-level explanation."
    )

    if load_error:
        st.error(
            f"**Model failed to load:** {load_error}\n\n"
            "**Fix:** run the training script:\n"
            "```bash\npython scripts/train_baseline.py\n```"
        )
        return

    prefill = st.session_state.pop("prefill_text", "")

    with st.form("detection_form"):
        input_text = st.text_area(
            "News text",
            value=prefill,
            height=160,
            placeholder=(
                "Paste a headline or article here…\n\n"
                "Example: Researchers at MIT published a study showing…"
            ),
            help="Max 5,000 characters.",
            label_visibility="collapsed",
        )
        col_btn, col_explain = st.columns([2, 2])
        with col_btn:
            submitted = st.form_submit_button(
                "🔍 Analyze", type="primary", use_container_width=True
            )
        with col_explain:
            show_explanation = st.checkbox("Show LIME explanation", value=True)

    if submitted:
        if not input_text or not input_text.strip():
            st.warning("Please enter some text before clicking Analyze.")
            return
        with st.spinner("Analyzing…"):
            result = predictor.predict(raw_text=input_text, explain=show_explanation)
        render_prediction_card(result)
        if show_explanation and result.success:
            render_explanation(result)

    st.markdown("---")
    with st.expander("💡 Quick example inputs"):
        for title, text in _EXAMPLES:
            if st.button(f"Use: {title}", key=f"ex_{title}"):
                st.session_state["prefill_text"] = text
                st.rerun()
