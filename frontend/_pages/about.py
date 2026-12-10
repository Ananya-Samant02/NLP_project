"""
frontend/pages/about.py
About page — project info, disclaimer, limitations.
"""

import streamlit as st


def render_about_page():
    st.title("📖 About This Project")

    st.markdown(
        """<div style='background:#fff3cd;border:1px solid #f0c040;
        border-left:5px solid #f39c12;padding:16px 20px;border-radius:8px;margin-bottom:24px;'>
        <strong>⚠️ Important Disclaimer</strong><br><br>
        This system <strong>predicts whether text resembles examples of fake or real news
        found in its training data</strong>. It does <strong>not</strong> independently
        verify facts, check sources, or guarantee that any news story is true or false.<br><br>
        A "REAL" prediction does not confirm a story is accurate.<br>
        A "FAKE" prediction does not prove a story is false.<br><br>
        Always verify news through authoritative sources and critical thinking.
        </div>""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            ### Project
            **Explainable Fake News / Misinformation Detection System**

            **Institution:** NorthCap University
            **Programme:** B.Tech (AI-ML / CSE)
            **Semester:** 7
            **Course:** Natural Language Processing

            ### Objective
            - Classify news text as FAKE or REAL
            - Explain predictions using LIME
            - Compare traditional ML vs transformer NLP
            """
        )
    with col2:
        st.markdown(
            """
            ### Technology Stack

            | Layer | Technology |
            |---|---|
            | Language | Python 3.12 |
            | Baseline | TF-IDF + Logistic Regression |
            | Advanced | DistilBERT (HuggingFace) |
            | Explainability | LIME |
            | Frontend | Streamlit |
            | Deep learning | PyTorch |
            | Dataset | WELFake (CC BY 4.0) |
            """
        )

    st.markdown("---")
    st.subheader("Known Limitations")
    st.markdown(
        """
        1. **Domain shift.** Trained on English political/world news ~pre-2018. May perform poorly on other domains.
        2. **Source signal leakage.** The model partially learns source names (Reuters = real, Breitbart = fake) rather than pure writing style.
        3. **Short text limitations.** Very short inputs may not carry enough signal for a reliable prediction.
        4. **English only.**
        5. **Context blind.** The model sees only text — no images, URLs, or publication metadata.
        6. **LIME is approximate.** Local explanations may not reflect global model reasoning.
        7. **Recency.** No knowledge of events or misinformation patterns after training data cutoff.
        """
    )

    st.markdown("---")
    st.subheader("Future Improvements")
    st.markdown(
        """
        - Add source/URL credibility scoring
        - Multi-lingual support
        - Integration with live fact-checking APIs
        - Ensemble both models for higher accuracy
        - Attention visualisation for DistilBERT
        - Train on more recent and diverse datasets
        """
    )
