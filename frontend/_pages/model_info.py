"""
frontend/pages/model_info.py
Educational explanations of all models and techniques — viva-ready.
"""

import streamlit as st


def render_model_info_page():
    st.title("ℹ️ Model Information")
    st.markdown(
        "Explanations of every technique used in this project — "
        "useful for understanding the system and preparing for a viva."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📚 TF-IDF + LR",
        "🤖 DistilBERT",
        "🔬 LIME Explainability",
        "📋 Dataset",
    ])

    with tab1:
        st.subheader("TF-IDF + Logistic Regression (Baseline)")
        st.markdown("### What is TF-IDF?")
        st.markdown(
            """
            **TF-IDF (Term Frequency–Inverse Document Frequency)** converts text into
            numerical vectors by measuring how important each word is.

            - **TF:** How often a word appears in this document.
            - **IDF:** How rare the word is across all documents. Common words like "the" get low IDF; rare meaningful words get high IDF.
            - **TF-IDF = TF × IDF:** High score = word appears often here but rarely elsewhere.

            We use **unigrams and bigrams** (single words and two-word phrases) with up to **50,000 features**.
            """
        )
        st.markdown("### Why Logistic Regression?")
        st.markdown(
            """
            After TF-IDF vectorization we apply **Logistic Regression** because:

            - Trains in seconds even on large datasets.
            - Directly interpretable — coefficients show which words push toward FAKE or REAL.
            - Works surprisingly well on high-dimensional sparse text.
            - Outputs calibrated probabilities via the sigmoid function.
            """
        )
        st.markdown("### Pipeline")
        st.code(
            "Text → caps/exclam signal injection → lowercase → remove URLs/HTML\n"
            "     → remove stopwords → TF-IDF vectorize (train set only)\n"
            "     → Logistic Regression → P(FAKE), P(REAL)",
            language=None,
        )
        st.info(
            "**Data leakage prevention:** TF-IDF is `fit_transform`-ed on the **training set only** "
            "and `transform`-ed on validation/test sets. The test set is evaluated exactly once, "
            "after all training decisions are finalised."
        )

    with tab2:
        st.subheader("DistilBERT (Advanced Transformer Model)")
        st.markdown("### What is a Transformer?")
        st.markdown(
            """
            A **Transformer** processes text using **self-attention** — every word attends to
            every other word simultaneously, capturing long-range context.

            Unlike TF-IDF which treats each word independently, a Transformer understands that
            "not good" means something different from "good".
            """
        )
        st.markdown("### What is BERT?")
        st.markdown(
            """
            **BERT** (Bidirectional Encoder Representations from Transformers) is pre-trained on
            Wikipedia and Books using:
            - **Masked Language Modelling:** Predict randomly masked words.
            - **Next Sentence Prediction:** Predict which sentence follows.

            This gives BERT deep language understanding transferable to downstream tasks.
            """
        )
        st.markdown("### What is DistilBERT?")
        st.markdown(
            """
            **DistilBERT** is a compressed version of BERT:

            | | BERT-base | DistilBERT |
            |---|---|---|
            | Parameters | 110M | 66M |
            | Speed | baseline | 60% faster |
            | Performance | 100% | 97% retained |

            Compression is achieved via **knowledge distillation** — a small student model
            is trained to mimic the outputs of the larger teacher model.
            """
        )
        st.markdown("### Fine-tuning configuration")
        st.markdown(
            """
            | Setting | Value |
            |---|---|
            | Base model | distilbert-base-uncased |
            | Max sequence length | 64 tokens |
            | Epochs | 2 |
            | Learning rate | 2×10⁻⁵ |
            | Batch size | 8 |
            | Optimizer | AdamW with linear warmup |
            | Training samples | 4,000 |
            """
        )

    with tab3:
        st.subheader("LIME — Explainability")
        st.markdown("### Why explainability?")
        st.markdown(
            """
            A model that only outputs "FAKE" is not useful for:
            - Understanding *why* it made that decision.
            - Catching model errors or biases.
            - Building trust with users.
            - Explaining the system in a viva.
            """
        )
        st.markdown("### How LIME works")
        st.markdown(
            """
            **LIME (Local Interpretable Model-agnostic Explanations)**:

            1. Take the input text.
            2. Create ~500 perturbed versions by randomly removing words.
            3. Run all versions through the trained model.
            4. Fit a simple **linear model** on those (perturbed_text → probability) pairs.
            5. The linear model's weights = word importance scores.

            **Properties:**
            - Works with *any* model (black-box agnostic).
            - Gives *local* explanations (specific to this input).
            - Fast for text classification (~2–5 seconds).
            - Human-readable output.
            """
        )
        st.info(
            "LIME explanations show what the **model** attended to based on training patterns. "
            "They do not prove news is factually true or false."
        )

    with tab4:
        st.subheader("Dataset: WELFake")
        st.markdown(
            """
            | Property | Value |
            |---|---|
            | Name | WELFake |
            | Source | Hugging Face — `davanstrien/WELFake` |
            | License | CC BY 4.0 |
            | Total samples | 72,134 articles |
            | Real news | 35,028 (48.6%) |
            | Fake news | 37,106 (51.4%) |
            | Download | Automatic |
            | Size | ~180 MB |
            | Origin | Merged from 4 sources: Kaggle, McIntire, Reuters, BuzzFeed |

            **Why WELFake?**
            - Fully automatic download — no manual steps.
            - Multi-source merging reduces domain bias vs single-source datasets.
            - Well-balanced classes.
            - Established in peer-reviewed research (Verma et al., 2021).

            **Known limitations:**
            - Primarily English political and world news.
            - Real news sourced heavily from Reuters — model learns source name signals.
            - Data collected up to ~2018.
            """
        )
