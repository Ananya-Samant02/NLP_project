"""
frontend/components/explanation_view.py
Reusable LIME explanation display component.
"""

import streamlit as st
from backend.inference.predictor import PredictionResult


def render_explanation(result: PredictionResult) -> None:
    st.markdown("---")
    st.subheader("🔬 Model Explanation")

    st.info(
        "The highlights show which words pushed this prediction toward **FAKE** (🔴 red) "
        "or **REAL** (🟢 green). This is a **model explanation** based on training patterns — "
        "not a fact-check.",
        icon="ℹ️",
    )

    if result.is_fallback:
        st.warning("Explanation unavailable in fallback mode. Train a model first.")
        return

    if not result.has_explanation:
        if result.explanation_error:
            st.warning(f"Explanation could not be generated: {result.explanation_error}")
        else:
            st.warning("No explanation available.")
        return

    if result.highlight_html:
        st.markdown("**Text with important words highlighted:**")
        st.markdown(
            f"""<div style='background:#fafafa;border:1px solid #e0e0e0;
            padding:15px 18px;border-radius:8px;font-size:15px;line-height:2;'>
            {result.highlight_html}</div>
            <div style='font-size:11px;color:#888;margin-top:6px;'>
            🟢 Green = toward REAL &nbsp;&nbsp; 🔴 Red = toward FAKE
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

    if result.word_contributions:
        st.markdown("**Top contributing words:**")
        c1, c2 = st.columns(2)
        label  = result.label
        other  = "REAL" if label == "FAKE" else "FAKE"
        toward  = [w for w in result.word_contributions if w["direction"] == "toward_predicted"]
        against = [w for w in result.word_contributions if w["direction"] == "against_predicted"]

        with c1:
            icon  = "🔴" if label == "FAKE" else "🟢"
            color = "#cc3333" if label == "FAKE" else "#228844"
            st.markdown(f"**{icon} Toward {label}**")
            if toward:
                for item in toward[:7]:
                    st.markdown(
                        f"<div style='margin-bottom:6px;'>"
                        f"<span style='font-family:monospace;font-size:13px;"
                        f"background:{color}22;padding:2px 8px;border-radius:4px;"
                        f"border-left:3px solid {color};'>{item['word']}</span>"
                        f"<span style='font-size:11px;color:#888;margin-left:8px;'>"
                        f"+{item['score']:.4f}</span></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("None found.")

        with c2:
            icon2  = "🟢" if label == "FAKE" else "🔴"
            color2 = "#228844" if label == "FAKE" else "#cc3333"
            st.markdown(f"**{icon2} Toward {other}**")
            if against:
                for item in against[:7]:
                    st.markdown(
                        f"<div style='margin-bottom:6px;'>"
                        f"<span style='font-family:monospace;font-size:13px;"
                        f"background:{color2}22;padding:2px 8px;border-radius:4px;"
                        f"border-left:3px solid {color2};'>{item['word']}</span>"
                        f"<span style='font-size:11px;color:#888;margin-left:8px;'>"
                        f"{item['score']:.4f}</span></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("None found.")

    with st.expander("How is this explanation generated? (LIME)"):
        st.markdown(
            """
            **LIME (Local Interpretable Model-agnostic Explanations)**

            1. LIME takes your input and creates ~500 versions with random words masked.
            2. Each version runs through the trained model to get a prediction.
            3. LIME fits a local linear model to find which word removals changed the prediction most.
            4. Those words are highlighted — stronger colour = larger influence.

            > LIME gives a *local* explanation for this specific input.
            > It may not reflect the model's global reasoning.
            """
        )
