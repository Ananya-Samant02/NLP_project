"""
frontend/components/prediction_card.py
Reusable prediction result card.
"""

import streamlit as st
from backend.inference.predictor import PredictionResult


def render_prediction_card(result: PredictionResult, is_demo: bool = False) -> None:
    if not result.success:
        st.error(f"⚠️ {result.error}")
        return

    if result.is_fallback:
        st.warning(
            "⚠️ **Fallback mode** — no trained model found. "
            "This prediction uses a simple keyword heuristic, **not** a trained ML model. "
            "Run `python scripts/train_baseline.py` to enable real predictions."
        )

    if is_demo:
        st.info(
            "🎓 **Demo Mode** — the trained ML model is running on a predefined example. "
            "The prediction is live, not hardcoded.",
            icon="🎓",
        )

    c1, c2, c3 = st.columns([2, 1.5, 1.5])

    with c1:
        if result.label == "FAKE":
            st.markdown(
                """<div style='background:linear-gradient(135deg,#ff4444,#cc0000);
                color:white;padding:20px 25px;border-radius:12px;text-align:center;
                box-shadow:0 4px 12px rgba(220,50,50,.3)'>
                <div style='font-size:36px'>🚨</div>
                <div style='font-size:28px;font-weight:bold;letter-spacing:2px'>FAKE</div>
                <div style='font-size:13px;opacity:.9'>Likely Misinformation</div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """<div style='background:linear-gradient(135deg,#22bb66,#008844);
                color:white;padding:20px 25px;border-radius:12px;text-align:center;
                box-shadow:0 4px 12px rgba(50,180,50,.3)'>
                <div style='font-size:36px'>✅</div>
                <div style='font-size:28px;font-weight:bold;letter-spacing:2px'>REAL</div>
                <div style='font-size:13px;opacity:.9'>Appears Credible</div>
                </div>""",
                unsafe_allow_html=True,
            )

    with c2:
        pct   = result.confidence * 100
        color = "#cc0000" if result.label == "FAKE" else "#008844"
        st.markdown(
            f"""<div style='background:#f8f9fa;border:1px solid #e0e0e0;
            padding:20px;border-radius:12px;text-align:center'>
            <div style='font-size:13px;color:#666;margin-bottom:4px'>Confidence</div>
            <div style='font-size:32px;font-weight:bold;color:{color}'>{pct:.1f}%</div>
            <div style='font-size:11px;color:#999;margin-top:4px'>
            P(FAKE)={result.probability_fake:.2f} | P(REAL)={result.probability_real:.2f}
            </div></div>""",
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""<div style='background:#f8f9fa;border:1px solid #e0e0e0;
            padding:20px;border-radius:12px;text-align:center'>
            <div style='font-size:13px;color:#666;margin-bottom:4px'>Model</div>
            <div style='font-size:13px;font-weight:bold;color:#1f77b4'>{result.model_used}</div>
            <div style='font-size:11px;color:#999;margin-top:6px'>⏱ {result.inference_time_ms:.1f} ms</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
