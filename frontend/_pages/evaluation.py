"""
frontend/pages/evaluation.py
Model evaluation metrics and comparison plots.
"""

import streamlit as st
from pathlib import Path
from backend.utils.helpers import resolve_path, load_json


def render_evaluation_page():
    st.title("📊 Model Evaluation")
    st.markdown("Saved metrics from the last training run.")

    bl_path  = resolve_path("artifacts/metrics/baseline_metrics.json")
    db_path  = resolve_path("artifacts/metrics/distilbert_metrics.json")
    cmp_path = resolve_path("artifacts/metrics/model_comparison.json")
    cm_img   = resolve_path("artifacts/metrics/confusion_matrices.png")
    bar_img  = resolve_path("artifacts/metrics/metrics_comparison.png")

    has_bl  = bl_path.exists()
    has_db  = db_path.exists()
    has_cmp = cmp_path.exists()

    if not has_bl and not has_db:
        st.warning(
            "No evaluation results found yet.\n\n"
            "```bash\n"
            "python scripts/train_baseline.py\n"
            "python scripts/train_distilbert.py\n"
            "python scripts/evaluate.py\n"
            "```"
        )
        return

    tab_labels = []
    if has_bl:  tab_labels.append("TF-IDF + LR")
    if has_db:  tab_labels.append("DistilBERT")
    if has_cmp: tab_labels.append("Comparison")

    tabs = st.tabs(tab_labels)
    idx  = 0

    if has_bl:
        with tabs[idx]:
            _render_metrics(bl_path, "TF-IDF + Logistic Regression")
        idx += 1

    if has_db:
        with tabs[idx]:
            _render_metrics(db_path, "DistilBERT (fine-tuned)")
        idx += 1

    if has_cmp:
        with tabs[idx]:
            _render_comparison(cmp_path, cm_img, bar_img)


def _render_metrics(path: Path, name: str):
    import pandas as pd
    data = load_json(str(path))
    test = data.get("test", {})

    st.subheader(name)

    if data.get("using_fallback_data"):
        st.warning("⚠️ Trained on **fallback dataset** (200 samples). Accuracy is lower than expected.")

    c1, c2, c3, c4 = st.columns(4)
    for col, metric in zip([c1, c2, c3, c4], ["accuracy", "precision", "recall", "f1"]):
        col.metric(metric.capitalize(), f"{test.get(metric, 0):.4f}")

    col_a, col_b = st.columns(2)
    with col_a:
        s = data.get("training_samples", "N/A")
        st.metric("Training samples", f"{s:,}" if isinstance(s, int) else s)
    with col_b:
        t = data.get("inference_time_ms_per_sample", "N/A")
        st.metric("Inference time", f"{t:.3f} ms/sample" if isinstance(t, float) else t)

    report = test.get("classification_report", "")
    if report:
        st.markdown("**Classification Report:**")
        st.code(report, language=None)

    cm = test.get("confusion_matrix")
    if cm:
        st.markdown("**Confusion Matrix:**")
        df = pd.DataFrame(
            cm,
            index=["Actual FAKE", "Actual REAL"],
            columns=["Pred FAKE", "Pred REAL"],
        )
        st.dataframe(df, use_container_width=False)

    history = data.get("training_history", [])
    if history:
        st.markdown("**Training History:**")
        st.dataframe(pd.DataFrame(history), use_container_width=True)


def _render_comparison(cmp_path: Path, cm_img: Path, bar_img: Path):
    import pandas as pd
    st.subheader("Model Comparison")
    data = load_json(str(cmp_path))
    rows = []
    for model, m in data.items():
        rows.append({
            "Model":     model,
            "Accuracy":  f"{m.get('accuracy',0):.4f}",
            "Precision": f"{m.get('precision',0):.4f}",
            "Recall":    f"{m.get('recall',0):.4f}",
            "F1":        f"{m.get('f1',0):.4f}",
            "Inf. (ms)": f"{m.get('inference_time_ms',0):.3f}",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if bar_img.exists():
        st.image(str(bar_img), caption="Metric Comparison", use_container_width=True)
    if cm_img.exists():
        st.image(str(cm_img),  caption="Confusion Matrices", use_container_width=True)
