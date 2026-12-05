"""
Interactive Streamlit Page for Task 04: Deep Learning / NLP Text Classifier
(AI Student Feedback Sentiment Analyzer).

Loads real PyTorch MLP artifacts, TF-IDF vectorizer, LabelEncoder, and evaluation
reports from Task-04-Deep-Learning-NLP/ without fabricating metrics or confidence scores.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.nlp_config import (
    load_task04_config,
    register_task04_packages,
    resolve_task04_path,
)

register_task04_packages()


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_task04_page() -> None:
    """Render the Task 04 AI Student Feedback Sentiment Analyzer page inside Streamlit."""
    config = load_task04_config()
    reports_dir = resolve_task04_path(config["paths"]["reports_dir"])
    artifacts_dir = resolve_task04_path(config["paths"]["artifacts_dir"])

    summary_path = reports_dir / "evaluation_summary.json"
    weights_path = artifacts_dir / config["paths"]["model_weights_filename"]
    hist_csv_path = reports_dir / "training_history.csv"
    cls_csv_path = reports_dir / "classification_report.csv"

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🧠 Task 04: AI Student Feedback Sentiment Analyzer (PyTorch + TF-IDF)</h1>
            <p>
                3-Class NLP Classifier (Positive / Neutral / Negative) &bull;
                Leak-Free TF-IDF + CPU PyTorch MLP (128 &rarr; 64, ReLU, BatchNorm, Dropout) &bull;
                Adam + CrossEntropyLoss + Early Stopping
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Task 04 PyTorch Controls")
        if st.button("Run / Refresh Task 04 Training", type="primary", width="stretch"):
            from src.nlp_train import run_task04_pipeline

            with st.spinner("Vectorizing training texts & training CPU PyTorch MLP (max 30 epochs)..."):
                run_task04_pipeline(force_refresh_data=False)
            st.success("Task 04 PyTorch training & evaluation completed.")
            st.rerun()

        st.caption(
            f"Device: CPU | Max Epochs: {config['training']['max_epochs']} | "
            f"Early Stopping Patience: {config['training']['early_stopping_patience']}"
        )

    summary = _load_json_if_exists(summary_path)
    if summary is None or not weights_path.exists():
        st.info(
            "Task 04 artifacts have not been generated yet. Click **Run Task 04 PyTorch Training Now** "
            "(or run `python -m src.nlp_train` inside `Task-04-Deep-Learning-NLP/`) to train the PyTorch MLP, "
            "run early stopping, and save the model weights, TF-IDF vectorizer, and label encoder."
        )
        if st.button("Run Task 04 PyTorch Training Now", type="primary"):
            from src.nlp_train import run_task04_pipeline

            with st.spinner("Training CPU PyTorch MLP..."):
                run_task04_pipeline(force_refresh_data=False)
            st.rerun()
        return

    tm = summary["test_metrics"]
    tr_info = summary["training"]
    splits = summary["splits"]
    eda = summary["eda"]
    m_cfg = summary["model_config"]

    # Top KPI Strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Test Accuracy", f"{tm['accuracy']:.2%}")
    k2.metric("Precision (W)", f"{tm['precision_weighted']:.2%}")
    k3.metric("Recall (W)", f"{tm['recall_weighted']:.2%}")
    k4.metric("F1-Score (W)", f"{tm['f1_weighted']:.2%}")
    k5.metric("Best Epoch", f"{tr_info['best_epoch']} / {tr_info['epochs_executed']}")
    k6.metric("TF-IDF Vocab", f"{m_cfg['input_dim']:,}")

    tab_live, tab_curves, tab_eda, tab_arch = st.tabs(
        [
            "💬 Live Sentiment Analyzer",
            "📈 Training Curves & Test Metrics",
            "📊 NLP Dataset & Token EDA",
            "🧱 Architecture, Samples & Downloads",
        ]
    )

    # -------------------------------------------------------------------------
    # SUB-TAB 1: LIVE SENTIMENT ANALYZER
    # -------------------------------------------------------------------------
    with tab_live:
        st.subheader("Analyze Unseen Student Feedback")
        st.caption(
            "Enter student feedback text below. The text is validated, cleaned, vectorized with the saved "
            "`tfidf_vectorizer.joblib`, and scored on CPU by `sentiment_mlp.pt`."
        )

        if "t04_feedback" not in st.session_state:
            st.session_state["t04_feedback"] = (
                "The midterm review workshop was super clear and helpful—I feel confident for finals!"
            )

        b1, b2, b3 = st.columns(3)
        if b1.button("Sample: Positive Feedback", width="stretch"):
            st.session_state["t04_feedback"] = (
                "Thank you to my advisor and peer tutor—this support group really helped me improve!"
            )
            st.rerun()
        if b2.button("Sample: Neutral Feedback", width="stretch"):
            st.session_state["t04_feedback"] = (
                "The weekly lab submission window closes at 5 PM on Friday as listed in the syllabus."
            )
            st.rerun()
        if b3.button("Sample: Negative Feedback", width="stretch"):
            st.session_state["t04_feedback"] = (
                "The assignment instructions were confusing, frustrating, and impossible to follow."
            )
            st.rerun()

        with st.form("task04_sentiment_form"):
            user_text = st.text_area(
                "Student Feedback Text",
                key="t04_feedback",
                height=105,
                placeholder="Type or paste student feedback here...",
            )
            analyze_clicked = st.form_submit_button("Analyze Sentiment", type="primary", width="stretch")

        _ = analyze_clicked
        try:
            from src.nlp_predict import SentimentPredictor

            predictor = SentimentPredictor.from_artifacts(str(artifacts_dir))
            res = predictor.predict_text(user_text)

            sent = res["predicted_sentiment"]
            conf = res["confidence"]
            card_cls = (
                "status-ontrack"
                if sent == "Positive"
                else ("status-review" if sent == "Neutral" else "status-abstain")
            )
            icon = "✅" if sent == "Positive" else ("ℹ️" if sent == "Neutral" else "⚠️")

            left_col, right_col = st.columns([1.15, 1.0])
            with left_col:
                st.markdown(
                    f"""
                    <div class="status-card {card_cls}">
                        <div class="status-title">{icon} Predicted Sentiment: {sent}</div>
                        <div><strong>Classification Confidence:</strong> {conf:.1%}</div>
                        <div style="margin-top:0.35rem;"><strong>Cleaned Text:</strong> <code>{res['cleaned_text']}</code></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"**Tokens ({res['token_count']}):** {', '.join(res['matched_tfidf_tokens']) or 'No exact TF-IDF vocabulary overlap'}"
                )

            with right_col:
                prob_df = pd.DataFrame(
                    [{"Sentiment": k, "Probability": v} for k, v in res["probabilities"].items()]
                )
                fig_prob = px.bar(
                    prob_df,
                    x="Probability",
                    y="Sentiment",
                    orientation="h",
                    color="Sentiment",
                    text_auto=".1%",
                    title="Class Confidence Distribution",
                    color_discrete_map={
                        "Positive": "#10b981",
                        "Neutral": "#6366f1",
                        "Negative": "#ef4444",
                    },
                )
                fig_prob.update_layout(
                    xaxis_range=[0, 1.05],
                    height=260,
                    margin=dict(l=15, r=15, t=45, b=15),
                    showlegend=False,
                )
                st.plotly_chart(fig_prob, width="stretch")
        except ValueError as err:
            st.warning(f"Invalid feedback input rejected cleanly: {err}")

    # -------------------------------------------------------------------------
    # SUB-TAB 2: TRAINING CURVES & TEST METRICS
    # -------------------------------------------------------------------------
    with tab_curves:
        st.subheader("Training Dynamics (Early Stopping) & Held-Out Test Evaluation")
        hist_df = pd.read_csv(hist_csv_path) if hist_csv_path.exists() else pd.DataFrame(tr_info["history"])

        c1, c2 = st.columns(2)
        with c1:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss"))
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Validation Loss"))
            fig_loss.add_vline(
                x=tr_info["best_epoch"],
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Restored Epoch {tr_info['best_epoch']}",
            )
            fig_loss.update_layout(title="CrossEntropy Loss Curve", xaxis_title="Epoch", yaxis_title="Loss", height=370)
            st.plotly_chart(fig_loss, width="stretch")

        with c2:
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_accuracy"], mode="lines+markers", name="Train Accuracy"))
            fig_acc.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_accuracy"], mode="lines+markers", name="Validation Accuracy"))
            fig_acc.add_vline(
                x=tr_info["best_epoch"],
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Restored Epoch {tr_info['best_epoch']}",
            )
            fig_acc.update_layout(
                title="Accuracy Curve",
                xaxis_title="Epoch",
                yaxis_title="Accuracy",
                yaxis_range=[0, 1.05],
                height=370,
            )
            st.plotly_chart(fig_acc, width="stretch")

        m_left, m_right = st.columns([1.0, 1.2])
        with m_left:
            cm_arr = np.array(tm["confusion_matrix"])
            cls_names = tm["class_names"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_arr,
                    x=[f"Pred {c}" for c in cls_names],
                    y=[f"Actual {c}" for c in cls_names],
                    text=cm_arr,
                    texttemplate="%{text}",
                    textfont={"size": 16},
                    colorscale="Teal",
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Test Confusion Matrix ({splits['test_rows']} Held-Out Texts)",
                height=360,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_cm, width="stretch")

        with m_right:
            st.markdown("#### Classification Report (Held-Out Test Set)")
            cls_df = pd.read_csv(cls_csv_path) if cls_csv_path.exists() else pd.DataFrame(tm["classification_report"]).transpose().reset_index()
            st.dataframe(cls_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 3: DATASET & TOKEN EDA
    # -------------------------------------------------------------------------
    with tab_eda:
        st.subheader("NLP Corpus Provenance, Class Balance & Vocabulary EDA")
        prov = summary["provenance"]
        st.info(
            f"**Dataset:** {prov['dataset_name']} | **Source Mode:** `{prov['source_mode']}` | "
            f"**Splits:** Train `{splits['train_rows']}` / Validation `{splits['val_rows']}` / Test `{splits['test_rows']}` | "
            f"**Unique Cleaned Vocabulary:** `{eda['unique_vocabulary_tokens']:,}` tokens"
        )

        e1, e2 = st.columns(2)
        with e1:
            cd_df = pd.DataFrame(eda["class_distribution"])
            fig_cd = px.pie(
                cd_df,
                names="sentiment",
                values="count",
                hole=0.5,
                title="3-Class Sentiment Distribution",
                color="sentiment",
                color_discrete_map={"Positive": "#10b981", "Neutral": "#6366f1", "Negative": "#ef4444"},
            )
            fig_cd.update_layout(height=360)
            st.plotly_chart(fig_cd, width="stretch")

        with e2:
            top_df = pd.DataFrame(eda["top_tokens_overall"]).iloc[::-1]
            fig_top = px.bar(
                top_df,
                x="count",
                y="token",
                orientation="h",
                title="Top 15 Cleaned Non-Stopword Tokens",
                color_discrete_sequence=["#0f766e"],
            )
            fig_top.update_layout(height=360)
            st.plotly_chart(fig_top, width="stretch")

        st.markdown("#### Token & Character Length Statistics")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Metric": "Token Count (Cleaned)", **eda["token_count_stats"]},
                    {"Metric": "Character Length (Raw)", **eda["char_length_stats"]},
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # SUB-TAB 4: ARCHITECTURE, UNSEEN SAMPLES & DOWNLOADS
    # -------------------------------------------------------------------------
    with tab_arch:
        st.subheader("PyTorch MLP Architecture & Sample Inference Audit")
        st.json(m_cfg)

        st.markdown("#### Unseen Sample Student Feedback Inference Results")
        sample_rows = [
            {
                "Feedback Text": item["raw_text"],
                "Predicted": item["predicted_sentiment"],
                "Confidence": f"{item['confidence']:.1%}",
                **{f"P({k})": f"{v:.1%}" for k, v in item["probabilities"].items()},
            }
            for item in summary.get("sample_inference", [])
        ]
        st.dataframe(pd.DataFrame(sample_rows), width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### Download Task 04 Reports")
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Evaluation Summary (.json)",
            data=json.dumps(summary, indent=2),
            file_name="task04_evaluation_summary.json",
            mime="application/json",
            width="stretch",
        )
        d2.download_button(
            "Classification Report (.csv)",
            data=pd.read_csv(cls_csv_path).to_csv(index=False) if cls_csv_path.exists() else "",
            file_name="task04_classification_report.csv",
            mime="text/csv",
            width="stretch",
        )
        d3.download_button(
            "Training History (.csv)",
            data=pd.read_csv(hist_csv_path).to_csv(index=False) if hist_csv_path.exists() else "",
            file_name="task04_training_history.csv",
            mime="text/csv",
            width="stretch",
        )
