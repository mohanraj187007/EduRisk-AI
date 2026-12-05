"""
Interactive Streamlit Page for Task 03: Supervised Classification Modeling & Hyperparameter Tuning.

Reads real GridSearchCV results, test evaluations, curve data, and champion joblib
artifacts from Task-03-Supervised-Modeling/ without fabricating metrics or predictions.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config_loader import (
    load_task03_config,
    register_project_packages,
    resolve_task03_path,
)

register_project_packages()

from src.data_loader import load_credit_default_dataset, load_task02_config


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _render_cm_heatmap(cm: Dict[str, int], title: str) -> go.Figure:
    z = [
        [cm["true_negative"], cm["false_positive"]],
        [cm["false_negative"], cm["true_positive"]],
    ]
    text = [
        [f"TN: {cm['true_negative']}", f"FP: {cm['false_positive']}"],
        [f"FN: {cm['false_negative']}", f"TP: {cm['true_positive']}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Low Risk (0)", "Predicted High Risk (1)"],
            y=["Actual Low Risk (0)", "Actual High Risk (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Teal",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        height=330,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def render_task03_page() -> None:
    """Render the Task 03 Model Training, Hyperparameter Tuning & Champion Evaluation page."""
    config03 = load_task03_config()
    config02 = load_task02_config()
    reports_dir = resolve_task03_path(config03["paths"]["reports_dir"])
    artifacts_dir = resolve_task03_path(config03["paths"]["artifacts_dir"])

    summary_path = reports_dir / "modeling_summary.json"
    bt_csv_path = reports_dir / "baseline_vs_tuned_comparison.csv"
    tuning_csv_path = reports_dir / "cv_tuning_results.csv"
    test_csv_path = reports_dir / "test_evaluation_comparison.csv"
    champion_joblib_path = artifacts_dir / config03["paths"]["champion_filename"]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🏆 Task 03: Supervised Classification Modeling &amp; Hyperparameter Tuning</h1>
            <p>
                5-Fold StratifiedKFold <code>GridSearchCV</code> (Leak-Free Fold Preprocessing) &bull;
                Logistic Regression, Decision Tree, Random Forest, XGBoost (&amp; LightGBM) &bull;
                Cost-Sensitive Champion Selection (5×FN + 1×FP)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Task 03 Training Controls")
        if st.button("Run / Refresh Task 03 GridSearchCV", type="primary", width="stretch"):
            from src.run_modeling import run_task03_pipeline

            with st.spinner("Running 5-fold StratifiedKFold GridSearchCV (n_jobs=2) across all classifiers..."):
                run_task03_pipeline()
            st.success("Task 03 modeling & tuning completed.")
            st.rerun()

        st.caption(f"CV Folds: {config03['cross_validation']['n_splits']} | n_jobs: {config03['cross_validation']['n_jobs']}")
        st.caption(
            f"Cost Weights: FN={config03['costs']['cost_false_negative']}x | "
            f"FP={config03['costs']['cost_false_positive']}x"
        )

    summary = _load_json_if_exists(summary_path)
    if summary is None or not champion_joblib_path.exists():
        st.info(
            "Task 03 artifacts have not been generated yet. Click **Run Task 03 Modeling & Tuning Now** "
            "(or run `python -m src.run_modeling` in `Task-03-Supervised-Modeling/`) to train all models, "
            "execute 5-fold GridSearchCV, and save `champion_model_pipeline.joblib`."
        )
        if st.button("Run Task 03 Modeling & Tuning Now", type="primary"):
            from src.run_modeling import run_task03_pipeline

            with st.spinner("Training & tuning classifiers (5-fold CV, n_jobs=2)..."):
                run_task03_pipeline()
            st.rerun()
        return

    bt_df = pd.read_csv(bt_csv_path) if bt_csv_path.exists() else pd.DataFrame()
    tuning_df = pd.read_csv(tuning_csv_path) if tuning_csv_path.exists() else pd.DataFrame()
    test_df = pd.read_csv(test_csv_path) if test_csv_path.exists() else pd.DataFrame()

    champion = summary["champion"]
    champ_cv = champion["champion_cv_metrics"]
    champ_test = champion["champion_test_metrics"]

    # Top Champion KPI Banner
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Champion Model", champion["champion_name"].split(" (")[0])
    k2.metric("CV ROC-AUC", f"{champ_cv['roc_auc']:.4f}")
    k3.metric("CV Weighted Cost", f"{champ_cv['weighted_cost']:.1f}")
    k4.metric("Test ROC-AUC", f"{champ_test['roc_auc']:.4f}")
    k5.metric("Test F1-Score", f"{champ_test['f1_score']:.4f}")
    k6.metric("Test Weighted Cost", f"{champ_test['weighted_cost']:.1f}")

    tab_champ, tab_comp, tab_curves, tab_inspect = st.tabs(
        [
            "🏆 Champion Details & Live Predictor",
            "📊 Baseline vs. Tuned Comparison",
            "📈 ROC & Precision-Recall Curves",
            "🎛️ Model Selector, Hyperparameters & Downloads",
        ]
    )

    # -------------------------------------------------------------------------
    # SUB-TAB 1: CHAMPION MODEL DETAILS & LIVE INFERENCE
    # -------------------------------------------------------------------------
    with tab_champ:
        st.subheader("Champion Model Selection Summary")
        st.success(
            f"**Selected Champion:** {champion['champion_name']}  \n"
            f"**Selection Criterion:** {champion['selection_criterion']}  \n"
            f"**Best Hyperparameters:** `{champion['best_params']}`"
        )

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.markdown("#### 5-Fold Cross-Validation Ranking (Test Set Untouched)")
            rank_df = pd.DataFrame(champion["cv_ranking"])
            st.dataframe(rank_df, width="stretch", hide_index=True)

            st.markdown("#### Champion Metrics: 5-Fold CV vs. Untouched 20% Test Split")
            cm_compare = pd.DataFrame(
                [
                    {
                        "Evaluation Partition": f"5-Fold CV ({summary['split']['train_rows']} train)",
                        "Accuracy": champ_cv["accuracy"],
                        "Precision": champ_cv["precision"],
                        "Recall": champ_cv["recall"],
                        "F1-Score": champ_cv["f1_score"],
                        "ROC-AUC": champ_cv["roc_auc"],
                        "Weighted Cost": champ_cv["weighted_cost"],
                    },
                    {
                        "Evaluation Partition": f"Untouched Test ({summary['split']['test_rows']} test)",
                        "Accuracy": champ_test["accuracy"],
                        "Precision": champ_test["precision"],
                        "Recall": champ_test["recall"],
                        "F1-Score": champ_test["f1_score"],
                        "ROC-AUC": champ_test["roc_auc"],
                        "Weighted Cost": champ_test["weighted_cost"],
                    },
                ]
            )
            st.dataframe(cm_compare, width="stretch", hide_index=True)

        with c2:
            st.plotly_chart(
                _render_cm_heatmap(
                    champ_test["confusion_matrix"],
                    f"Champion Confusion Matrix — {champion['champion_name']} (Test Set)",
                ),
                width="stretch",
            )

        # Live inference with serialized champion pipeline
        st.divider()
        st.subheader("Test Saved Champion Artifact (`champion_model_pipeline.joblib`)")
        st.caption("Accepts raw mixed features directly (missing values and unseen categories are handled inside the pipeline).")
        df_raw, _ = load_credit_default_dataset(config02)
        target_col = config03["data"]["target_column"]
        feature_cols = [c for c in df_raw.columns if c != target_col]
        sample_row = df_raw[feature_cols].iloc[0].to_dict()

        with st.form("task03_champion_predict_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                dur = st.slider("Duration (months)", 4, 72, int(sample_row.get("duration", 24) if pd.notna(sample_row.get("duration")) else 24))
                amt = st.number_input("Credit Amount", 250.0, 20000.0, float(sample_row.get("credit_amount", 2500.0) if pd.notna(sample_row.get("credit_amount")) else 2500.0))
                age = st.slider("Age", 18, 80, int(sample_row.get("age", 34) if pd.notna(sample_row.get("age")) else 34))
            with p2:
                chk_opts = sorted([str(v) for v in df_raw["checking_status"].dropna().unique()])
                purp_opts = sorted([str(v) for v in df_raw["purpose"].dropna().unique()]) + ["unseen_purpose_demo"]
                sav_opts = sorted([str(v) for v in df_raw["savings_status"].dropna().unique()])
                chk = st.selectbox("Checking Status", options=chk_opts)
                purp = st.selectbox("Loan Purpose", options=purp_opts)
                sav = st.selectbox("Savings Status", options=sav_opts)
            with p3:
                inst = st.slider("Installment Commitment", 1, 4, int(sample_row.get("installment_commitment", 2) if pd.notna(sample_row.get("installment_commitment")) else 2))
                miss_amt = st.checkbox("Simulate Missing Credit Amount (NaN)")
                miss_emp = st.checkbox("Simulate Missing Employment (NaN)")

            run_champ_pred = st.form_submit_button("Predict with Champion Pipeline", type="primary", width="stretch")

        _ = run_champ_pred
        rec = dict(sample_row)
        rec["duration"] = float(dur)
        rec["credit_amount"] = np.nan if miss_amt else float(amt)
        rec["age"] = float(age)
        rec["checking_status"] = chk
        rec["purpose"] = purp
        rec["savings_status"] = sav
        rec["installment_commitment"] = float(inst)
        if miss_emp:
            rec["employment"] = np.nan

        try:
            champ_pipe = joblib.load(champion_joblib_path)
            input_df = pd.DataFrame([rec])[feature_cols]
            prob = float(champ_pipe.predict_proba(input_df)[0, 1])
            pred = int(champ_pipe.predict(input_df)[0])
            r1, r2 = st.columns(2)
            r1.metric("Champion Prediction", "High Risk (1)" if pred == 1 else "Low Risk (0)")
            r2.metric("Default Risk Probability", f"{prob:.1%}")
        except ImportError as exc:
            st.warning(f"Saved champion model could not be loaded under current OS DLL policy: {exc}")

    # -------------------------------------------------------------------------
    # SUB-TAB 2: BASELINE VS TUNED COMPARISON
    # -------------------------------------------------------------------------
    with tab_comp:
        st.subheader("Baseline (Default) vs. Tuned (GridSearchCV) Performance Comparison")
        if len(bt_df) > 0:
            metric_choice = st.selectbox(
                "Compare CV Metric Across Baseline & Tuned Models",
                options=["cv_roc_auc", "cv_f1_score", "cv_accuracy", "cv_precision", "cv_recall", "cv_weighted_cost"],
                format_func=lambda m: m.replace("cv_", "5-Fold CV ").replace("_", " ").title(),
            )
            fig_bt = px.bar(
                bt_df,
                x="display_name",
                y=metric_choice,
                color="stage",
                barmode="group",
                text_auto=".3f" if metric_choice != "cv_weighted_cost" else ".1f",
                title=f"{metric_choice.replace('cv_', '5-Fold CV ').replace('_', ' ').title()}: Baseline vs. Tuned",
                color_discrete_map={"Baseline (Default)": "#94a3b8", "Tuned (GridSearchCV)": "#0f766e"},
            )
            fig_bt.update_layout(height=400, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_bt, width="stretch")

            st.markdown("#### 5-Fold Cross-Validation Table (Baseline vs. Tuned)")
            st.dataframe(bt_df, width="stretch", hide_index=True)

        if len(test_df) > 0:
            st.markdown("#### Final Held-Out 20% Test Split Comparison (All Models)")
            st.dataframe(test_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 3: ROC & PRECISION-RECALL CURVES
    # -------------------------------------------------------------------------
    with tab_curves:
        st.subheader("Held-Out Test Set ROC & Precision-Recall Curves (Tuned Models)")
        curve_data = summary.get("curve_data", {})
        c_left, c_right = st.columns(2)

        with c_left:
            fig_roc = go.Figure()
            for _, cdata in curve_data.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["fpr"],
                        y=cdata["tpr"],
                        mode="lines",
                        name=f"{cdata['display_name']} (AUC={cdata['roc_auc']:.3f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance",
                    line=dict(dash="dash", color="#64748b"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curves (Test Split)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=430,
                margin=dict(l=15, r=15, t=50, b=15),
            )
            st.plotly_chart(fig_roc, width="stretch")

        with c_right:
            fig_pr = go.Figure()
            for _, cdata in curve_data.items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=cdata["recall_curve"],
                        y=cdata["precision_curve"],
                        mode="lines",
                        name=f"{cdata['display_name']} (PR-AUC={cdata['pr_auc']:.3f})",
                    )
                )
            fig_pr.update_layout(
                title="Precision-Recall Curves (Test Split)",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=430,
                margin=dict(l=15, r=15, t=50, b=15),
            )
            st.plotly_chart(fig_pr, width="stretch")

        # Side-by-side confusion matrices for all tuned models
        st.markdown("#### Confusion Matrices — All Tuned Models (Held-Out Test Split)")
        tuned_test_items = list(summary.get("tuned_test_results", {}).values())
        cols = st.columns(2)
        for idx, item in enumerate(tuned_test_items):
            with cols[idx % 2]:
                st.plotly_chart(
                    _render_cm_heatmap(
                        item["test_metrics"]["confusion_matrix"],
                        f"{item['display_name']} (Cost={item['test_metrics']['weighted_cost']:.1f})",
                    ),
                    width="stretch",
                )

    # -------------------------------------------------------------------------
    # SUB-TAB 4: MODEL SELECTOR, HYPERPARAMETERS & DOWNLOADS
    # -------------------------------------------------------------------------
    with tab_inspect:
        st.subheader("Interactive Model Inspector & Hyperparameter Tuning Results")
        tuned_cv = summary.get("tuned_cv_results", {})
        tuned_test = summary.get("tuned_test_results", {})
        model_keys = list(tuned_cv.keys())

        selected_key = st.selectbox(
            "Select Classifier to Inspect",
            options=model_keys,
            format_func=lambda k: tuned_cv[k]["display_name"],
        )

        sel_cv = tuned_cv[selected_key]
        sel_test = tuned_test[selected_key]
        is_champ = selected_key == champion["champion_key"]

        if is_champ:
            st.success(f"**{sel_cv['display_name']}** is the **Champion Model**.")
        st.markdown(f"**Best Hyperparameters (`GridSearchCV`):** `{sel_cv['best_params']}`")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        tm = sel_test["test_metrics"]
        m1.metric("Test Accuracy", f"{tm['accuracy']:.4f}")
        m2.metric("Test Precision", f"{tm['precision']:.4f}")
        m3.metric("Test Recall", f"{tm['recall']:.4f}")
        m4.metric("Test F1-Score", f"{tm['f1_score']:.4f}")
        m5.metric("Test ROC-AUC", f"{tm['roc_auc']:.4f}")
        m6.metric("Test Weighted Cost", f"{tm['weighted_cost']:.1f}")

        st.plotly_chart(
            _render_cm_heatmap(tm["confusion_matrix"], f"Test Confusion Matrix — {sel_cv['display_name']}"),
            width="stretch",
        )

        if len(tuning_df) > 0:
            st.markdown(f"#### All 5-Fold GridSearchCV Candidates for {sel_cv['display_name']}")
            model_grid_df = tuning_df[tuning_df["model_key"] == selected_key].sort_values("rank_roc_auc")
            st.dataframe(model_grid_df, width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### Download Task 03 Reports")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "Modeling Summary (.json)",
            data=json.dumps(summary, indent=2),
            file_name="task03_modeling_summary.json",
            mime="application/json",
            width="stretch",
        )
        d2.download_button(
            "Baseline vs Tuned (.csv)",
            data=bt_df.to_csv(index=False) if len(bt_df) > 0 else "",
            file_name="task03_baseline_vs_tuned.csv",
            mime="text/csv",
            width="stretch",
        )
        d3.download_button(
            "GridSearchCV Results (.csv)",
            data=tuning_df.to_csv(index=False) if len(tuning_df) > 0 else "",
            file_name="task03_cv_tuning_results.csv",
            mime="text/csv",
            width="stretch",
        )
        d4.download_button(
            "Test Evaluation (.csv)",
            data=test_df.to_csv(index=False) if len(test_df) > 0 else "",
            file_name="task03_test_evaluation.csv",
            mime="text/csv",
            width="stretch",
        )
