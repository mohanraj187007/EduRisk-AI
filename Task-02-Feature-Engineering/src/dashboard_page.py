"""
Interactive Streamlit Page for Task 02: Feature Engineering & Preprocessing Pipeline.

Reads real artifacts and reports from Task-02-Feature-Engineering/ (or executes the
pipeline on demand) with zero hardcoded metrics or fabricated predictions.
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

from src.analysis import compute_training_correlations, split_train_test
from src.data_loader import (
    TASK02_ROOT,
    load_credit_default_dataset,
    load_task02_config,
    resolve_task02_path,
)
from src.preprocessing import build_before_after_comparison, transform_to_dataframe


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_task02_page() -> None:
    """Render the complete Task 02 Feature Engineering & Preprocessing page inside Streamlit."""
    config = load_task02_config()
    reports_dir = resolve_task02_path(config["paths"]["reports_dir"])
    artifacts_dir = resolve_task02_path(config["paths"]["artifacts_dir"])

    summary_path = reports_dir / "preprocessing_summary.json"
    eda_path = reports_dir / "eda_summary.json"
    corr_path = reports_dir / "correlation_matrix.csv"
    imp_path = reports_dir / "feature_importance.csv"
    prep_joblib_path = artifacts_dir / config["paths"]["pipeline_filename"]
    model_joblib_path = artifacts_dir / config["paths"]["model_pipeline_filename"]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🛠️ Task 02: Feature Engineering &amp; Leak-Free Preprocessing Pipeline</h1>
            <p>
                Mixed Numerical &amp; Categorical Tabular Pipeline &bull; Statlog (German Credit Data)
                &bull; Scikit-Learn <code>Pipeline</code> + <code>ColumnTransformer</code> &bull; Strict 80/20 Train-Test Isolation
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Task 02 Pipeline Controls")
        if st.button("Run / Refresh Task 02 Pipeline", type="primary", width="stretch"):
            from src.run_pipeline import run_task02_pipeline

            with st.spinner("Running Task 02 pipeline (load -> 80/20 split -> fit on train -> evaluate -> export)..."):
                run_task02_pipeline(force_refresh_data=False)
            st.success("Task 02 pipeline completed and artifacts saved.")
            st.rerun()

        st.caption(
            f"Artifacts directory: `Task-02-Feature-Engineering/{config['paths']['artifacts_dir']}`"
        )
        st.caption(
            f"Reports directory: `Task-02-Feature-Engineering/{config['paths']['reports_dir']}`"
        )

    prep_summary = _load_json_if_exists(summary_path)
    eda_summary = _load_json_if_exists(eda_path)

    if prep_summary is None or eda_summary is None or not prep_joblib_path.exists():
        st.info(
            "Task 02 artifacts have not been generated yet. Click **Run / Refresh Task 02 Pipeline** below "
            "(or in the sidebar) to load the dataset, split 80/20, fit the leak-free preprocessing pipeline, "
            "and generate all real metrics, charts, and `joblib` files."
        )
        if st.button("Run Task 02 Pipeline Now", type="primary"):
            from src.run_pipeline import run_task02_pipeline

            with st.spinner("Executing Task 02 pipeline..."):
                run_task02_pipeline(force_refresh_data=False)
            st.rerun()
        return

    df, provenance = load_credit_default_dataset(config)
    target_col = config["dataset"]["target_column"]
    seed = int(config["project"].get("random_seed", 42))
    X_train, X_test, y_train, y_test = split_train_test(
        df, target_col=target_col, test_size=float(config["dataset"].get("test_size", 0.20)), random_state=seed
    )
    preprocessor = joblib.load(prep_joblib_path)
    full_model = None
    if model_joblib_path.exists():
        try:
            full_model = joblib.load(model_joblib_path)
        except ImportError:
            full_model = None
    corr_df = pd.read_csv(corr_path, index_col=0) if corr_path.exists() else compute_training_correlations(X_train, y_train, target_col)
    imp_df = pd.read_csv(imp_path) if imp_path.exists() else pd.DataFrame(prep_summary.get("top_15_features", []))

    ba = prep_summary["before_after"]
    split_info = prep_summary["split"]

    # Top KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dataset Rows", f"{eda_summary['n_rows']:,}")
    k2.metric("Raw Features", f"{ba['raw_feature_count']}", f"{len(eda_summary['numeric_features'])} num / {len(eda_summary['categorical_features'])} cat")
    k3.metric("Transformed Features", f"{ba['transformed_feature_count']}", f"+{ba['transformed_feature_count'] - ba['raw_feature_count']} encoded")
    k4.metric("Train Missingness", f"{ba['missing_values_before']['train']} → {ba['missing_values_after']['train']}")
    k5.metric("Test Missingness", f"{ba['missing_values_before']['test']} → {ba['missing_values_after']['test']}")

    t_eda, t_prep, t_corr, t_live = st.tabs(
        [
            "📋 Dataset & Missing Value EDA",
            "⚙️ Before vs. After Preprocessing",
            "🔥 Training Correlation & Feature Importance",
            "🧪 Live Pipeline Tester & Downloads",
        ]
    )

    # -------------------------------------------------------------------------
    # SUB-TAB 1: DATASET & MISSING VALUE EDA
    # -------------------------------------------------------------------------
    with t_eda:
        st.subheader("Dataset Provenance & Exploratory Analysis")
        st.info(
            f"**Dataset:** {provenance.get('dataset_name', config['dataset']['name'])} "
            f"| **Source Mode:** `{provenance.get('source_mode', 'unknown')}` "
            f"| **Split:** {split_info['train_rows']} Train (80%) / {split_info['test_rows']} Test (20%) "
            f"| **Default Prevalence:** {eda_summary['target_distribution']['prevalence_rate']:.2%}"
        )

        c1, c2 = st.columns([1.0, 1.4])
        with c1:
            t_dist = eda_summary["target_distribution"]
            fig_target = px.pie(
                pd.DataFrame(
                    [
                        {"Class": "Low Risk (0)", "Count": t_dist["low_risk_0"]},
                        {"Class": "High Default Risk (1)", "Count": t_dist["high_risk_1"]},
                    ]
                ),
                names="Class",
                values="Count",
                hole=0.52,
                title="Target Distribution (default_risk)",
                color="Class",
                color_discrete_map={"Low Risk (0)": "#10b981", "High Default Risk (1)": "#f59e0b"},
            )
            fig_target.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_target, width="stretch")

        with c2:
            miss_df = pd.DataFrame(eda_summary["missingness_by_column"])
            miss_nz = miss_df[miss_df["missing_count"] > 0].sort_values("missing_pct", ascending=True)
            if len(miss_nz) > 0:
                fig_miss = px.bar(
                    miss_nz,
                    x="missing_pct",
                    y="column",
                    color="dtype",
                    orientation="h",
                    text="missing_count",
                    title="Missing Values by Feature (Before Imputation)",
                    labels={"missing_pct": "Missing %", "column": "Feature", "dtype": "Type"},
                    color_discrete_map={"numerical": "#0ea5e9", "categorical": "#f59e0b"},
                )
                fig_miss.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=15))
                st.plotly_chart(fig_miss, width="stretch")
            else:
                st.success("Zero missing values detected in dataset.")

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**Numerical Feature Summary**")
            st.dataframe(pd.DataFrame(eda_summary["numeric_summary"]), width="stretch", hide_index=True)
        with s2:
            st.markdown("**Categorical Feature Summary**")
            st.dataframe(pd.DataFrame(eda_summary["categorical_summary"]), width="stretch", hide_index=True)

        with st.expander("Preview Raw Dataset (First 50 Rows)"):
            st.dataframe(df.head(50), width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 2: BEFORE VS AFTER PREPROCESSING
    # -------------------------------------------------------------------------
    with t_prep:
        st.subheader("Leak-Free Pipeline & ColumnTransformer Comparison")
        st.caption(
            "Pipeline architecture: `DomainFeatureEngineer` (row-wise ratios & fixed age brackets) → "
            "`ColumnTransformer` [`SimpleImputer(median) + StandardScaler` for numerical, "
            "`SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore')` for categorical]. "
            "Fitted strictly on the 80% training split."
        )

        st.markdown(f"**Engineered Features Added:** `{', '.join(ba['engineered_features_added'])}`")

        num_ba_df = pd.DataFrame(ba["numeric_before_after"])
        cat_exp_df = pd.DataFrame(ba["categorical_expansion"])

        # Interactive feature distribution before vs after
        X_train_tr_df = transform_to_dataframe(preprocessor, X_train)
        num_choices = [r["feature"] for r in ba["numeric_before_after"]]
        selected_num = st.selectbox("Inspect Numerical Feature Before vs. After Standardization", options=num_choices)

        d1, d2 = st.columns(2)
        with d1:
            fig_before = px.histogram(
                X_train.dropna(subset=[selected_num]),
                x=selected_num,
                nbins=28,
                title=f"Before: {selected_num} (Raw Scale, With Missing Values)",
                color_discrete_sequence=["#f59e0b"],
            )
            fig_before.update_layout(height=340, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_before, width="stretch")

        with d2:
            fig_after = px.histogram(
                X_train_tr_df,
                x=selected_num,
                nbins=28,
                title=f"After: {selected_num} (Median-Imputed & StandardScaled, z-score)",
                color_discrete_sequence=["#0f766e"],
            )
            fig_after.update_layout(height=340, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_after, width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Numerical Scaling & Imputation Comparison (Train Split)**")
            st.dataframe(num_ba_df, width="stretch", hide_index=True)
        with c_right:
            st.markdown("**Categorical One-Hot Expansion (Train Split)**")
            st.dataframe(cat_exp_df, width="stretch", hide_index=True)

        # Downstream modeling impact
        st.markdown("#### Downstream Modeling Impact (Evaluated on 20% Held-Out Test Set)")
        impact_rows = []
        for key, item in prep_summary["model_impact_comparison"].items():
            impact_rows.append(
                {
                    "Pipeline Variant": key,
                    "Feature Count": item["feature_count"],
                    **item["metrics"],
                }
            )
        impact_df = pd.DataFrame(impact_rows)
        st.dataframe(impact_df, width="stretch", hide_index=True)

        melted = impact_df.melt(
            id_vars=["Pipeline Variant", "Feature Count"],
            value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
            var_name="Metric",
            value_name="Score",
        )
        fig_imp_bar = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Pipeline Variant",
            barmode="group",
            text_auto=".3f",
            title="Raw Baseline vs. Full Task 02 Engineered Preprocessing Pipeline (Test Set)",
        )
        fig_imp_bar.update_layout(yaxis_range=[0, 1.05], height=370, margin=dict(l=15, r=15, t=50, b=15))
        st.plotly_chart(fig_imp_bar, width="stretch")

    # -------------------------------------------------------------------------
    # SUB-TAB 3: TRAINING CORRELATION & FEATURE IMPORTANCE
    # -------------------------------------------------------------------------
    with t_corr:
        st.subheader("Training-Only Correlation & Feature Importance Analysis")
        st.caption("Computed strictly on the 80% training partition to prevent any test-set data leakage.")

        fig_corr = px.imshow(
            corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Pearson Correlation Heatmap (80% Training Split Only)",
        )
        fig_corr.update_layout(height=540, margin=dict(l=15, r=15, t=50, b=15))
        st.plotly_chart(fig_corr, width="stretch")

        if len(imp_df) > 0:
            top_n = st.slider("Top N Features to Display", min_value=5, max_value=min(30, len(imp_df)), value=15)
            f1, f2 = st.columns(2)
            with f1:
                rf_top = imp_df.sort_values("rf_importance", ascending=False).head(top_n).iloc[::-1]
                fig_rf = px.bar(
                    rf_top,
                    x="rf_importance",
                    y="feature",
                    orientation="h",
                    title=f"Top {top_n} Features — Random Forest Importance",
                    color_discrete_sequence=["#0f766e"],
                )
                fig_rf.update_layout(height=440, margin=dict(l=15, r=15, t=50, b=15))
                st.plotly_chart(fig_rf, width="stretch")

            with f2:
                mi_top = imp_df.sort_values("mutual_information", ascending=False).head(top_n).iloc[::-1]
                fig_mi = px.bar(
                    mi_top,
                    x="mutual_information",
                    y="feature",
                    orientation="h",
                    title=f"Top {top_n} Features — Mutual Information Score",
                    color_discrete_sequence=["#6366f1"],
                )
                fig_mi.update_layout(height=440, margin=dict(l=15, r=15, t=50, b=15))
                st.plotly_chart(fig_mi, width="stretch")

            with st.expander("Full Feature Importance Table (RF + Mutual Information)"):
                st.dataframe(imp_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 4: LIVE PIPELINE TESTER & DOWNLOADS
    # -------------------------------------------------------------------------
    with t_live:
        st.subheader("Live Preprocessing & Unseen-Category Stress Tester")
        st.caption(
            "Test the serialized `preprocessing_pipeline.joblib` directly on custom inputs, including missing values "
            "and brand-new unseen categories (`handle_unknown='ignore'`)."
        )

        sample_row = X_test.iloc[0].to_dict()
        with st.form("task02_live_transform_form"):
            lc1, lc2, lc3 = st.columns(3)
            with lc1:
                in_duration = st.number_input("Duration (months)", min_value=1.0, max_value=120.0, value=float(sample_row.get("duration", 24.0) if pd.notna(sample_row.get("duration")) else 24.0))
                in_amount = st.number_input("Credit Amount", min_value=100.0, max_value=50000.0, value=float(sample_row.get("credit_amount", 2500.0) if pd.notna(sample_row.get("credit_amount")) else 2500.0))
                in_age = st.number_input("Age", min_value=18.0, max_value=100.0, value=float(sample_row.get("age", 34.0) if pd.notna(sample_row.get("age")) else 34.0))
            with lc2:
                checking_opts = sorted([str(x) for x in df["checking_status"].dropna().unique()]) + ["UNSEEN_NEW_TIER"]
                purpose_opts = sorted([str(x) for x in df["purpose"].dropna().unique()]) + ["UNSEEN_CRYPTO_LOAN"]
                housing_opts = sorted([str(x) for x in df["housing"].dropna().unique()]) + ["UNSEEN_CAPSULE"]
                in_checking = st.selectbox("Checking Status", options=checking_opts)
                in_purpose = st.selectbox("Loan Purpose (try unseen!)", options=purpose_opts)
                in_housing = st.selectbox("Housing (try unseen!)", options=housing_opts)
            with lc3:
                in_miss_amount = st.checkbox("Simulate Missing Credit Amount (NaN)")
                in_miss_emp = st.checkbox("Simulate Missing Employment (NaN)")
                in_inst = st.slider("Installment Commitment", 1, 4, int(sample_row.get("installment_commitment", 2) if pd.notna(sample_row.get("installment_commitment")) else 2))

            test_submitted = st.form_submit_button("Transform Record with Saved Joblib Pipeline", type="primary", width="stretch")

        _ = test_submitted
        custom_record = dict(sample_row)
        custom_record["duration"] = in_duration
        custom_record["credit_amount"] = np.nan if in_miss_amount else in_amount
        custom_record["age"] = in_age
        custom_record["checking_status"] = in_checking
        custom_record["purpose"] = in_purpose
        custom_record["housing"] = in_housing
        custom_record["installment_commitment"] = float(in_inst)
        if in_miss_emp:
            custom_record["employment"] = np.nan

        custom_df = pd.DataFrame([custom_record])[list(X_train.columns)]
        custom_tr = transform_to_dataframe(preprocessor, custom_df)

        st.success(
            f"Transformed cleanly into {custom_tr.shape[1]} numeric features with "
            f"{int(custom_tr.isna().sum().sum())} missing values!"
        )
        if full_model is not None:
            prob = float(full_model.predict_proba(custom_df)[0, 1])
            pred = int(full_model.predict(custom_df)[0])
            st.metric(
                "Saved Full Model Prediction (RandomForest Pipeline)",
                "High Risk (1)" if pred == 1 else "Low Risk (0)",
                f"Default Risk Probability: {prob:.1%}",
            )

        with st.expander("View Non-Zero & Standardized Transformed Features"):
            nonzero_cols = [c for c in custom_tr.columns if abs(float(custom_tr[c].iloc[0])) > 1e-9]
            st.dataframe(custom_tr[nonzero_cols], width="stretch")

        st.markdown("#### Download Task 02 Reports & Artifacts")
        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button(
            "Preprocessing Summary (.json)",
            data=json.dumps(prep_summary, indent=2),
            file_name="task02_preprocessing_summary.json",
            mime="application/json",
            width="stretch",
        )
        dl2.download_button(
            "EDA Summary (.json)",
            data=json.dumps(eda_summary, indent=2),
            file_name="task02_eda_summary.json",
            mime="application/json",
            width="stretch",
        )
        dl3.download_button(
            "Feature Importance (.csv)",
            data=imp_df.to_csv(index=False),
            file_name="task02_feature_importance.csv",
            mime="text/csv",
            width="stretch",
        )
        dl4.download_button(
            "Correlation Matrix (.csv)",
            data=corr_df.to_csv(),
            file_name="task02_correlation_matrix.csv",
            mime="text/csv",
            width="stretch",
        )
