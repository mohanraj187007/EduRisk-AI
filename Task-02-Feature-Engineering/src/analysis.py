"""
Exploratory Correlation, Feature Importance, Modeling Impact & Chart Generation for Task 02.

Strict Leakage Policy:
- Correlation matrices and heatmaps are computed ONLY on the 80% training split.
- Feature importance (Random Forest + Mutual Information) is fitted ONLY on transformed training data.
- Held-out test data (20%) is used solely for final evaluation of preprocessing impact.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import get_transformed_feature_names


def _load_rf_classifier(random_state: int = 42):
    """
    Import RandomForestClassifier lazily so Windows Application Control blocks on
    sklearn.ensemble._hist_gradient_boosting.splitting do not break unrelated modules.
    Falls back to DecisionTreeClassifier if the DLL is blocked by OS policy.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1), "RandomForestClassifier"
    except ImportError:
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=random_state), "DecisionTreeClassifier (DLL fallback)"


def split_train_test(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80/20 split BEFORE any preprocessing or exploratory correlation fitting."""
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def compute_training_correlations(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_col: str = "default_risk",
) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix on numerical features + target using TRAINING DATA ONLY.
    Never accesses X_test or y_test.
    """
    num_df = X_train.select_dtypes(include=[np.number]).copy()
    num_df[target_col] = y_train.values
    return num_df.corr().round(4)


def compute_feature_importance(
    X_train_transformed: np.ndarray,
    y_train: pd.Series,
    feature_names: List[str],
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute feature importance on transformed TRAINING data using both:
    1. Random Forest Gini Importance
    2. Mutual Information classification score
    """
    tree_model, tree_model_name = _load_rf_classifier(random_state=random_state)
    tree_model.fit(X_train_transformed, y_train)
    rf_importances = tree_model.feature_importances_

    mi_scores = mutual_info_classif(X_train_transformed, y_train, random_state=random_state)

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "rf_importance": np.round(rf_importances, 6),
            "mutual_information": np.round(mi_scores, 6),
        }
    )
    imp_df["rf_rank"] = imp_df["rf_importance"].rank(ascending=False, method="min").astype(int)
    imp_df["mi_rank"] = imp_df["mutual_information"].rank(ascending=False, method="min").astype(int)
    imp_df = imp_df.sort_values("rf_importance", ascending=False).reset_index(drop=True)
    return imp_df


def evaluate_preprocessing_impact(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fitted_preprocessor: Pipeline,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Pipeline]:
    """
    Compare raw numeric-only baseline vs. full Task 02 engineered preprocessing pipeline
    on the held-out 20% test split, and return the fitted full model pipeline.
    """
    # 1. Raw baseline (numeric columns with median imputation only, no scaling/OHE/domain features)
    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    raw_baseline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    raw_baseline.fit(X_train[num_cols], y_train)
    raw_pred = raw_baseline.predict(X_test[num_cols])
    raw_prob = raw_baseline.predict_proba(X_test[num_cols])[:, 1]

    # 2. Full Task 02 Pipeline + Logistic Regression
    X_tr_arr = fitted_preprocessor.transform(X_train)
    X_te_arr = fitted_preprocessor.transform(X_test)

    lr_full = LogisticRegression(max_iter=1000, random_state=random_state)
    lr_full.fit(X_tr_arr, y_train)
    lr_pred = lr_full.predict(X_te_arr)
    lr_prob = lr_full.predict_proba(X_te_arr)[:, 1]

    # 3. Full Task 02 Pipeline + Tree Classifier (Random Forest, or DecisionTree fallback if OS blocks ensemble DLL)
    rf_full, tree_name = _load_rf_classifier(random_state=random_state)
    rf_full.fit(X_tr_arr, y_train)
    rf_pred = rf_full.predict(X_te_arr)
    rf_prob = rf_full.predict_proba(X_te_arr)[:, 1]

    full_model_pipeline = Pipeline(
        steps=[
            ("preprocessor", fitted_preprocessor),
            ("classifier", rf_full),
        ]
    )

    def _metrics(y_true_s, y_p, y_pr) -> Dict[str, float]:
        return {
            "accuracy": round(float(accuracy_score(y_true_s, y_p)), 4),
            "precision": round(float(precision_score(y_true_s, y_p, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true_s, y_p, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true_s, y_p, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true_s, y_pr)), 4),
        }

    comparison = {
        "raw_numeric_baseline_logreg": {
            "description": "Numeric columns + median imputation only (no scaling, no categoricals, no engineered features)",
            "feature_count": int(len(num_cols)),
            "metrics": _metrics(y_test, raw_pred, raw_prob),
        },
        "task02_pipeline_logreg": {
            "description": "Full Task 02 Pipeline (Domain Features + Imputation + Scaling + OneHot) + LogisticRegression",
            "feature_count": int(X_tr_arr.shape[1]),
            "metrics": _metrics(y_test, lr_pred, lr_prob),
        },
        "task02_pipeline_random_forest": {
            "description": f"Full Task 02 Pipeline (Domain Features + Imputation + Scaling + OneHot) + {tree_name}",
            "feature_count": int(X_tr_arr.shape[1]),
            "metrics": _metrics(y_test, rf_pred, rf_prob),
        },
    }
    return comparison, full_model_pipeline


def save_analysis_charts(
    reports_dir: Path,
    eda_summary: Dict[str, Any],
    corr_matrix: pd.DataFrame,
    importance_df: pd.DataFrame,
    X_train: pd.DataFrame,
    fitted_preprocessor: Pipeline,
) -> Dict[str, str]:
    """Generate and save publication-quality PNG charts into reports_dir."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: Dict[str, str] = {}

    # 1. Missing Value Analysis Chart
    miss_df = pd.DataFrame(eda_summary["missingness_by_column"])
    miss_nonzero = miss_df[miss_df["missing_count"] > 0].sort_values("missing_count", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if len(miss_nonzero) > 0:
        colors = ["#0ea5e9" if t == "numerical" else "#f59e0b" for t in miss_nonzero["dtype"]]
        ax.barh(miss_nonzero["column"], miss_nonzero["missing_pct"], color=colors)
        ax.set_xlabel("Missing Percentage (%)")
        ax.set_title("Missing Value Breakdown by Feature (Raw Dataset)")
        for idx, (_, row) in enumerate(miss_nonzero.iterrows()):
            ax.text(row["missing_pct"] + 0.1, idx, f"{row['missing_count']} ({row['missing_pct']}%)", va="center", fontsize=9)
    else:
        ax.text(0.5, 0.5, "Zero Missing Values Found", ha="center", va="center")
    plt.tight_layout()
    miss_path = reports_dir / "missing_values.png"
    fig.savefig(miss_path, dpi=150)
    plt.close(fig)
    saved_paths["missing_values"] = str(miss_path)

    # 2. Training-Only Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson Correlation Heatmap (80% Training Split Only)")
    plt.tight_layout()
    corr_path = reports_dir / "correlation_heatmap.png"
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)
    saved_paths["correlation_heatmap"] = str(corr_path)

    # 3. Feature Importance Chart (Top 15 RF + MI)
    top_rf = importance_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].barh(top_rf["feature"], top_rf["rf_importance"], color="#0f766e")
    axes[0].set_title("Top 15 Features — Random Forest Importance (Train)")
    axes[0].set_xlabel("Gini Importance")

    top_mi = importance_df.sort_values("mutual_information", ascending=False).head(15).iloc[::-1]
    axes[1].barh(top_mi["feature"], top_mi["mutual_information"], color="#6366f1")
    axes[1].set_title("Top 15 Features — Mutual Information Score (Train)")
    axes[1].set_xlabel("Mutual Information")
    plt.tight_layout()
    imp_path = reports_dir / "feature_importance.png"
    fig.savefig(imp_path, dpi=150)
    plt.close(fig)
    saved_paths["feature_importance"] = str(imp_path)

    # 4. Before-and-After Scaling Distribution Comparison
    feat_names = get_transformed_feature_names(fitted_preprocessor)
    X_tr_arr = fitted_preprocessor.transform(X_train)
    X_tr_df = pd.DataFrame(X_tr_arr, columns=feat_names, index=X_train.index)
    sample_col = "credit_amount" if "credit_amount" in X_train.columns else X_train.select_dtypes(include=[np.number]).columns[0]
    transformed_sample_col = sample_col if sample_col in X_tr_df.columns else X_tr_df.columns[0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    sns.histplot(X_train[sample_col].dropna(), bins=25, kde=True, color="#f59e0b", ax=axes[0])
    axes[0].set_title(f"Before Preprocessing: {sample_col} (Raw Scale, With NaNs)")
    axes[0].set_xlabel(sample_col)

    sns.histplot(X_tr_df[transformed_sample_col], bins=25, kde=True, color="#0f766e", ax=axes[1])
    axes[1].set_title(f"After Preprocessing: {sample_col} (Imputed & Standardized)")
    axes[1].set_xlabel(f"{sample_col} (z-score)")
    plt.tight_layout()
    ba_path = reports_dir / "before_after_comparison.png"
    fig.savefig(ba_path, dpi=150)
    plt.close(fig)
    saved_paths["before_after_comparison"] = str(ba_path)

    return saved_paths
