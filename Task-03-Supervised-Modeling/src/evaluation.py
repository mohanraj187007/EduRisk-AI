"""
Held-Out Test Evaluation, Curve Generation & Chart Rendering for Task 03.

Important: `evaluate_on_untouched_test_set()` runs ONLY AFTER hyperparameter tuning
and CV-based champion selection have finalized.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from src.modeling import build_model_pipeline, compute_classification_metrics, get_classifier_specs


def evaluate_on_untouched_test_set(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tuned_pipelines: Dict[str, Pipeline],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate baseline (default) pipelines fitted on X_train and already-tuned pipelines
    on the previously untouched 20% held-out test split.
    """
    seed = int(config["project"].get("random_seed", 42))
    cost_cfg = config.get("costs", {})
    cost_fn = float(cost_cfg.get("cost_false_negative", 5.0))
    cost_fp = float(cost_cfg.get("cost_false_positive", 1.0))

    specs = get_classifier_specs(config, seed=seed)
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)

    baseline_test_results: Dict[str, Dict[str, Any]] = {}
    tuned_test_results: Dict[str, Dict[str, Any]] = {}
    curve_data: Dict[str, Dict[str, List[float]]] = {}

    for model_key, tuned_pipe in tuned_pipelines.items():
        display_name = specs[model_key]["display_name"]

        # Fit baseline pipeline on X_train solely for apples-to-apples test comparison
        base_pipe = build_model_pipeline(X_train, specs[model_key]["estimator"])
        base_pipe.fit(X_train, y_train_arr)
        base_prob = base_pipe.predict_proba(X_test)[:, 1]
        base_pred = (base_prob >= 0.5).astype(int)
        baseline_test_results[model_key] = {
            "model_key": model_key,
            "display_name": display_name,
            "stage": "Baseline (Default)",
            "test_metrics": compute_classification_metrics(
                y_test_arr, base_pred, base_prob, cost_fn=cost_fn, cost_fp=cost_fp
            ),
        }

        # Evaluate tuned pipeline (already fitted on X_train via GridSearchCV refit)
        tuned_prob = tuned_pipe.predict_proba(X_test)[:, 1]
        tuned_pred = (tuned_prob >= 0.5).astype(int)
        tuned_metrics = compute_classification_metrics(
            y_test_arr, tuned_pred, tuned_prob, cost_fn=cost_fn, cost_fp=cost_fp
        )

        fpr, tpr, _ = roc_curve(y_test_arr, tuned_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test_arr, tuned_prob)
        pr_auc_val = round(float(auc(rec_curve, prec_curve)), 4)
        tuned_metrics["pr_auc"] = pr_auc_val

        tuned_test_results[model_key] = {
            "model_key": model_key,
            "display_name": display_name,
            "stage": "Tuned (GridSearchCV)",
            "test_metrics": tuned_metrics,
        }

        curve_data[model_key] = {
            "display_name": display_name,
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
            "roc_auc": tuned_metrics["roc_auc"],
            "precision_curve": [round(float(v), 5) for v in prec_curve],
            "recall_curve": [round(float(v), 5) for v in rec_curve],
            "pr_auc": pr_auc_val,
        }

    return {
        "baseline_test_results": baseline_test_results,
        "tuned_test_results": tuned_test_results,
        "curve_data": curve_data,
    }


def build_comparison_tables(
    cv_output: Dict[str, Any],
    test_output: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build combined Baseline vs Tuned CV comparison table and Final Test comparison table."""
    bt_rows: List[Dict[str, Any]] = []
    for model_key, base_item in cv_output["baseline_cv_results"].items():
        tuned_item = cv_output["tuned_cv_results"][model_key]
        for label, metrics in [
            ("Baseline (Default)", base_item["cv_metrics"]),
            ("Tuned (GridSearchCV)", tuned_item["cv_metrics"]),
        ]:
            bt_rows.append(
                {
                    "model_key": model_key,
                    "display_name": base_item["display_name"],
                    "stage": label,
                    "cv_accuracy": metrics["accuracy"],
                    "cv_precision": metrics["precision"],
                    "cv_recall": metrics["recall"],
                    "cv_f1_score": metrics["f1_score"],
                    "cv_roc_auc": metrics["roc_auc"],
                    "cv_weighted_cost": metrics["weighted_cost"],
                    "cv_fn": metrics["confusion_matrix"]["false_negative"],
                    "cv_fp": metrics["confusion_matrix"]["false_positive"],
                }
            )

    test_rows: List[Dict[str, Any]] = []
    for model_key, tuned_item in test_output["tuned_test_results"].items():
        base_item = test_output["baseline_test_results"][model_key]
        for label, metrics in [
            ("Baseline (Default)", base_item["test_metrics"]),
            ("Tuned (GridSearchCV)", tuned_item["test_metrics"]),
        ]:
            cm = metrics["confusion_matrix"]
            test_rows.append(
                {
                    "model_key": model_key,
                    "display_name": tuned_item["display_name"],
                    "stage": label,
                    "test_accuracy": metrics["accuracy"],
                    "test_precision": metrics["precision"],
                    "test_recall": metrics["recall"],
                    "test_f1_score": metrics["f1_score"],
                    "test_roc_auc": metrics["roc_auc"],
                    "test_pr_auc": metrics.get("pr_auc"),
                    "test_weighted_cost": metrics["weighted_cost"],
                    "tn": cm["true_negative"],
                    "fp": cm["false_positive"],
                    "fn": cm["false_negative"],
                    "tp": cm["true_positive"],
                }
            )

    return pd.DataFrame(bt_rows), pd.DataFrame(test_rows)


def save_task03_charts(
    reports_dir: Path,
    baseline_vs_tuned_df: pd.DataFrame,
    test_comparison_df: pd.DataFrame,
    test_output: Dict[str, Any],
) -> Dict[str, str]:
    """Generate and save ROC curves, Precision-Recall curves, Confusion Matrices, and Model Comparison charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: Dict[str, str] = {}

    # 1. Multi-model ROC Curves (Tuned Models on Held-Out Test Set)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for model_key, cdata in test_output["curve_data"].items():
        ax.plot(
            cdata["fpr"],
            cdata["tpr"],
            linewidth=2.2,
            label=f"{cdata['display_name']} (AUC = {cdata['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Random Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Tuned Classifiers (Held-Out 20% Test Split)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = reports_dir / "roc_curves.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    saved["roc_curves"] = str(roc_path)

    # 2. Multi-model Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for model_key, cdata in test_output["curve_data"].items():
        ax.plot(
            cdata["recall_curve"],
            cdata["precision_curve"],
            linewidth=2.2,
            label=f"{cdata['display_name']} (PR-AUC = {cdata['pr_auc']:.3f})",
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Tuned Classifiers (Held-Out 20% Test Split)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    pr_path = reports_dir / "pr_curves.png"
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    saved["pr_curves"] = str(pr_path)

    # 3. Confusion Matrices Grid (Tuned Models on Test Set)
    tuned_items = list(test_output["tuned_test_results"].values())
    n_models = len(tuned_items)
    fig, axes = plt.subplots(1, n_models, figsize=(4.2 * n_models, 4.0))
    if n_models == 1:
        axes = [axes]
    for ax, item in zip(axes, tuned_items):
        cm = item["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm["true_negative"], cm["false_positive"]], [cm["false_negative"], cm["true_positive"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            ax=ax,
        )
        ax.set_title(item["display_name"], fontsize=10)
    plt.suptitle("Confusion Matrices — Tuned Classifiers (Test Split)", y=1.02)
    plt.tight_layout()
    cm_path = reports_dir / "confusion_matrices.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["confusion_matrices"] = str(cm_path)

    # 4. Baseline vs Tuned CV ROC-AUC & Test Weighted Cost Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        data=baseline_vs_tuned_df,
        x="display_name",
        y="cv_roc_auc",
        hue="stage",
        palette={"Baseline (Default)": "#94a3b8", "Tuned (GridSearchCV)": "#0f766e"},
        ax=axes[0],
    )
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("5-Fold CV ROC-AUC: Baseline vs. Tuned")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("CV ROC-AUC")
    axes[0].tick_params(axis="x", rotation=18)

    tuned_test_only = test_comparison_df[test_comparison_df["stage"] == "Tuned (GridSearchCV)"]
    sns.barplot(
        data=tuned_test_only,
        x="display_name",
        y="test_weighted_cost",
        color="#f59e0b",
        ax=axes[1],
    )
    axes[1].set_title("Held-Out Test Weighted Cost (5×FN + 1×FP, Lower is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Weighted Cost")
    axes[1].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    comp_path = reports_dir / "model_comparison_chart.png"
    fig.savefig(comp_path, dpi=150)
    plt.close(fig)
    saved["model_comparison_chart"] = str(comp_path)

    return saved
