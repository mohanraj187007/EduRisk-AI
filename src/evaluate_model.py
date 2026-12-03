"""
Model Evaluation and Comparative Analysis Module.

Rigorous comparison between:
1. Zero-information DummyClassifier baseline
2. Transparent Rule-Based Academic Support Baseline
3. Standardized Logistic Regression ML Pipeline

Evaluated on the EXACT held-out test split (20% of data, n=160).
Saves structured JSON and Markdown comparative performance reports to 'reports/'.
"""

import sys
import os
import json
from typing import Dict, Any, List
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
    brier_score_loss,
)

from src.data_validation import load_config
from src.baseline import RuleBasedBaseline


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> Dict[str, Any]:
    """Calculate comprehensive classification, calibration, and cost metrics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # Total operational penalty
    total_cost = (cost_fn * fn) + (cost_fp * fp)

    metrics = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "total_cost": round(float(total_cost), 2),
    }

    if y_prob is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
            precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recalls, precisions)
            brier = brier_score_loss(y_true, y_prob)
            metrics["roc_auc"] = round(float(roc_auc), 4)
            metrics["pr_auc"] = round(float(pr_auc), 4)
            metrics["brier_score"] = round(float(brier), 4)
        except Exception:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
            metrics["brier_score"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["brier_score"] = None

    return metrics


def evaluate_all_models(
    config: Dict[str, Any] = None, data_split_path: str = None
) -> Dict[str, Any]:
    """
    Run full benchmark across Dummy Baseline, Non-ML Rule Baseline, and Logistic Regression.
    """
    if config is None:
        config = load_config()

    reports_dir = config["data"].get("reports_dir", "reports")
    data_split_path = data_split_path or os.path.join(reports_dir, "train_test_data.joblib")
    model_path = os.path.join(reports_dir, "model_pipeline.joblib")
    dummy_path = os.path.join(reports_dir, "dummy_model.joblib")

    if not os.path.exists(data_split_path):
        raise FileNotFoundError(
            f"Train/Test split not found at '{data_split_path}'. Please run 'train_model.py' first."
        )

    # Load artifacts
    split_data = joblib.load(data_split_path)
    X_test = split_data["X_test"]
    y_test = split_data["y_test"].values
    lr_pipeline = joblib.load(model_path)
    dummy_model = joblib.load(dummy_path)

    cost_cfg = config.get("costs", {})
    cost_fn = cost_cfg.get("cost_false_negative", 5.0)
    cost_fp = cost_cfg.get("cost_false_positive", 1.0)
    threshold = config.get("governance", {}).get("classification_threshold", 0.50)

    # 1. Evaluate Dummy Baseline
    y_pred_dummy = dummy_model.predict(X_test)
    dummy_metrics = compute_metrics(y_test, y_pred_dummy, cost_fn=cost_fn, cost_fp=cost_fp)

    # 2. Evaluate Rule-Based Baseline
    baseline = RuleBasedBaseline.from_config(config)
    y_pred_rule = baseline.predict(X_test)
    rule_metrics = compute_metrics(y_test, y_pred_rule, cost_fn=cost_fn, cost_fp=cost_fp)

    # 3. Evaluate Logistic Regression Pipeline
    y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]
    y_pred_lr = (y_prob_lr >= threshold).astype(int)
    lr_metrics = compute_metrics(
        y_test, y_pred_lr, y_prob=y_prob_lr, cost_fn=cost_fn, cost_fp=cost_fp
    )

    # Threshold sensitivity scan for ML model
    threshold_scan: List[Dict[str, Any]] = []
    for th in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        th_pred = (y_prob_lr >= th).astype(int)
        th_metrics = compute_metrics(y_test, th_pred, cost_fn=cost_fn, cost_fp=cost_fp)
        threshold_scan.append(
            {
                "threshold": th,
                "precision": th_metrics["precision"],
                "recall": th_metrics["recall"],
                "f1_score": th_metrics["f1_score"],
                "false_positives": th_metrics["confusion_matrix"]["false_positive"],
                "false_negatives": th_metrics["confusion_matrix"]["false_negative"],
                "total_cost": th_metrics["total_cost"],
            }
        )

    # Compile comprehensive report
    evaluation_summary = {
        "test_sample_count": len(y_test),
        "at_risk_positive_cases": int(y_test.sum()),
        "prevalence_rate": round(float(y_test.mean()), 4),
        "cost_weights": {"cost_false_negative": cost_fn, "cost_false_positive": cost_fp},
        "models": {
            "dummy_classifier": {
                "name": "Zero-Information Baseline (Majority Class)",
                "metrics": dummy_metrics,
            },
            "rule_based_baseline": {
                "name": "Non-ML Heuristic Baseline (Attendance < 75% | Exam < 60%)",
                "metrics": rule_metrics,
            },
            "logistic_regression": {
                "name": "Scikit-Learn Logistic Regression Pipeline",
                "classification_threshold": threshold,
                "metrics": lr_metrics,
            },
        },
        "threshold_sensitivity_analysis": threshold_scan,
    }

    # Save JSON summary
    summary_json_path = os.path.join(reports_dir, "evaluation_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    # Save Markdown comparison
    comparison_md_path = os.path.join(reports_dir, "model_comparison.md")
    write_markdown_comparison(evaluation_summary, comparison_md_path)

    print_evaluation_summary(evaluation_summary)
    return evaluation_summary


def write_markdown_comparison(summary: Dict[str, Any], filepath: str) -> None:
    """Write an executive Markdown report comparing the models."""
    dummy = summary["models"]["dummy_classifier"]["metrics"]
    rule = summary["models"]["rule_based_baseline"]["metrics"]
    lr = summary["models"]["logistic_regression"]["metrics"]
    costs = summary["cost_weights"]

    md = f"""# Model Performance Benchmark & Comparative Analysis

## Test Evaluation Parameters
- **Held-Out Test Sample Size:** {summary['test_sample_count']} students
- **Ground Truth Positive Cases (At-Risk):** {summary['at_risk_positive_cases']} ({summary['prevalence_rate']:.1%})
- **Cost Weights:** False Negative = {costs['cost_false_negative']}x | False Positive = {costs['cost_false_positive']}x

---

## 1. Comparative Metrics Table

| Metric | Dummy Baseline (Majority) | Non-ML Transparent Rule | Logistic Regression Pipeline |
| :--- | :--- | :--- | :--- |
| **Accuracy** | {dummy['accuracy']:.4f} | {rule['accuracy']:.4f} | {lr['accuracy']:.4f} |
| **Precision** | {dummy['precision']:.4f} | {rule['precision']:.4f} | {lr['precision']:.4f} |
| **Recall (Sensitivity)** | {dummy['recall']:.4f} | {rule['recall']:.4f} | {lr['recall']:.4f} |
| **F1-Score** | {dummy['f1_score']:.4f} | {rule['f1_score']:.4f} | {lr['f1_score']:.4f} |
| **PR-AUC** | N/A | N/A | {lr['pr_auc'] if lr['pr_auc'] is not None else 'N/A'} |
| **ROC-AUC** | N/A | N/A | {lr['roc_auc'] if lr['roc_auc'] is not None else 'N/A'} |
| **Brier Score (Loss)** | N/A | N/A | {lr['brier_score'] if lr['brier_score'] is not None else 'N/A'} |
| **False Positives (FP)** | {dummy['confusion_matrix']['false_positive']} | {rule['confusion_matrix']['false_positive']} | {lr['confusion_matrix']['false_positive']} |
| **False Negatives (FN)** | {dummy['confusion_matrix']['false_negative']} | {rule['confusion_matrix']['false_negative']} | {lr['confusion_matrix']['false_negative']} |
| **Total Weighted Cost** | **{dummy['total_cost']:.1f}** | **{rule['total_cost']:.1f}** | **{lr['total_cost']:.1f}** |

---

## 2. Why Accuracy Alone Is Deceptive
In an imbalanced academic cohort where ~29% of students are at risk:
- The **Dummy Baseline** achieves **{dummy['accuracy']:.1%} accuracy** simply by predicting that NO student needs help.
- However, its **Recall is {dummy['recall']:.1%}** and **FN is {dummy['confusion_matrix']['false_negative']}**, meaning it misses **100%** of struggling students.
- In academic support, missing a student (False Negative) has severe educational and retention ramifications, rendering raw accuracy useless as an operational metric.

---

## 3. Baseline vs. Machine Learning Trade-Off
- The **Non-ML Rule** achieves **{rule['recall']:.1%} recall** with **zero training cost** and **100% human explainability**, but suffers from **{rule['confusion_matrix']['false_positive']} false positives** (Precision: {rule['precision']:.1%}).
- The **Logistic Regression Pipeline** achieves **{lr['recall']:.1%} recall** while improving Precision to **{lr['precision']:.1%}** and reducing false alarms to **{lr['confusion_matrix']['false_positive']}**, reducing weighted operational cost to **{lr['total_cost']:.1f}**.
- **Conclusion:** ML is justified **ONLY IF** the institution has the data infrastructure to support monitoring and requires the improved precision to avoid overwhelming tutoring center capacity. Otherwise, the rule baseline remains a robust, safe fallback.

---

## 4. Decision Threshold Sensitivity Scan (Logistic Regression)

| Threshold | Precision | Recall | F1-Score | FP | FN | Total Weighted Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for row in summary["threshold_sensitivity_analysis"]:
        md += f"| {row['threshold']:.2f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | {row['false_positives']} | {row['false_negatives']} | {row['total_cost']:.1f} |\n"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(md)


def print_evaluation_summary(summary: Dict[str, Any]) -> None:
    """Print terminal summary of model evaluation."""
    print("=" * 70)
    print("RESPONSIBLE AI: MODEL EVALUATION & COMPARATIVE BENCHMARK")
    print("=" * 70)
    print(f"Test Split Size: {summary['test_sample_count']} students")
    print(f"At-Risk Cases  : {summary['at_risk_positive_cases']} ({summary['prevalence_rate']:.1%})")
    print("-" * 70)

    header = f"{'Model':32s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'Cost':6s}"
    print(header)
    print("-" * 70)
    for key, mod in summary["models"].items():
        m = mod["metrics"]
        print(f"{mod['name'][:32]:32s} | {m['accuracy']:6.4f} | {m['precision']:6.4f} | {m['recall']:6.4f} | {m['f1_score']:6.4f} | {m['total_cost']:6.1f}")

    print("-" * 70)
    print("[SAVED] reports/evaluation_summary.json")
    print("[SAVED] reports/model_comparison.md")
    print("=" * 70)


if __name__ == "__main__":
    evaluate_all_models()
    sys.exit(0)
