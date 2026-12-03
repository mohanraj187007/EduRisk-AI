"""
Non-ML Rule-Based Baseline Classifier.

Implements transparent, deterministic, and auditable academic support heuristics
based on core attendance and previous examination score thresholds.

WHY THIS BASELINE MATTERS IN RESPONSIBLE AI:
1. Zero training overhead, completely deterministic, zero carbon/compute footprint.
2. 100% human-explainable: every flagged student can be told the exact transparent reason
   (e.g., "Attendance fell below 75% or prior exam was below 60%").
3. Serves as the mandatory benchmark: an ML model should only be deployed if it
   demonstrates statistically meaningful and operationally justifiable gains over this rule.
4. Serves as the automatic rollback fallback if the ML system experiences drift or safety alarms.
"""

import sys
import os
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

from src.data_validation import load_config


class RuleBasedBaseline:
    """
    Transparent Academic Rule Classifier.

    Rules:
      Flag student as At-Risk (1) if:
        attendance_percentage < attendance_threshold OR
        previous_exam_score < previous_exam_score_threshold
      Otherwise On-Track (0).
    """

    def __init__(self, attendance_threshold: float = 75.0, previous_exam_score_threshold: float = 60.0):
        self.attendance_threshold = attendance_threshold
        self.previous_exam_score_threshold = previous_exam_score_threshold

    @classmethod
    def from_config(cls, config: Dict[str, Any] = None) -> "RuleBasedBaseline":
        if config is None:
            config = load_config()
        rules = config.get("baseline_rules", {})
        att_th = rules.get("attendance_threshold", 75.0)
        exam_th = rules.get("previous_exam_score_threshold", 60.0)
        return cls(attendance_threshold=att_th, previous_exam_score_threshold=exam_th)

    def predict_record(self, record: Dict[str, Any]) -> Tuple[int, str]:
        """
        Predict risk for a single record with human-readable rationale.

        Returns
        -------
        Tuple[int, str]
            (prediction, rationale)
        """
        att = record.get("attendance_percentage")
        score = record.get("previous_exam_score")

        reasons = []
        if att is not None and not pd.isna(att) and float(att) < self.attendance_threshold:
            reasons.append(f"Attendance ({float(att):.1f}%) < {self.attendance_threshold}%")
        if score is not None and not pd.isna(score) and float(score) < self.previous_exam_score_threshold:
            reasons.append(f"Previous exam score ({float(score):.1f}) < {self.previous_exam_score_threshold}")

        if reasons:
            return 1, "Flagged via rule: " + " AND/OR ".join(reasons)
        return 0, f"On-track: Attendance >= {self.attendance_threshold}% and Prior Exam >= {self.previous_exam_score_threshold}"

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized batch prediction."""
        condition = (
            (df["attendance_percentage"] < self.attendance_threshold)
            | (df["previous_exam_score"] < self.previous_exam_score_threshold)
        )
        return condition.astype(int).values

    def evaluate(self, df: pd.DataFrame, target_col: str = "exam_outcome") -> Dict[str, Any]:
        """Evaluate baseline heuristic against ground truth labels."""
        y_true = df[target_col].values
        y_pred = self.predict(df)

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        # False positive rate & False negative rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        return {
            "model_type": "Transparent Non-ML Baseline",
            "rule_description": f"Flagged if Attendance < {self.attendance_threshold}% OR Prior Exam < {self.previous_exam_score_threshold}",
            "sample_count": len(df),
            "accuracy": round(float(acc), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "fpr": round(float(fpr), 4),
            "fnr": round(float(fnr), 4),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            },
        }


def run_baseline_evaluation(csv_path: str = "data/sample_students.csv") -> Dict[str, Any]:
    """CLI runner function for non-ML baseline evaluation."""
    print("=" * 70)
    print("NON-ML TRANSPARENT BASELINE EVALUATION")
    print("=" * 70)

    config = load_config()
    resolved_path = csv_path or config["data"]["raw_csv_path"]
    df = pd.read_csv(resolved_path)

    baseline = RuleBasedBaseline.from_config(config)
    results = baseline.evaluate(df, target_col=config["data"]["target_column"])

    print(f"Rule Applied : {results['rule_description']}")
    print(f"Total Samples: {results['sample_count']}")
    print("-" * 70)
    print(f"Accuracy     : {results['accuracy']:.4f}")
    print(f"Precision    : {results['precision']:.4f}")
    print(f"Recall       : {results['recall']:.4f}")
    print(f"F1-Score     : {results['f1_score']:.4f}")
    print(f"FPR          : {results['fpr']:.4f} (False Alarm Rate)")
    print(f"FNR          : {results['fnr']:.4f} (Miss Rate)")
    print("-" * 70)
    cm = results["confusion_matrix"]
    print("Confusion Matrix:")
    print(f"  [TN={cm['true_negative']:3d} | FP={cm['false_positive']:3d}]")
    print(f"  [FN={cm['false_negative']:3d} | TP={cm['true_positive']:3d}]")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run_baseline_evaluation()
    sys.exit(0)
