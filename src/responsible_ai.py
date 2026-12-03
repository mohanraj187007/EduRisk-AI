"""
Responsible AI Module for Student Exam Risk Prediction System.

Implements core governance mechanisms:
1. Subgroup Fairness & Disparate Impact Auditing
2. Abstention Engine (Refusal to predict on out-of-bounds or corrupted inputs)
3. Human-in-the-Loop Review Queue (Triage for high-uncertainty predictions)
4. Distribution Drift Detector (Kolmogorov-Smirnov two-sample testing)
5. Safety Circuit Breaker & Automatic Rollback to Non-ML Baseline

ETHICAL MANDATE:
No algorithmic output directly inflicts punitive action or denies academic opportunities.
All outputs serve strictly as opt-in triage recommendations for human academic advisors.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_validation import load_config, DataValidator
from src.baseline import RuleBasedBaseline


class AbstentionEngine:
    """
    Abstains from predicting when inputs are unsafe, corrupted, or out-of-distribution.
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = load_config()
        self.config = config
        self.validator = DataValidator(config)
        self.max_missing = config.get("governance", {}).get("max_allowed_missing_features", 2)

    def evaluate(self, record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        Determine if the system should abstain from making an automated prediction.

        Returns
        -------
        Tuple[bool, Optional[str]]
            (should_abstain, abstention_reason)
        """
        is_valid, errors = self.validator.validate_single_record(record)
        if not is_valid:
            return True, f"ABSTAIN: Input failed validation constraints: {'; '.join(errors)}"

        # Safe for inference
        return False, None


class HumanReviewRouter:
    """
    Routes ambiguous, borderline, or conflicting cases to the Human Academic Review Queue.
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = load_config()
        gov = config.get("governance", {})
        self.lower_th = gov.get("human_review_lower_threshold", 0.40)
        self.upper_th = gov.get("human_review_upper_threshold", 0.60)
        self.baseline = RuleBasedBaseline.from_config(config)

    def evaluate_triage(
        self, record: Dict[str, Any], ml_prob: float, ml_pred: int
    ) -> Dict[str, Any]:
        """
        Evaluate whether prediction requires human counselor triage.

        Triggers:
        1. Prediction probability lies in high-uncertainty zone [0.40, 0.60]
        2. Strong disagreement between ML model and Rule-Based Baseline
        """
        rule_pred, rule_rationale = self.baseline.predict_record(record)
        reasons = []

        is_borderline = self.lower_th <= ml_prob <= self.upper_th
        if is_borderline:
            reasons.append(
                f"Prediction probability ({ml_prob:.3f}) falls in the uncertainty interval [{self.lower_th}, {self.upper_th}]."
            )

        has_conflict = rule_pred != ml_pred
        if has_conflict:
            reasons.append(
                f"Model/Baseline Conflict: ML predicted {ml_pred} (prob={ml_prob:.3f}) while Rule Baseline predicted {rule_pred} ({rule_rationale})."
            )

        requires_review = is_borderline or has_conflict
        return {
            "requires_human_review": requires_review,
            "review_reasons": reasons,
            "rule_prediction": rule_pred,
            "rule_rationale": rule_rationale,
            "suggested_action": "ROUTE_TO_HUMAN_ADVISOR" if requires_review else "DIRECT_TIER_NOTIFICATION",
        }


class SubgroupFairnessAuditor:
    """
    Audits model parity and disparate impact across student demographic or engagement cohorts.
    """

    @staticmethod
    def audit_subgroup_parity(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subgroups: np.ndarray,
        group_names: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Compute selection rates, recall (TPR), and disparate impact across subgroups.
        """
        unique_groups = np.unique(subgroups)
        audit_results: Dict[str, Any] = {}
        selection_rates = {}
        tpr_rates = {}

        for g in unique_groups:
            name = str(g) if group_names is None else group_names[int(g)]
            mask = subgroups == g
            g_y_true = y_true[mask]
            g_y_pred = y_pred[mask]

            n = len(g_y_true)
            selection_rate = float(np.mean(g_y_pred)) if n > 0 else 0.0
            selection_rates[name] = selection_rate

            positives = (g_y_true == 1).sum()
            tpr = float((g_y_pred[g_y_true == 1] == 1).sum() / positives) if positives > 0 else 0.0
            tpr_rates[name] = tpr

            audit_results[name] = {
                "sample_count": n,
                "selection_rate": round(selection_rate, 4),
                "true_positive_rate": round(tpr, 4),
                "actual_prevalence": round(float(np.mean(g_y_true)), 4) if n > 0 else 0.0,
            }

        # Disparate Impact Ratio (DIR) relative to highest selection rate
        max_rate = max(selection_rates.values()) if selection_rates else 1.0
        disparate_impact_ratios = {
            k: round(v / max_rate, 4) if max_rate > 0 else 1.0 for k, v in selection_rates.items()
        }

        # Equal opportunity max absolute difference
        tpr_values = list(tpr_rates.values())
        max_eod = (
            round(float(max(tpr_values) - min(tpr_values)), 4) if len(tpr_values) > 1 else 0.0
        )

        return {
            "group_metrics": audit_results,
            "disparate_impact_ratios": disparate_impact_ratios,
            "equal_opportunity_difference": max_eod,
            "four_fifths_rule_compliant": all(v >= 0.80 for v in disparate_impact_ratios.values()),
            "responsible_ai_disclaimer": (
                "Synthetic cohort audit only. In real educational deployments, parity tests on historical "
                "data do not guarantee absence of systemic bias or stereotyping."
            ),
        }


class DistributionShiftDetector:
    """
    Detects covariate drift between baseline reference data and incoming inference batches.
    """

    def __init__(self, reference_df: pd.DataFrame, alpha: float = 0.01):
        self.reference_df = reference_df
        self.alpha = alpha

    def check_drift(
        self, incoming_df: pd.DataFrame, features: List[str] = None
    ) -> Dict[str, Any]:
        """
        Run two-sample Kolmogorov-Smirnov test across continuous numerical features.
        """
        if features is None:
            features = [
                c
                for c in self.reference_df.columns
                if c in incoming_df.columns and np.issubdtype(self.reference_df[c].dtype, np.number)
            ]

        drift_report = {}
        drift_detected_count = 0

        for col in features:
            ref_vals = self.reference_df[col].dropna().values
            inc_vals = incoming_df[col].dropna().values

            if len(ref_vals) < 10 or len(inc_vals) < 10:
                continue

            stat, p_val = ks_2samp(ref_vals, inc_vals)
            has_drifted = bool(p_val < self.alpha)
            if has_drifted:
                drift_detected_count += 1

            drift_report[col] = {
                "ks_statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 5),
                "drift_detected": has_drifted,
            }

        return {
            "overall_drift_alarm": drift_detected_count > 0,
            "drifted_features_count": drift_detected_count,
            "feature_details": drift_report,
            "significance_threshold_alpha": self.alpha,
        }


class CircuitBreaker:
    """
    Emergency governance circuit breaker.
    Automatically disables ML and enforces non-ML rule fallback if alarms trip.
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = load_config()
        self.config = config
        self.ml_enabled = config.get("governance", {}).get("ml_enabled", True)

    def is_ml_active(self) -> bool:
        """Check if ML is operationally authorized."""
        return bool(self.ml_enabled)

    def trip_breaker(self, reason: str) -> None:
        """Manually or programmatically trip the breaker to force non-ML fallback."""
        self.ml_enabled = False
        print(f"[CIRCUIT BREAKER TRIPPED] ML disabled. Falling back to Rule Baseline. Reason: {reason}")
