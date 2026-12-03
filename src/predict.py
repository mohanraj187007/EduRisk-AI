"""
Inference & Decision Support Engine for Student Exam Risk Prediction System.

Orchestrates input validation, safety abstention, governance circuit breakers,
ML prediction, human-review triage, and explainable decision packet generation.
"""

import sys
import os
import json
from typing import Dict, Any, List, Union
import joblib
import pandas as pd
import numpy as np

from src.data_validation import load_config, DataValidator
from src.baseline import RuleBasedBaseline
from src.responsible_ai import AbstentionEngine, HumanReviewRouter, CircuitBreaker


class StudentRiskPredictor:
    """
    Responsible AI Inference Engine.
    Ensures safe, auditable, and human-supervised risk assessments.
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = load_config()
        self.config = config
        self.validator = DataValidator(config)
        self.baseline = RuleBasedBaseline.from_config(config)
        self.abstention_engine = AbstentionEngine(config)
        self.human_review_router = HumanReviewRouter(config)
        self.circuit_breaker = CircuitBreaker(config)

        self.threshold = config.get("governance", {}).get("classification_threshold", 0.50)
        self.feature_cols = config.get("data", {}).get("feature_columns", [])
        self.reports_dir = config.get("data", {}).get("reports_dir", "reports")

        # Load trained ML pipeline
        model_path = os.path.join(self.reports_dir, "model_pipeline.joblib")
        if os.path.exists(model_path):
            self.model_pipeline = joblib.load(model_path)
        else:
            self.model_pipeline = None

    def predict_student(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a single student record with safety checks, abstention, and triage.

        Parameters
        ----------
        record : Dict[str, Any]
            Student engagement data.

        Returns
        -------
        Dict[str, Any]
            Structured decision packet.
        """
        student_id = record.get("student_id", "ANONYMOUS")

        # 1. Safety Abstention Gate
        should_abstain, abstention_reason = self.abstention_engine.evaluate(record)
        if should_abstain:
            return {
                "student_id": student_id,
                "status": "ABSTAINED",
                "risk_prediction": None,
                "risk_probability": None,
                "model_used": "NONE",
                "recommended_action": "ESCALATE_TO_REGISTRAR_OR_ADVISOR",
                "human_review_required": True,
                "rationale": abstention_reason,
                "safety_notes": "Input data corrupted or out of range. Automated inference refused.",
            }

        # 2. Governance Fallback Gate (Circuit Breaker)
        if not self.circuit_breaker.is_ml_active() or self.model_pipeline is None:
            rule_pred, rule_rationale = self.baseline.predict_record(record)
            return {
                "student_id": student_id,
                "status": "COMPLETED_BASELINE_FALLBACK",
                "risk_prediction": int(rule_pred),
                "risk_probability": None,
                "model_used": "Non-ML Rule Baseline (Fallback)",
                "recommended_action": (
                    "INVITE_TO_OPTIONAL_TUTORING" if rule_pred == 1 else "STANDARD_ACADEMIC_PROGRESS"
                ),
                "human_review_required": False,
                "rationale": rule_rationale,
                "safety_notes": "ML pipeline disabled or unavailable. Operating under deterministic transparent baseline.",
            }

        # 3. Machine Learning Inference
        features_df = pd.DataFrame([{col: record.get(col, np.nan) for col in self.feature_cols}])
        prob_at_risk = float(self.model_pipeline.predict_proba(features_df)[0, 1])
        ml_prediction = int(prob_at_risk >= self.threshold)

        # 4. Human-in-the-Loop Review Triage
        triage_report = self.human_review_router.evaluate_triage(
            record=record, ml_prob=prob_at_risk, ml_pred=ml_prediction
        )

        action = (
            "HUMAN_ADVISOR_COMPREHENSIVE_REVIEW"
            if triage_report["requires_human_review"]
            else (
                "INVITE_TO_OPTIONAL_TUTORING"
                if ml_prediction == 1
                else "STANDARD_ACADEMIC_PROGRESS"
            )
        )

        rationale = (
            f"Estimated risk probability is {prob_at_risk:.1%} (Threshold: {self.threshold:.1%}). "
            f"Rule baseline prediction was {triage_report['rule_prediction']}."
        )

        return {
            "student_id": student_id,
            "status": "COMPLETED",
            "risk_prediction": ml_prediction,
            "risk_probability": round(prob_at_risk, 4),
            "model_used": "Scikit-Learn Logistic Regression Pipeline",
            "recommended_action": action,
            "human_review_required": triage_report["requires_human_review"],
            "review_reasons": triage_report["review_reasons"],
            "rationale": rationale,
            "safety_notes": (
                "Opt-in supportive triage only. No automated punitive or disciplinary action permitted."
            ),
        }


def run_sample_predictions():
    """Demonstrate end-to-end inference across diverse realistic and adversarial student profiles."""
    print("=" * 75)
    print("RESPONSIBLE AI: INFERENCE & DECISION SUPPORT DEMO")
    print("=" * 75)

    predictor = StudentRiskPredictor()

    test_profiles = [
        {
            "description": "Profile 1: Strong Engagement Student (Clear On-Track)",
            "data": {
                "student_id": "STU_9001",
                "attendance_percentage": 94.0,
                "previous_exam_score": 86.5,
                "assignment_completion_percentage": 98.0,
                "study_hours_per_week": 18.0,
                "support_sessions_attended": 1,
            },
        },
        {
            "description": "Profile 2: Highly At-Risk Student (Clear Support Need)",
            "data": {
                "student_id": "STU_9002",
                "attendance_percentage": 52.0,
                "previous_exam_score": 44.0,
                "assignment_completion_percentage": 40.0,
                "study_hours_per_week": 4.5,
                "support_sessions_attended": 0,
            },
        },
        {
            "description": "Profile 3: Borderline Student (Triggers Human Review Queue)",
            "data": {
                "student_id": "STU_9003",
                "attendance_percentage": 73.5,
                "previous_exam_score": 62.0,
                "assignment_completion_percentage": 76.0,
                "study_hours_per_week": 12.0,
                "support_sessions_attended": 3,
            },
        },
        {
            "description": "Profile 4: Corrupted / Out-of-Bounds Student (Triggers Safety Abstention)",
            "data": {
                "student_id": "STU_9004",
                "attendance_percentage": 145.0,  # Impossible physical attendance > 100%
                "previous_exam_score": -10.0,  # Negative exam score
                "assignment_completion_percentage": None,
                "study_hours_per_week": None,
                "support_sessions_attended": 2,
            },
        },
    ]

    for p in test_profiles:
        print(f"\n>>> {p['description']}")
        decision = predictor.predict_student(p["data"])
        print(f"  Status               : {decision['status']}")
        print(f"  Model Used           : {decision['model_used']}")
        print(f"  Predicted At-Risk    : {decision['risk_prediction']} (Prob: {decision['risk_probability']})")
        print(f"  Action               : {decision['recommended_action']}")
        print(f"  Human Review Needed  : {decision['human_review_required']}")
        print(f"  Rationale            : {decision['rationale']}")
        if decision.get("review_reasons"):
            print(f"  Review Triggers      : {decision['review_reasons']}")

    # 5. Demonstrate Governance Rollback
    print("\n>>> Profile 5: Governance Fallback Check (Breaker Tripped)")
    predictor.circuit_breaker.trip_breaker("Safety audit detected feature drift in attendance logs")
    fallback_decision = predictor.predict_student(test_profiles[1]["data"])
    print(f"  Status               : {fallback_decision['status']}")
    print(f"  Model Used           : {fallback_decision['model_used']}")
    print(f"  Predicted At-Risk    : {fallback_decision['risk_prediction']}")
    print(f"  Rationale            : {fallback_decision['rationale']}")
    print("=" * 75)


if __name__ == "__main__":
    run_sample_predictions()
    sys.exit(0)
