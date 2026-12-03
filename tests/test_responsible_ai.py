"""
Unit Tests for Responsible AI Governance Modules:
Abstention Engine, Human Review Router, Fairness Auditing, Drift Detection, and Circuit Breaker.
"""

import pytest
import numpy as np
import pandas as pd

from src.responsible_ai import (
    AbstentionEngine,
    HumanReviewRouter,
    SubgroupFairnessAuditor,
    DistributionShiftDetector,
    CircuitBreaker,
)
from src.data_validation import load_config


@pytest.fixture
def sample_config():
    return load_config()


def test_abstention_on_safe_record(sample_config):
    engine = AbstentionEngine(sample_config)
    safe_record = {
        "attendance_percentage": 85.0,
        "previous_exam_score": 75.0,
        "assignment_completion_percentage": 80.0,
        "study_hours_per_week": 14.0,
        "support_sessions_attended": 2,
    }
    should_abstain, reason = engine.evaluate(safe_record)
    assert should_abstain is False
    assert reason is None


def test_abstention_on_out_of_bounds_record(sample_config):
    engine = AbstentionEngine(sample_config)
    corrupted_record = {
        "attendance_percentage": -15.0,  # Invalid negative percentage
        "previous_exam_score": 75.0,
        "assignment_completion_percentage": 80.0,
        "study_hours_per_week": 14.0,
        "support_sessions_attended": 2,
    }
    should_abstain, reason = engine.evaluate(corrupted_record)
    assert should_abstain is True
    assert "ABSTAIN" in reason
    assert "below valid minimum" in reason


def test_abstention_on_excessive_missingness(sample_config):
    engine = AbstentionEngine(sample_config)
    sparse_record = {
        "attendance_percentage": 80.0,
        "previous_exam_score": 70.0,
        "assignment_completion_percentage": None,
        "study_hours_per_week": None,
        "support_sessions_attended": None,  # 3 missing features > max allowed 2
    }
    should_abstain, reason = engine.evaluate(sparse_record)
    assert should_abstain is True
    assert "Too many missing features" in reason


def test_human_review_router_borderline_probability(sample_config):
    router = HumanReviewRouter(sample_config)
    record = {
        "attendance_percentage": 82.0,
        "previous_exam_score": 70.0,
        "assignment_completion_percentage": 85.0,
        "study_hours_per_week": 12.0,
        "support_sessions_attended": 2,
    }
    # Probability in uncertainty margin [0.40, 0.60]
    triage = router.evaluate_triage(record, ml_prob=0.48, ml_pred=0)
    assert triage["requires_human_review"] is True
    assert triage["suggested_action"] == "ROUTE_TO_HUMAN_ADVISOR"
    assert any("uncertainty interval" in r for r in triage["review_reasons"])


def test_human_review_router_model_rule_conflict(sample_config):
    router = HumanReviewRouter(sample_config)
    # Student has low attendance (rule would flag as 1), but ML probability is 0.25 (ml_pred=0)
    record = {
        "attendance_percentage": 68.0,
        "previous_exam_score": 85.0,
        "assignment_completion_percentage": 80.0,
        "study_hours_per_week": 15.0,
        "support_sessions_attended": 2,
    }
    triage = router.evaluate_triage(record, ml_prob=0.25, ml_pred=0)
    assert triage["requires_human_review"] is True
    assert any("Model/Baseline Conflict" in r for r in triage["review_reasons"])


def test_subgroup_fairness_auditor():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0, 1, 0, 1, 0])
    subgroups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    audit = SubgroupFairnessAuditor.audit_subgroup_parity(
        y_true, y_pred, subgroups, group_names=["Cohort_A", "Cohort_B"]
    )
    assert "group_metrics" in audit
    assert "disparate_impact_ratios" in audit
    assert "equal_opportunity_difference" in audit
    assert "responsible_ai_disclaimer" in audit
    assert isinstance(audit["four_fifths_rule_compliant"], bool)


def test_distribution_shift_detector():
    np.random.seed(42)
    ref_df = pd.DataFrame(
        {
            "attendance_percentage": np.random.normal(80, 10, 200),
            "previous_exam_score": np.random.normal(70, 10, 200),
        }
    )

    # Identical distribution -> no drift
    same_df = pd.DataFrame(
        {
            "attendance_percentage": np.random.normal(80, 10, 200),
            "previous_exam_score": np.random.normal(70, 10, 200),
        }
    )
    detector = DistributionShiftDetector(ref_df, alpha=0.01)
    report_no_drift = detector.check_drift(same_df)
    assert report_no_drift["overall_drift_alarm"] is False

    # Heavily shifted distribution -> drift detected
    shifted_df = pd.DataFrame(
        {
            "attendance_percentage": np.random.normal(45, 10, 200),  # Dramatic shift
            "previous_exam_score": np.random.normal(70, 10, 200),
        }
    )
    report_drift = detector.check_drift(shifted_df)
    assert report_drift["overall_drift_alarm"] is True
    assert report_drift["feature_details"]["attendance_percentage"]["drift_detected"] is True


def test_circuit_breaker(sample_config):
    breaker = CircuitBreaker(sample_config)
    assert breaker.is_ml_active() is True
    breaker.trip_breaker("Safety test emergency trip")
    assert breaker.is_ml_active() is False
