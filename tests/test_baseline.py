"""
Unit Tests for Transparent Non-ML Rule Baseline.
"""

import pytest
import pandas as pd
import numpy as np

from src.baseline import RuleBasedBaseline
from src.data_validation import load_config


@pytest.fixture
def baseline_model():
    return RuleBasedBaseline(attendance_threshold=75.0, previous_exam_score_threshold=60.0)


def test_baseline_flag_on_low_attendance(baseline_model):
    record = {"attendance_percentage": 70.0, "previous_exam_score": 85.0}
    pred, reason = baseline_model.predict_record(record)
    assert pred == 1
    assert "Attendance (70.0%) < 75.0%" in reason


def test_baseline_flag_on_low_previous_score(baseline_model):
    record = {"attendance_percentage": 90.0, "previous_exam_score": 55.0}
    pred, reason = baseline_model.predict_record(record)
    assert pred == 1
    assert "Previous exam score (55.0) < 60.0" in reason


def test_baseline_flag_on_both_failing(baseline_model):
    record = {"attendance_percentage": 50.0, "previous_exam_score": 45.0}
    pred, reason = baseline_model.predict_record(record)
    assert pred == 1
    assert "Attendance" in reason and "Previous exam score" in reason


def test_baseline_on_track(baseline_model):
    record = {"attendance_percentage": 88.0, "previous_exam_score": 75.0}
    pred, reason = baseline_model.predict_record(record)
    assert pred == 0
    assert "On-track" in reason


def test_vectorized_predict_consistency(baseline_model):
    df = pd.DataFrame(
        {
            "attendance_percentage": [70.0, 90.0, 50.0, 88.0],
            "previous_exam_score": [85.0, 55.0, 45.0, 75.0],
        }
    )
    preds = baseline_model.predict(df)
    assert list(preds) == [1, 1, 1, 0]


def test_baseline_evaluate(baseline_model):
    df = pd.DataFrame(
        {
            "attendance_percentage": [70.0, 90.0, 50.0, 88.0],
            "previous_exam_score": [85.0, 55.0, 45.0, 75.0],
            "exam_outcome": [1, 0, 1, 0],
        }
    )
    report = baseline_model.evaluate(df, target_col="exam_outcome")
    assert report["sample_count"] == 4
    assert 0.0 <= report["accuracy"] <= 1.0
    assert 0.0 <= report["recall"] <= 1.0
    assert 0.0 <= report["precision"] <= 1.0
    assert "confusion_matrix" in report
    assert report["confusion_matrix"]["true_positive"] == 2
    assert report["confusion_matrix"]["false_positive"] == 1
