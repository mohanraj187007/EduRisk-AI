"""
Unit Tests for Data Validation and Schema Constraints.
"""

import pytest
import pandas as pd
import numpy as np

from src.data_validation import DataValidator, load_config


@pytest.fixture
def sample_config():
    return load_config()


@pytest.fixture
def valid_dataframe():
    return pd.DataFrame(
        {
            "student_id": ["STU_1001", "STU_1002", "STU_1003"],
            "attendance_percentage": [85.0, 60.0, 95.0],
            "previous_exam_score": [72.0, 50.0, 88.0],
            "assignment_completion_percentage": [90.0, 65.0, 100.0],
            "study_hours_per_week": [15.0, 8.0, 20.0],
            "support_sessions_attended": [2, 0, 4],
            "exam_outcome": [0, 1, 0],
        }
    )


def test_valid_dataset_passes(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    report = validator.validate_dataset(valid_dataframe, is_training=True)
    assert report["is_valid"] is True
    assert len(report["errors"]) == 0
    assert report["row_count"] == 3


def test_missing_required_column_fails(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    df_missing = valid_dataframe.drop(columns=["attendance_percentage"])
    report = validator.validate_dataset(df_missing, is_training=True)
    assert report["is_valid"] is False
    assert any("Missing required columns" in err for err in report["errors"])


def test_out_of_bounds_value_fails(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    df_invalid = valid_dataframe.copy()
    df_invalid.loc[0, "attendance_percentage"] = 150.0  # Above 100%
    report = validator.validate_dataset(df_invalid, is_training=True)
    assert report["is_valid"] is False
    assert any("range violation" in err for err in report["errors"])


def test_negative_score_fails(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    df_invalid = valid_dataframe.copy()
    df_invalid.loc[1, "previous_exam_score"] = -5.0
    report = validator.validate_dataset(df_invalid, is_training=True)
    assert report["is_valid"] is False
    assert any("range violation" in err for err in report["errors"])


def test_duplicate_student_id_fails(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    df_dup = valid_dataframe.copy()
    df_dup.loc[1, "student_id"] = "STU_1001"  # Duplicate of row 0
    report = validator.validate_dataset(df_dup, is_training=True)
    assert report["is_valid"] is False
    assert any("duplicate student ID" in err for err in report["errors"])


def test_invalid_target_category_fails(sample_config, valid_dataframe):
    validator = DataValidator(sample_config)
    df_invalid = valid_dataframe.copy()
    df_invalid.loc[0, "exam_outcome"] = 2  # Not in {0, 1}
    report = validator.validate_dataset(df_invalid, is_training=True)
    assert report["is_valid"] is False
    assert any("invalid categories" in err for err in report["errors"])


def test_single_record_validation(sample_config):
    validator = DataValidator(sample_config)

    # Valid record
    valid_rec = {
        "attendance_percentage": 80.0,
        "previous_exam_score": 70.0,
        "assignment_completion_percentage": 85.0,
        "study_hours_per_week": 12.0,
        "support_sessions_attended": 2,
    }
    is_valid, errors = validator.validate_single_record(valid_rec)
    assert is_valid is True
    assert len(errors) == 0

    # Invalid record (out of bounds)
    invalid_rec = valid_rec.copy()
    invalid_rec["study_hours_per_week"] = 120.0  # Max allowed is 60
    is_valid, errors = validator.validate_single_record(invalid_rec)
    assert is_valid is False
    assert any("exceeds valid maximum" in e for e in errors)
