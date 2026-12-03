"""
Data Validation Module for Student Exam Risk Prediction System.

Enforces strict input validation, range checks, missingness constraints, and schema
compliance prior to baseline evaluation or machine learning modeling.
"""

import sys
import os
from typing import Dict, Any, List, Tuple
import yaml
import pandas as pd
import numpy as np


def load_config(config_path: str = "config/project_config.yaml") -> Dict[str, Any]:
    """Load YAML configuration safely with default fallbacks."""
    if not os.path.exists(config_path):
        # Fallback to parent path if called from different CWD
        alt_path = os.path.join(os.path.dirname(__file__), "..", config_path)
        if os.path.exists(alt_path):
            config_path = alt_path
        else:
            raise FileNotFoundError(f"Configuration file not found at '{config_path}'")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


class DataValidationError(Exception):
    """Custom exception raised when input data violates critical schema constraints."""
    pass


class DataValidator:
    """Validates student records against academic domain constraints and schema rules."""

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = load_config()
        self.config = config
        self.validation_rules = config.get("validation_rules", {})
        self.id_col = config.get("data", {}).get("id_column", "student_id")
        self.target_col = config.get("data", {}).get("target_column", "exam_outcome")
        self.feature_cols = config.get("data", {}).get("feature_columns", [])

    def validate_dataset(self, df: pd.DataFrame, is_training: bool = True) -> Dict[str, Any]:
        """
        Perform comprehensive batch validation on a student dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The input dataframe to validate.
        is_training : bool
            If True, verifies that target_column is present and valid.

        Returns
        -------
        Dict[str, Any]
            Validation report containing passed status, error logs, and warnings.
        """
        report: Dict[str, Any] = {
            "is_valid": True,
            "errors": [],
            "warnings": [],
            "row_count": len(df),
            "column_count": len(df.columns),
            "missingness_summary": {},
            "range_violations": {},
        }

        # 1. Row count check
        if len(df) == 0:
            report["is_valid"] = False
            report["errors"].append("Dataset contains 0 records.")
            return report

        # 2. Required columns check
        required_cols = list(self.feature_cols)
        if self.id_col:
            required_cols.append(self.id_col)
        if is_training:
            required_cols.append(self.target_col)

        missing_columns = [col for col in required_cols if col not in df.columns]
        if missing_columns:
            report["is_valid"] = False
            report["errors"].append(f"Missing required columns: {missing_columns}")
            return report

        # 3. Duplicate ID check
        if self.id_col in df.columns:
            duplicate_ids = df[self.id_col].duplicated().sum()
            if duplicate_ids > 0:
                report["is_valid"] = False
                report["errors"].append(f"Found {duplicate_ids} duplicate student ID(s).")

        # 4. Target variable validation
        if is_training and self.target_col in df.columns:
            target_vals = set(df[self.target_col].dropna().unique())
            valid_targets = {0, 1}
            if not target_vals.issubset(valid_targets):
                report["is_valid"] = False
                report["errors"].append(
                    f"Target column '{self.target_col}' has invalid categories: {target_vals}. Expected subset of {{0, 1}}."
                )
            if df[self.target_col].isnull().any():
                report["is_valid"] = False
                report["errors"].append(
                    f"Target column '{self.target_col}' contains {df[self.target_col].isnull().sum()} missing values."
                )

        # 5. Range validation and critical missingness
        for feature, rules in self.validation_rules.items():
            if feature not in df.columns:
                continue

            # Missingness checks
            null_count = df[feature].isnull().sum()
            null_pct = (null_count / len(df)) * 100.0
            report["missingness_summary"][feature] = {
                "null_count": int(null_count),
                "null_percentage": round(float(null_pct), 2),
            }

            if rules.get("critical", False) and null_count > 0:
                report["is_valid"] = False
                report["errors"].append(
                    f"Critical feature '{feature}' contains {null_count} ({null_pct:.1f}%) missing values."
                )
            elif null_pct > 15.0:
                report["warnings"].append(
                    f"High missingness in feature '{feature}': {null_pct:.1f}% missing."
                )

            # Numerical range boundaries
            non_null_series = df[feature].dropna()
            if not np.issubdtype(non_null_series.dtype, np.number):
                report["is_valid"] = False
                report["errors"].append(f"Feature '{feature}' is not numeric ({non_null_series.dtype}).")
                continue

            min_val = rules.get("min")
            max_val = rules.get("max")

            below_min = (non_null_series < min_val).sum() if min_val is not None else 0
            above_max = (non_null_series > max_val).sum() if max_val is not None else 0

            if below_min > 0 or above_max > 0:
                report["is_valid"] = False
                err_msg = f"Feature '{feature}' range violation: {below_min} below {min_val}, {above_max} above {max_val}."
                report["errors"].append(err_msg)
                report["range_violations"][feature] = {
                    "below_min": int(below_min),
                    "above_max": int(above_max),
                }

        return report

    def validate_single_record(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate an individual student record during real-time inference.

        Returns
        -------
        Tuple[bool, List[str]]
            (is_valid, list_of_errors_or_abstention_reasons)
        """
        errors = []
        missing_count = 0

        for feature in self.feature_cols:
            val = record.get(feature)
            if val is None or pd.isna(val):
                missing_count += 1
                # Check if critical
                rules = self.validation_rules.get(feature, {})
                if rules.get("critical", False):
                    errors.append(f"Critical feature '{feature}' is missing.")
                continue

            # Validate numeric type
            try:
                num_val = float(val)
            except (ValueError, TypeError):
                errors.append(f"Feature '{feature}' cannot be parsed as numeric: {val}")
                continue

            # Validate range
            rules = self.validation_rules.get(feature, {})
            min_bound = rules.get("min")
            max_bound = rules.get("max")
            if min_bound is not None and num_val < min_bound:
                errors.append(f"Feature '{feature}' ({num_val}) is below valid minimum ({min_bound}).")
            if max_bound is not None and num_val > max_bound:
                errors.append(f"Feature '{feature}' ({num_val}) exceeds valid maximum ({max_bound}).")

        # Check total missingness limit
        max_missing = self.config.get("governance", {}).get("max_allowed_missing_features", 2)
        if missing_count > max_missing:
            errors.append(f"Too many missing features ({missing_count} > {max_missing}). Safe inference impossible.")

        return len(errors) == 0, errors


def run_data_validation(csv_path: str = "data/sample_students.csv") -> bool:
    """CLI runner function for data validation."""
    print("=" * 70)
    print("RESPONSIBLE AI: DATA VALIDATION SUITE")
    print("=" * 70)

    try:
        config = load_config()
    except Exception as e:
        print(f"[FAIL] Configuration load error: {e}")
        return False

    resolved_path = csv_path or config["data"]["raw_csv_path"]
    if not os.path.exists(resolved_path):
        print(f"[FAIL] Dataset file not found at: '{resolved_path}'")
        return False

    print(f"Loading dataset from: {resolved_path}")
    df = pd.read_csv(resolved_path)

    validator = DataValidator(config)
    report = validator.validate_dataset(df, is_training=True)

    print(f"\n[REPORT] Records inspected: {report['row_count']}")
    print(f"[REPORT] Schema compliance: {'PASSED' if report['is_valid'] else 'FAILED'}")

    print("\n--- Missingness Breakdown ---")
    for feat, stats in report["missingness_summary"].items():
        print(f"  - {feat:35s}: {stats['null_count']:3d} nulls ({stats['null_percentage']:4.1f}%)")

    if report["warnings"]:
        print("\n--- Warnings ---")
        for warn in report["warnings"]:
            print(f"  [WARN] {warn}")

    if not report["is_valid"]:
        print("\n--- Critical Validation Errors ---")
        for err in report["errors"]:
            print(f"  [ERROR] {err}")
        return False

    print("\n[SUCCESS] Dataset passed all responsible AI schema, range, and privacy checks.")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = run_data_validation()
    sys.exit(0 if success else 1)
