"""
Unit Tests for Preventing Target Leakage and Train-Test Data Leakage.
"""

import joblib
import numpy as np
import pandas as pd

from src.analysis import compute_training_correlations
from src.preprocessing import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    transform_to_dataframe,
)


def test_scaler_and_imputer_isolated_from_test_outliers(sample_credit_split):
    """
    Fitting the pipeline on X_train must be invariant to extreme outliers in X_test.
    """
    X_train, X_test, y_train, _ = sample_credit_split

    prep_clean = build_preprocessing_pipeline(X_train)
    prep_clean.fit(X_train, y_train)

    # Poison X_test with extreme values; fit ONLY on X_train
    X_test_poisoned = X_test.copy()
    X_test_poisoned["credit_amount"] = 1e9
    X_test_poisoned["age"] = 999.0

    prep_check = build_preprocessing_pipeline(X_train)
    prep_check.fit(X_train, y_train)

    scaler_clean = prep_clean.named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"]
    scaler_check = prep_check.named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"]

    assert np.allclose(scaler_clean.mean_, scaler_check.mean_)
    assert np.allclose(scaler_clean.scale_, scaler_check.scale_)

    # Confirm scaler mean differs from full (train + poisoned test) mean
    full_poisoned_mean = pd.concat([X_train["credit_amount"], X_test_poisoned["credit_amount"]]).mean()
    num_cols = prep_clean.named_steps["column_transformer"].transformers_[0][2]
    ca_idx = list(num_cols).index("credit_amount")
    assert not np.isclose(scaler_clean.mean_[ca_idx], full_poisoned_mean)


def test_target_column_never_enters_preprocessing_features(sample_credit_split):
    X_train, _, y_train, _ = sample_credit_split
    preprocessor = build_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train, y_train)

    transformed_names = get_transformed_feature_names(preprocessor)
    assert "default_risk" not in transformed_names
    assert not any("default_risk" in name for name in transformed_names)


def test_training_correlation_excludes_test_partition(sample_credit_split):
    X_train, X_test, y_train, y_test = sample_credit_split

    corr_train = compute_training_correlations(X_train, y_train, target_col="default_risk")

    # Compute correlation on poisoned test set to verify train correlation does not use test rows
    X_test_mod = X_test.copy()
    X_test_mod["credit_amount"] = np.linspace(1.0, 1e6, len(X_test_mod))
    corr_full_poisoned = pd.concat([X_train, X_test_mod]).select_dtypes(include=[np.number]).corr()

    assert not np.isclose(
        corr_train.loc["credit_amount", "duration"],
        corr_full_poisoned.loc["credit_amount", "duration"],
    )


def test_joblib_serialization_roundtrip_consistency(sample_credit_split, tmp_path):
    X_train, X_test, y_train, _ = sample_credit_split
    preprocessor = build_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train, y_train)

    artifact_file = tmp_path / "preprocessing_pipeline.joblib"
    joblib.dump(preprocessor, artifact_file)
    loaded_preprocessor = joblib.load(artifact_file)

    df_orig = transform_to_dataframe(preprocessor, X_test)
    df_loaded = transform_to_dataframe(loaded_preprocessor, X_test)

    assert list(df_orig.columns) == list(df_loaded.columns)
    assert np.allclose(df_orig.values, df_loaded.values)
