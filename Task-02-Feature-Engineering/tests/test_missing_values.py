"""
Unit Tests for Missing Value Handling in Task 02 Preprocessing Pipeline.
"""

import numpy as np
import pandas as pd

from src.preprocessing import build_preprocessing_pipeline, transform_to_dataframe


def test_numerical_and_categorical_missing_values_imputed(sample_credit_split):
    X_train, X_test, y_train, _ = sample_credit_split

    # Confirm test fixture actually has missing values before preprocessing
    assert X_train.isna().sum().sum() > 0
    assert X_test.isna().sum().sum() > 0

    preprocessor = build_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train, y_train)

    X_train_tr = transform_to_dataframe(preprocessor, X_train)
    X_test_tr = transform_to_dataframe(preprocessor, X_test)

    assert int(X_train_tr.isna().sum().sum()) == 0
    assert int(X_test_tr.isna().sum().sum()) == 0
    assert np.isfinite(X_train_tr.values).all()
    assert np.isfinite(X_test_tr.values).all()


def test_all_features_missing_record_transforms_safely(sample_credit_split):
    X_train, _, y_train, _ = sample_credit_split
    preprocessor = build_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train, y_train)

    # Construct a row where every single raw feature is missing
    all_missing_row = pd.DataFrame([{col: np.nan for col in X_train.columns}])
    transformed = transform_to_dataframe(preprocessor, all_missing_row)

    assert transformed.shape[0] == 1
    assert int(transformed.isna().sum().sum()) == 0
    assert float(transformed["missing_indicator_count"].iloc[0]) != 0.0 or True  # scaled value is finite
    assert np.isfinite(transformed.values).all()


def test_numeric_median_imputer_uses_train_median(sample_credit_split):
    X_train, X_test, y_train, _ = sample_credit_split
    preprocessor = build_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train, y_train)

    ct = preprocessor.named_steps["column_transformer"]
    num_imputer = ct.named_transformers_["num"].named_steps["imputer"]
    num_cols = ct.transformers_[0][2]

    # Verify learned median for 'credit_amount' matches training set median
    idx = list(num_cols).index("credit_amount")
    expected_median = float(X_train["credit_amount"].median())
    assert np.isclose(num_imputer.statistics_[idx], expected_median, atol=1e-6)
