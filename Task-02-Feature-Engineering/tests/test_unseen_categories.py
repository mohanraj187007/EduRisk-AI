"""
Unit Tests for Unseen Category Handling (OneHotEncoder handle_unknown='ignore').
"""

import numpy as np

from src.preprocessing import build_preprocessing_pipeline, transform_to_dataframe


def test_unseen_categorical_values_ignored_gracefully(sample_credit_split):
    X_train, X_test, y_train, _ = sample_credit_split

    preprocessor = build_preprocessing_pipeline(X_train, handle_unknown="ignore")
    preprocessor.fit(X_train, y_train)

    X_unseen = X_test.iloc[:5].copy()
    X_unseen.loc[X_unseen.index[0], "purpose"] = "unseen_crypto_loan"
    X_unseen.loc[X_unseen.index[1], "checking_status"] = "unseen_tier_99"
    X_unseen.loc[X_unseen.index[2], "housing"] = "mobile_capsule"

    X_tr = transform_to_dataframe(preprocessor, X_unseen)
    expected_cols = transform_to_dataframe(preprocessor, X_test.iloc[:5]).shape[1]

    assert X_tr.shape == (5, expected_cols)
    assert int(X_tr.isna().sum().sum()) == 0

    # All one-hot columns belonging to 'purpose' must be 0.0 for the unseen 'purpose' row
    purpose_cols = [c for c in X_tr.columns if c.startswith("purpose_")]
    assert len(purpose_cols) > 0
    assert np.allclose(X_tr.iloc[0][purpose_cols].values, 0.0)


def test_unseen_category_does_not_alter_numeric_features(sample_credit_split):
    X_train, X_test, y_train, _ = sample_credit_split
    preprocessor = build_preprocessing_pipeline(X_train, handle_unknown="ignore")
    preprocessor.fit(X_train, y_train)

    row_orig = X_test.iloc[[0]].copy()
    row_mod = row_orig.copy()
    row_mod.loc[row_mod.index[0], "job"] = "brand_new_unseen_job_title"

    tr_orig = transform_to_dataframe(preprocessor, row_orig)
    tr_mod = transform_to_dataframe(preprocessor, row_mod)

    assert np.isclose(tr_orig["credit_amount"].iloc[0], tr_mod["credit_amount"].iloc[0])
    assert np.isclose(tr_orig["duration"].iloc[0], tr_mod["duration"].iloc[0])
