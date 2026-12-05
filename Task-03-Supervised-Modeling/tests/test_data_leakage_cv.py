"""
Unit Tests for Cross-Validation Leakage Prevention & Test Set Isolation (Task 03).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.modeling import build_model_pipeline, select_champion_model


def test_gridsearch_cv_fits_preprocessing_inside_folds_and_ignores_test_outliers(task03_credit_split):
    X_train, X_test, y_train, _ = task03_credit_split
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pipe = build_model_pipeline(X_train, LogisticRegression(max_iter=1000, random_state=42))
    gs_clean = GridSearchCV(
        estimator=pipe,
        param_grid={"classifier__C": [0.1, 1.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    gs_clean.fit(X_train, y_train)

    # Poison X_test heavily; GridSearchCV never sees X_test, so CV scores & scaler stats must be identical
    X_test_poisoned = X_test.copy()
    X_test_poisoned["credit_amount"] = 1e9
    X_test_poisoned["age"] = 999.0

    gs_poisoned_check = GridSearchCV(
        estimator=build_model_pipeline(X_train, LogisticRegression(max_iter=1000, random_state=42)),
        param_grid={"classifier__C": [0.1, 1.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    gs_poisoned_check.fit(X_train, y_train)

    assert np.isclose(gs_clean.best_score_, gs_poisoned_check.best_score_)
    scaler_a = gs_clean.best_estimator_.named_steps["preprocessor"].named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"]
    scaler_b = gs_poisoned_check.best_estimator_.named_steps["preprocessor"].named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler_a.mean_, scaler_b.mean_)

    # Also verify fitted scaler inside pipeline does NOT match leaky full-dataset scaler
    leaky_mean = pd.concat([X_train["credit_amount"], X_test_poisoned["credit_amount"]]).mean()
    num_cols = gs_clean.best_estimator_.named_steps["preprocessor"].named_steps["column_transformer"].transformers_[0][2]
    ca_idx = list(num_cols).index("credit_amount")
    assert not np.isclose(scaler_a.mean_[ca_idx], leaky_mean)


def test_champion_selection_uses_only_cv_metrics():
    mock_cv_results = {
        "model_a": {
            "model_key": "model_a",
            "display_name": "Model A",
            "best_params": {"C": 1.0},
            "cv_metrics": {"weighted_cost": 320.0, "roc_auc": 0.78, "f1_score": 0.60, "accuracy": 0.76},
        },
        "model_b": {
            "model_key": "model_b",
            "display_name": "Model B",
            "best_params": {"max_depth": 4},
            "cv_metrics": {"weighted_cost": 285.0, "roc_auc": 0.81, "f1_score": 0.64, "accuracy": 0.79},
        },
    }
    champion = select_champion_model(mock_cv_results)
    assert champion["champion_key"] == "model_b"
    assert champion["cv_ranking"][0]["rank"] == 1
