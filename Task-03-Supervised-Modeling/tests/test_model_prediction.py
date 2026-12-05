"""
Unit Tests for Model Prediction, Probability Bounds, Missing Values, and Classifier Registry (Task 03).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config_loader import load_task03_config
from src.modeling import build_model_pipeline, get_classifier_specs


def test_classifier_specs_include_four_required_models():
    config = load_task03_config()
    specs = get_classifier_specs(config, seed=42)
    for required_key in ("logistic_regression", "decision_tree", "random_forest", "xgboost"):
        assert required_key in specs
        assert "param_grid" in specs[required_key]
        assert "estimator" in specs[required_key]


def test_model_pipeline_predicts_and_handles_missing_values(task03_credit_split):
    X_train, X_test, y_train, _ = task03_credit_split

    for est in (
        LogisticRegression(max_iter=1000, random_state=42),
        DecisionTreeClassifier(max_depth=4, random_state=42),
    ):
        pipe = build_model_pipeline(X_train, est)
        pipe.fit(X_train, y_train)

        # Predict on test rows containing missing values and an explicit all-null row
        X_with_nulls = X_test.copy()
        extra_null_row = pd.DataFrame([{col: np.nan for col in X_test.columns}])
        X_eval = pd.concat([X_with_nulls, extra_null_row], ignore_index=True)

        preds = pipe.predict(X_eval)
        probs = pipe.predict_proba(X_eval)

        assert len(preds) == len(X_eval)
        assert set(np.unique(preds)).issubset({0, 1})
        assert probs.shape == (len(X_eval), 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs.sum(axis=1), 1.0)
