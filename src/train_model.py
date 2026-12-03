"""
Model Training Module for Student Exam Risk Prediction System.

Implements leakage-free stratified training pipelines:
1. Zero-information baseline (DummyClassifier)
2. Interpretable regularized linear model (LogisticRegression) with median imputation & scaling

RESPONSIBLE AI SAFEGUARDS:
- Student ID is strictly decoupled and never passed into training tensors.
- Imputation statistics and feature scaling parameters are fitted ONLY on the training split
  to prevent data leakage.
- Stratified sampling guarantees representative target distributions across splits.
"""

import sys
import os
from typing import Dict, Any, Tuple
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from src.data_validation import load_config, DataValidator, DataValidationError


def prepare_training_data(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split dataset into stratified training and testing sets.
    Excludes student IDs from feature matrices.
    """
    feature_cols = config["data"]["feature_columns"]
    target_col = config["data"]["target_column"]
    id_col = config["data"]["id_column"]
    test_size = config["data"].get("test_size", 0.20)
    seed = config["project"].get("random_seed", 42)

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    ids = df[id_col].copy()

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test, ids_train, ids_test


def build_logistic_pipeline(config: Dict[str, Any]) -> Pipeline:
    """Build scikit-learn preprocessing and Logistic Regression pipeline."""
    model_cfg = config.get("model", {})
    seed = config["project"].get("random_seed", 42)

    imputer_strategy = model_cfg.get("imputer_strategy", "median")
    c_param = model_cfg.get("C", 1.0)
    max_iter = model_cfg.get("max_iter", 1000)
    penalty = model_cfg.get("penalty", "l2")
    solver = model_cfg.get("solver", "lbfgs")

    # In scikit-learn 1.8+, penalty='l2' is default and passing penalty='l2' explicitly triggers a deprecation warning
    clf_kwargs = {
        "C": c_param,
        "solver": solver,
        "max_iter": max_iter,
        "random_state": seed,
    }
    if penalty != "l2":
        clf_kwargs["penalty"] = penalty

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=imputer_strategy)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**clf_kwargs)),
        ]
    )
    return pipeline


def train_models(
    config: Dict[str, Any] = None, data_path: str = None
) -> Tuple[Pipeline, DummyClassifier, Dict[str, Any]]:
    """
    Train DummyClassifier and LogisticRegression pipeline.
    Saves serialized artifacts to reports directory.
    """
    if config is None:
        config = load_config()

    csv_path = data_path or config["data"]["raw_csv_path"]
    reports_dir = config["data"].get("reports_dir", "reports")
    os.makedirs(reports_dir, exist_ok=True)

    print(f"Loading student data from '{csv_path}'...")
    df = pd.read_csv(csv_path)

    # Validate before training
    validator = DataValidator(config)
    report = validator.validate_dataset(df, is_training=True)
    if not report["is_valid"]:
        raise DataValidationError(f"Cannot train on invalid dataset: {report['errors']}")

    # Stratified Train/Test split
    X_train, X_test, y_train, y_test, ids_train, ids_test = prepare_training_data(df, config)

    print(f"Train split size: {len(X_train)} samples ({y_train.mean():.1%} at-risk)")
    print(f"Test split size : {len(X_test)} samples ({y_test.mean():.1%} at-risk)")

    # 1. Train Dummy baseline (most frequent class)
    dummy_model = DummyClassifier(strategy="most_frequent")
    dummy_model.fit(X_train, y_train)

    # 2. Train Logistic Regression pipeline
    lr_pipeline = build_logistic_pipeline(config)
    lr_pipeline.fit(X_train, y_train)

    # Extract feature weights for transparency
    feature_names = list(X_train.columns)
    weights = lr_pipeline.named_steps["classifier"].coef_[0]
    odds_ratios = np.exp(weights)
    feature_importance = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": weights, "Odds_Ratio": odds_ratios}
    ).sort_values(by="Coefficient", key=abs, ascending=False)

    print("\n--- Logistic Regression Feature Coefficients (Standardized) ---")
    for _, row in feature_importance.iterrows():
        print(f"  {row['Feature']:35s}: Coef={row['Coefficient']:+.4f} | Odds Ratio={row['Odds_Ratio']:.4f}")

    # Save artifacts
    model_artifact_path = os.path.join(reports_dir, "model_pipeline.joblib")
    dummy_artifact_path = os.path.join(reports_dir, "dummy_model.joblib")
    data_split_path = os.path.join(reports_dir, "train_test_data.joblib")

    joblib.dump(lr_pipeline, model_artifact_path)
    joblib.dump(dummy_model, dummy_artifact_path)
    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "ids_train": ids_train,
            "ids_test": ids_test,
        },
        data_split_path,
    )

    print(f"\n[SAVED] Logistic Regression Pipeline -> '{model_artifact_path}'")
    print(f"[SAVED] Dummy Baseline Model         -> '{dummy_artifact_path}'")
    print(f"[SAVED] Train/Test Split Artifacts    -> '{data_split_path}'")

    summary_info = {
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "features": feature_names,
        "feature_coefficients": feature_importance.to_dict(orient="records"),
    }
    return lr_pipeline, dummy_model, summary_info


if __name__ == "__main__":
    print("=" * 70)
    print("RESPONSIBLE AI: MODEL TRAINING PIPELINE")
    print("=" * 70)
    train_models()
    print("=" * 70)
    print("Model training successfully completed.")
    print("=" * 70)
    sys.exit(0)
