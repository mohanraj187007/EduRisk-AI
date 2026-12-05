"""Pytest configuration and isolated FastAPI TestClient fixtures for Task 05."""

import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TASK05_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK05_ROOT.parent
TASK02_ROOT = REPO_ROOT / "Task-02-Feature-Engineering"
TASK03_ROOT = REPO_ROOT / "Task-03-Supervised-Modeling"
TASK04_ROOT = REPO_ROOT / "Task-04-Deep-Learning-NLP"

for _r in (REPO_ROOT, TASK02_ROOT, TASK03_ROOT, TASK04_ROOT, TASK05_ROOT):
    if _r.exists() and str(_r) not in sys.path:
        sys.path.append(str(_r))

import src

if hasattr(src, "__path__"):
    for _s in (
        REPO_ROOT / "src",
        TASK02_ROOT / "src",
        TASK03_ROOT / "src",
        TASK04_ROOT / "src",
        TASK05_ROOT / "src",
    ):
        if _s.exists() and str(_s) not in src.__path__:
            src.__path__.append(str(_s))

from src.analysis import split_train_test
from src.api import create_app
from src.api_config import load_api_config
from src.data_loader import _generate_offline_credit_fallback, _inject_mcar_missingness, normalize_dataframe_dtypes
from src.model_registry import ChampionModelManager
from src.preprocessing import build_preprocessing_pipeline


@pytest.fixture
def valid_payload():
    return {
        "applicant_id": "APP_9001",
        "checking_status": "<0",
        "duration": 24.0,
        "credit_history": "existing paid",
        "purpose": "radio/tv",
        "credit_amount": 3250.0,
        "savings_status": "<100",
        "employment": "1<=X<4",
        "installment_commitment": 3.0,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 2.0,
        "property_magnitude": "car",
        "age": 32.0,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1.0,
        "job": "skilled",
        "num_dependents": 1.0,
        "own_telephone": "yes",
        "foreign_worker": "yes",
    }


@pytest.fixture
def api_client(tmp_path):
    """Create a FastAPI TestClient backed by a genuine fitted Task 02+03 Pipeline in tmp_path."""
    df = _generate_offline_credit_fallback(seed=42, n_samples=160)
    df = _inject_mcar_missingness(df, target_col="default_risk", rate=0.05, seed=42)
    df = normalize_dataframe_dtypes(df, target_col="default_risk")
    X_train, _, y_train, _ = split_train_test(df, target_col="default_risk", test_size=0.20, random_state=42)

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(X_train)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    model_path = tmp_path / "champion_model_pipeline.joblib"
    summary_path = tmp_path / "modeling_summary.json"
    joblib.dump(pipe, model_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "champion": {
                    "champion_key": "logistic_regression",
                    "champion_name": "Logistic Regression",
                    "best_params": {"C": 1.0},
                    "selection_criterion": "Minimum 5-Fold CV Weighted Cost",
                    "champion_cv_metrics": {"roc_auc": 0.80, "weighted_cost": 180.0},
                    "champion_test_metrics": {"roc_auc": 0.81, "accuracy": 0.79},
                }
            },
            f,
        )

    mgr = ChampionModelManager(config=load_api_config())
    mgr.load(model_path=model_path, summary_path=summary_path)
    app = create_app(manager=mgr)
    with TestClient(app) as client:
        yield client
