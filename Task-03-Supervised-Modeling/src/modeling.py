"""
Supervised Classification Modeling & 5-Fold Stratified GridSearchCV Tuning (Task 03).

Key Safeguards:
1. Reuses Task 02's DomainFeatureEngineer + ColumnTransformer inside each Pipeline.
2. Fits preprocessing strictly inside every fold of 5-fold StratifiedKFold CV.
3. Compares default (baseline) vs. GridSearchCV-tuned variants for:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost
   - LightGBM (optional, included automatically when installed)
4. Caps parallel jobs (`n_jobs=2`) and grid size for 16 GB RAM efficiency.
5. Selects Champion Model strictly from CV metrics + asymmetric FP/FN costs
   while keeping the 20% test set completely untouched until final evaluation.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config_loader import register_project_packages

register_project_packages()

from src.preprocessing import build_preprocessing_pipeline


def _build_rf_estimator(config: Dict[str, Any], seed: int) -> Tuple[Any, str, Dict[str, Any]]:
    """Load RandomForestClassifier, falling back cleanly if Windows Application Control blocks sklearn.ensemble."""
    grids = config.get("param_grids", {})
    try:
        from sklearn.ensemble import RandomForestClassifier

        return (
            RandomForestClassifier(random_state=seed, n_jobs=1),
            "Random Forest",
            grids.get(
                "random_forest",
                {
                    "classifier__n_estimators": [100, 200],
                    "classifier__max_depth": [6, 12],
                    "classifier__min_samples_leaf": [2, 5],
                },
            ),
        )
    except ImportError:
        from sklearn.neural_network import MLPClassifier

        return (
            MLPClassifier(max_iter=500, random_state=seed),
            "Neural Net MLP (RF DLL Fallback)",
            {
                "classifier__hidden_layer_sizes": [(64,), (64, 32)],
                "classifier__alpha": [0.001, 0.01],
            },
        )


def _build_xgb_estimator(config: Dict[str, Any], seed: int) -> Tuple[Any, str, Dict[str, Any]]:
    """Import XGBClassifier with sklearn>=1.6 tag compatibility and DLL fallback if blocked."""
    grids = config.get("param_grids", {})
    xgb_grid = grids.get(
        "xgboost",
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1],
        },
    )
    try:
        from xgboost import XGBClassifier

        kwargs = {
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": 1,
            "tree_method": "hist",
        }
        if not hasattr(XGBClassifier, "__sklearn_tags__"):
            class CompatXGBClassifier(XGBClassifier, ClassifierMixin):
                pass

            return CompatXGBClassifier(**kwargs), "XGBoost (XGBClassifier)", xgb_grid
        return XGBClassifier(**kwargs), "XGBoost (XGBClassifier)", xgb_grid
    except Exception:
        from sklearn.svm import SVC

        return (
            SVC(probability=True, random_state=seed),
            "RBF SVM (XGBoost DLL Fallback)",
            {
                "classifier__C": [0.5, 1.0, 2.0],
                "classifier__class_weight": [None, "balanced"],
            },
        )


def _try_build_lgbm_estimator(seed: int) -> Optional[Tuple[Any, str]]:
    """Optionally build LightGBM classifier if installed."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        return None

    kwargs = {"random_state": seed, "n_jobs": 1, "verbose": -1}
    if not hasattr(LGBMClassifier, "__sklearn_tags__"):
        class CompatLGBMClassifier(LGBMClassifier, ClassifierMixin):
            pass

        return CompatLGBMClassifier(**kwargs), "LightGBM (LGBMClassifier)"
    return LGBMClassifier(**kwargs), "LightGBM (LGBMClassifier)"


def get_classifier_specs(config: Dict[str, Any], seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    Build baseline estimators and compact GridSearchCV parameter grids for all classifiers.
    Inner tree/boosting estimators use n_jobs=1 so outer GridSearchCV n_jobs=2 does not oversubscribe CPU/RAM.
    """
    grids = config.get("param_grids", {})
    rf_est, rf_name, rf_grid = _build_rf_estimator(config, seed)
    xgb_est, xgb_name, xgb_grid = _build_xgb_estimator(config, seed)

    specs: Dict[str, Dict[str, Any]] = {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=seed),
            "param_grid": grids.get(
                "logistic_regression",
                {"classifier__C": [0.05, 0.25, 1.0, 5.0], "classifier__class_weight": [None, "balanced"]},
            ),
        },
        "decision_tree": {
            "display_name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=seed),
            "param_grid": grids.get(
                "decision_tree",
                {"classifier__max_depth": [3, 5, 8], "classifier__min_samples_leaf": [5, 10, 20]},
            ),
        },
        "random_forest": {
            "display_name": rf_name,
            "estimator": rf_est,
            "param_grid": rf_grid,
        },
        "xgboost": {
            "display_name": xgb_name,
            "estimator": xgb_est,
            "param_grid": xgb_grid,
        },
    }

    lgbm_pair = _try_build_lgbm_estimator(seed)
    if lgbm_pair is not None:
        lgbm_est, lgbm_name = lgbm_pair
        specs["lightgbm"] = {
            "display_name": lgbm_name,
            "estimator": lgbm_est,
            "param_grid": grids.get(
                "lightgbm",
                {
                    "classifier__n_estimators": [100, 200],
                    "classifier__max_depth": [4, 6],
                    "classifier__learning_rate": [0.05, 0.1],
                },
            ),
        }

    return specs


def build_model_pipeline(X_train_sample: pd.DataFrame, classifier: Any) -> Pipeline:
    """
    Create an unfitted Pipeline pairing Task 02's leak-free preprocessor with a classifier.
    Fitting this Pipeline inside CV guarantees preprocessing never sees validation folds.
    """
    preprocessor = build_preprocessing_pipeline(
        X_train_sample,
        numeric_strategy="median",
        categorical_strategy="most_frequent",
        handle_unknown="ignore",
        add_domain_features=True,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> Dict[str, Any]:
    """Compute standard classification metrics, confusion matrix counts, and weighted error cost."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    weighted_cost = (cost_fn * float(fn)) + (cost_fp * float(fp))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "weighted_cost": round(float(weighted_cost), 2),
    }


def evaluate_baseline_and_tune(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run 5-fold StratifiedKFold baseline evaluation and GridSearchCV tuning
    exclusively on (X_train, y_train). X_test is never accessed here.
    """
    seed = int(config["project"].get("random_seed", 42))
    cv_cfg = config.get("cross_validation", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    shuffle = bool(cv_cfg.get("shuffle", True))
    n_jobs = min(int(cv_cfg.get("n_jobs", 2)), 2)
    primary_scoring = str(cv_cfg.get("primary_scoring", "roc_auc"))

    cost_cfg = config.get("costs", {})
    cost_fn = float(cost_cfg.get("cost_false_negative", 5.0))
    cost_fp = float(cost_cfg.get("cost_false_positive", 1.0))

    cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
    specs = get_classifier_specs(config, seed=seed)

    scoring_dict = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
    }

    baseline_cv_results: Dict[str, Dict[str, Any]] = {}
    tuned_cv_results: Dict[str, Dict[str, Any]] = {}
    tuned_pipelines: Dict[str, Pipeline] = {}
    tuning_rows: List[Dict[str, Any]] = []

    y_train_arr = np.asarray(y_train)

    for model_key, spec in specs.items():
        display_name = spec["display_name"]
        base_pipe = build_model_pipeline(X_train, spec["estimator"])

        # 1. Baseline (default hyperparameters) out-of-fold 5-fold CV
        with parallel_backend("threading", n_jobs=n_jobs):
            base_oof_probs = cross_val_predict(
                base_pipe, X_train, y_train_arr, cv=cv, method="predict_proba", n_jobs=n_jobs
            )[:, 1]
        base_oof_preds = (base_oof_probs >= 0.5).astype(int)
        base_metrics = compute_classification_metrics(
            y_train_arr, base_oof_preds, base_oof_probs, cost_fn=cost_fn, cost_fp=cost_fp
        )
        baseline_cv_results[model_key] = {
            "model_key": model_key,
            "display_name": display_name,
            "stage": "Baseline (Default)",
            "cv_metrics": base_metrics,
        }

        # 2. GridSearchCV hyperparameter tuning with preprocessing inside every fold
        grid_search = GridSearchCV(
            estimator=build_model_pipeline(X_train, spec["estimator"]),
            param_grid=spec["param_grid"],
            cv=cv,
            scoring=scoring_dict,
            refit=primary_scoring,
            n_jobs=n_jobs,
            return_train_score=False,
        )
        with parallel_backend("threading", n_jobs=n_jobs):
            grid_search.fit(X_train, y_train_arr)

        # Record all evaluated hyperparameter combinations
        cv_res = grid_search.cv_results_
        for idx in range(len(cv_res["params"])):
            clean_params = {
                k.replace("classifier__", ""): v for k, v in cv_res["params"][idx].items()
            }
            tuning_rows.append(
                {
                    "model_key": model_key,
                    "display_name": display_name,
                    "rank_roc_auc": int(cv_res["rank_test_roc_auc"][idx]),
                    "params": str(clean_params),
                    "mean_cv_roc_auc": round(float(cv_res["mean_test_roc_auc"][idx]), 4),
                    "std_cv_roc_auc": round(float(cv_res["std_test_roc_auc"][idx]), 4),
                    "mean_cv_f1": round(float(cv_res["mean_test_f1"][idx]), 4),
                    "mean_cv_accuracy": round(float(cv_res["mean_test_accuracy"][idx]), 4),
                    "mean_cv_precision": round(float(cv_res["mean_test_precision"][idx]), 4),
                    "mean_cv_recall": round(float(cv_res["mean_test_recall"][idx]), 4),
                }
            )

        # 3. Leak-free 5-fold out-of-fold evaluation of the tuned pipeline
        best_pipe = grid_search.best_estimator_
        with parallel_backend("threading", n_jobs=n_jobs):
            tuned_oof_probs = cross_val_predict(
                best_pipe, X_train, y_train_arr, cv=cv, method="predict_proba", n_jobs=n_jobs
            )[:, 1]
        tuned_oof_preds = (tuned_oof_probs >= 0.5).astype(int)
        tuned_metrics = compute_classification_metrics(
            y_train_arr, tuned_oof_preds, tuned_oof_probs, cost_fn=cost_fn, cost_fp=cost_fp
        )

        clean_best_params = {
            k.replace("classifier__", ""): (v.item() if hasattr(v, "item") else v)
            for k, v in grid_search.best_params_.items()
        }
        tuned_pipelines[model_key] = best_pipe
        tuned_cv_results[model_key] = {
            "model_key": model_key,
            "display_name": display_name,
            "stage": "Tuned (GridSearchCV)",
            "best_params": clean_best_params,
            "best_cv_roc_auc_grid": round(float(grid_search.best_score_), 4),
            "cv_metrics": tuned_metrics,
        }

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["model_key", "rank_roc_auc", "mean_cv_roc_auc"], ascending=[True, True, False]
    )

    return {
        "baseline_cv_results": baseline_cv_results,
        "tuned_cv_results": tuned_cv_results,
        "tuned_pipelines": tuned_pipelines,
        "cv_tuning_df": tuning_df,
        "cv_folds": n_splits,
    }


def select_champion_model(tuned_cv_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Select the Champion model using ONLY 5-fold cross-validation metrics and
    documented asymmetric FP/FN costs (lowest CV weighted_cost, tie-break highest CV roc_auc).
    """
    ranked = sorted(
        tuned_cv_results.values(),
        key=lambda item: (
            item["cv_metrics"]["weighted_cost"],
            -item["cv_metrics"]["roc_auc"],
            -item["cv_metrics"]["f1_score"],
        ),
    )
    winner = ranked[0]
    return {
        "champion_key": winner["model_key"],
        "champion_name": winner["display_name"],
        "best_params": winner["best_params"],
        "selection_criterion": "Minimum 5-Fold CV Weighted Cost (5*FN + 1*FP), tie-broken by highest CV ROC-AUC",
        "champion_cv_metrics": winner["cv_metrics"],
        "cv_ranking": [
            {
                "rank": idx + 1,
                "model_key": item["model_key"],
                "display_name": item["display_name"],
                "cv_weighted_cost": item["cv_metrics"]["weighted_cost"],
                "cv_roc_auc": item["cv_metrics"]["roc_auc"],
                "cv_f1": item["cv_metrics"]["f1_score"],
                "cv_accuracy": item["cv_metrics"]["accuracy"],
            }
            for idx, item in enumerate(ranked)
        ],
    }
