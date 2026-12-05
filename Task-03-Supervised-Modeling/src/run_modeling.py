"""
End-to-End Runner for Task 03: Supervised Classification Modeling & Hyperparameter Tuning.

Workflow:
1. Reuse Task 02 dataset & 80/20 stratified split.
2. Run 5-fold StratifiedKFold baseline CV & GridSearchCV (n_jobs=2) with preprocessing inside each fold.
3. Select Champion model strictly using CV metrics + asymmetric FP/FN costs.
4. Evaluate baseline & tuned pipelines on the previously untouched 20% test set.
5. Save Champion model + fitted preprocessing pipeline via joblib and export all reports/charts.
"""

import json
import sys
from typing import Any, Dict

import joblib

from src.config_loader import (
    load_task03_config,
    register_project_packages,
    resolve_task03_path,
)

register_project_packages()

from src.analysis import split_train_test
from src.data_loader import load_credit_default_dataset, load_task02_config
from src.evaluation import (
    build_comparison_tables,
    evaluate_on_untouched_test_set,
    save_task03_charts,
)
from src.modeling import evaluate_baseline_and_tune, select_champion_model


def run_task03_pipeline() -> Dict[str, Any]:
    """Execute full Task 03 modeling, tuning, champion selection, evaluation, and serialization."""
    config03 = load_task03_config()
    config02 = load_task02_config()

    seed = int(config03["project"].get("random_seed", 42))
    target_col = config03["data"].get("target_column", config02["dataset"]["target_column"])
    test_size = float(config03["data"].get("test_size", 0.20))

    artifacts_dir = resolve_task03_path(config03["paths"]["artifacts_dir"])
    reports_dir = resolve_task03_path(config03["paths"]["reports_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Task 02 dataset and perform identical stratified 80/20 split
    df, provenance = load_credit_default_dataset(config02)
    X_train, X_test, y_train, y_test = split_train_test(
        df, target_col=target_col, test_size=test_size, random_state=seed
    )

    # 2. Baseline CV & 5-fold StratifiedKFold GridSearchCV exclusively on X_train, y_train
    cv_output = evaluate_baseline_and_tune(X_train, y_train, config03)

    # 3. Select Champion strictly from CV metrics + FP/FN costs (before touching X_test)
    champion_info = select_champion_model(cv_output["tuned_cv_results"])
    champion_key = champion_info["champion_key"]
    champion_pipeline = cv_output["tuned_pipelines"][champion_key]

    # 4. Final evaluation on the untouched 20% test split
    test_output = evaluate_on_untouched_test_set(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        tuned_pipelines=cv_output["tuned_pipelines"],
        config=config03,
    )

    # 5. Comparison tables & charts
    baseline_vs_tuned_df, test_comparison_df = build_comparison_tables(cv_output, test_output)
    chart_paths = save_task03_charts(
        reports_dir=reports_dir,
        baseline_vs_tuned_df=baseline_vs_tuned_df,
        test_comparison_df=test_comparison_df,
        test_output=test_output,
    )

    # 6. Serialize Champion Pipeline (preprocessor + tuned classifier) & all tuned pipelines
    champion_joblib_path = artifacts_dir / config03["paths"]["champion_filename"]
    all_models_joblib_path = artifacts_dir / config03["paths"]["all_models_filename"]
    joblib.dump(champion_pipeline, champion_joblib_path)
    joblib.dump(cv_output["tuned_pipelines"], all_models_joblib_path)

    # 7. Save CSV and JSON reports
    bt_csv_path = reports_dir / "baseline_vs_tuned_comparison.csv"
    tuning_csv_path = reports_dir / "cv_tuning_results.csv"
    test_csv_path = reports_dir / "test_evaluation_comparison.csv"

    baseline_vs_tuned_df.to_csv(bt_csv_path, index=False)
    cv_output["cv_tuning_df"].to_csv(tuning_csv_path, index=False)
    test_comparison_df.to_csv(test_csv_path, index=False)

    summary = {
        "project": config03["project"],
        "provenance": provenance,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_prevalence": round(float(y_train.mean()), 4),
            "test_prevalence": round(float(y_test.mean()), 4),
            "cv_folds": int(cv_output["cv_folds"]),
        },
        "costs": config03["costs"],
        "champion": {
            **champion_info,
            "champion_test_metrics": test_output["tuned_test_results"][champion_key]["test_metrics"],
        },
        "baseline_cv_results": cv_output["baseline_cv_results"],
        "tuned_cv_results": cv_output["tuned_cv_results"],
        "baseline_test_results": test_output["baseline_test_results"],
        "tuned_test_results": test_output["tuned_test_results"],
        "curve_data": test_output["curve_data"],
        "artifacts": {
            "champion_model_pipeline_joblib": str(champion_joblib_path),
            "all_tuned_models_joblib": str(all_models_joblib_path),
        },
        "charts": chart_paths,
        "reports": {
            "baseline_vs_tuned_csv": str(bt_csv_path),
            "cv_tuning_results_csv": str(tuning_csv_path),
            "test_evaluation_csv": str(test_csv_path),
        },
    }

    summary_json_path = reports_dir / "modeling_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 76)
    print("TASK 03: SUPERVISED CLASSIFICATION MODELING & TUNING COMPLETE")
    print("=" * 76)
    print(f"Models Trained   : {len(cv_output['tuned_pipelines'])} ({', '.join(cv_output['tuned_pipelines'].keys())})")
    print(f"Champion (CV)    : {champion_info['champion_name']}")
    print(f"Best Hyperparams : {champion_info['best_params']}")
    print(f"Champion CV Cost : {champion_info['champion_cv_metrics']['weighted_cost']} | CV ROC-AUC: {champion_info['champion_cv_metrics']['roc_auc']}")
    champ_test = summary["champion"]["champion_test_metrics"]
    print(
        f"Champion Test    : Acc={champ_test['accuracy']:.4f} | Prec={champ_test['precision']:.4f} | "
        f"Rec={champ_test['recall']:.4f} | F1={champ_test['f1_score']:.4f} | "
        f"ROC-AUC={champ_test['roc_auc']:.4f} | Cost={champ_test['weighted_cost']:.1f}"
    )
    print(f"Saved Champion   : {champion_joblib_path}")
    print("=" * 76)

    return summary


if __name__ == "__main__":
    run_task03_pipeline()
    sys.exit(0)
