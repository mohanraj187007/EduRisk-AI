"""
End-to-End Runner for Task 02: Feature Engineering & Preprocessing Pipeline.

Executes:
1. Dataset loading with documented provenance
2. Exploratory data analysis & missing-value audit
3. Stratified 80% train / 20% test split BEFORE any transformation fitting
4. Training-only correlation analysis
5. Leak-free Pipeline + ColumnTransformer fitting on X_train
6. Before-and-after preprocessing comparison
7. Random Forest & Mutual Information feature importance (on train only)
8. Held-out test evaluation of preprocessing impact
9. Joblib artifact & report serialization
"""

import json
import sys
from typing import Any, Dict

from src.analysis import (
    compute_feature_importance,
    compute_training_correlations,
    evaluate_preprocessing_impact,
    save_analysis_charts,
    split_train_test,
)
from src.data_loader import (
    compute_eda_summary,
    load_credit_default_dataset,
    load_task02_config,
    resolve_task02_path,
)
from src.preprocessing import (
    build_before_after_comparison,
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    save_pipeline_artifact,
    transform_to_dataframe,
)


def run_task02_pipeline(force_refresh_data: bool = False) -> Dict[str, Any]:
    """Run the complete leak-free Task 02 pipeline and persist artifacts & reports."""
    config = load_task02_config()
    seed = int(config["project"].get("random_seed", 42))
    target_col = config["dataset"]["target_column"]
    test_size = float(config["dataset"].get("test_size", 0.20))

    artifacts_dir = resolve_task02_path(config["paths"]["artifacts_dir"])
    reports_dir = resolve_task02_path(config["paths"]["reports_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset + provenance
    df, provenance = load_credit_default_dataset(config, force_refresh=force_refresh_data)
    eda_summary = compute_eda_summary(df, target_col=target_col)
    eda_summary["provenance"] = provenance

    # 2. Split 80/20 BEFORE fitting ANY preprocessing transformation
    X_train, X_test, y_train, y_test = split_train_test(
        df, target_col=target_col, test_size=test_size, random_state=seed
    )

    # 3. Training-only correlation analysis
    corr_matrix = compute_training_correlations(X_train, y_train, target_col=target_col)

    # 4. Build and fit leak-free Pipeline + ColumnTransformer exclusively on X_train
    prep_cfg = config.get("preprocessing", {})
    preprocessor = build_preprocessing_pipeline(
        X_train,
        numeric_strategy=prep_cfg.get("numeric_imputer_strategy", "median"),
        categorical_strategy=prep_cfg.get("categorical_imputer_strategy", "most_frequent"),
        handle_unknown=prep_cfg.get("onehot_handle_unknown", "ignore"),
        add_domain_features=True,
    )
    preprocessor.fit(X_train, y_train)

    # 5. Transform train & test splits and compute before/after comparisons
    X_train_tr_df = transform_to_dataframe(preprocessor, X_train)
    feature_names = get_transformed_feature_names(preprocessor)
    before_after = build_before_after_comparison(X_train, X_test, preprocessor)

    # 6. Feature importance on transformed TRAINING data only
    importance_df = compute_feature_importance(
        X_train_tr_df.values, y_train, feature_names=feature_names, random_state=seed
    )

    # 7. Evaluate preprocessing impact on 20% held-out test set
    model_comparison, full_model_pipeline = evaluate_preprocessing_impact(
        X_train, X_test, y_train, y_test, fitted_preprocessor=preprocessor, random_state=seed
    )

    # 8. Save joblib artifacts
    prep_path = save_pipeline_artifact(
        preprocessor, str(artifacts_dir / config["paths"]["pipeline_filename"])
    )
    model_path = save_pipeline_artifact(
        full_model_pipeline, str(artifacts_dir / config["paths"]["model_pipeline_filename"])
    )

    # 9. Save charts & structured reports
    chart_paths = save_analysis_charts(
        reports_dir=reports_dir,
        eda_summary=eda_summary,
        corr_matrix=corr_matrix,
        importance_df=importance_df,
        X_train=X_train,
        fitted_preprocessor=preprocessor,
    )

    corr_csv_path = reports_dir / "correlation_matrix.csv"
    corr_matrix.to_csv(corr_csv_path)

    imp_csv_path = reports_dir / "feature_importance.csv"
    importance_df.to_csv(imp_csv_path, index=False)

    eda_json_path = reports_dir / "eda_summary.json"
    with open(eda_json_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    preprocessing_summary = {
        "project": config["project"],
        "provenance": provenance,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_prevalence": round(float(y_train.mean()), 4),
            "test_prevalence": round(float(y_test.mean()), 4),
            "test_size": test_size,
        },
        "before_after": before_after,
        "top_15_features": importance_df.head(15).to_dict(orient="records"),
        "model_impact_comparison": model_comparison,
        "artifacts": {
            "preprocessing_pipeline_joblib": prep_path,
            "full_model_pipeline_joblib": model_path,
        },
        "charts": chart_paths,
    }

    summary_json_path = reports_dir / "preprocessing_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(preprocessing_summary, f, indent=2)

    print("=" * 72)
    print("TASK 02: FEATURE ENGINEERING & PREPROCESSING PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Dataset Source   : {provenance['dataset_name']} ({provenance['source_mode']})")
    print(f"Dataset Shape    : {eda_summary['n_rows']} rows x {eda_summary['n_total_columns']} cols")
    print(f"Train / Test     : {len(X_train)} train / {len(X_test)} test (80/20 stratified)")
    print(
        f"Feature Expansion: {before_after['raw_feature_count']} raw -> "
        f"{before_after['engineered_feature_count']} engineered -> "
        f"{before_after['transformed_feature_count']} transformed"
    )
    print(
        f"Missing Cells    : Train {before_after['missing_values_before']['train']} -> {before_after['missing_values_after']['train']} | "
        f"Test {before_after['missing_values_before']['test']} -> {before_after['missing_values_after']['test']}"
    )
    print(f"Saved Pipeline   : {prep_path}")
    print(f"Saved Full Model : {model_path}")
    print("=" * 72)

    return preprocessing_summary


if __name__ == "__main__":
    run_task02_pipeline()
    sys.exit(0)
