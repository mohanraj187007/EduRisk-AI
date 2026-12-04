"""
Leak-Free Feature Engineering & Preprocessing Pipeline for Task 02.

Implements:
1. DomainFeatureEngineer: Row-wise deterministic domain feature creation
   (zero cross-row statistics -> zero train-test leakage).
2. Scikit-Learn Pipeline + ColumnTransformer:
   - Numerical features: SimpleImputer(strategy="median") + StandardScaler()
   - Categorical features: SimpleImputer(strategy="most_frequent") +
     OneHotEncoder(handle_unknown="ignore", sparse_output=False)
3. Before-and-after preprocessing comparison diagnostics.
4. Joblib persistence for reusable inference deployment.
"""

from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create row-wise domain-engineered features without using cross-row statistics.
    All derived calculations depend solely on individual observation values and
    fixed domain rules, ensuring strict train/test isolation.
    """

    def __init__(self, add_domain_features: bool = True):
        self.add_domain_features = add_domain_features

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        X_df = pd.DataFrame(X).copy()
        self.base_feature_cols_: List[str] = list(X_df.columns)
        self.numeric_base_cols_: List[str] = [
            c for c in self.base_feature_cols_ if pd.api.types.is_numeric_dtype(X_df[c])
        ]
        self.categorical_base_cols_: List[str] = [
            c for c in self.base_feature_cols_ if c not in self.numeric_base_cols_
        ]

        engineered = self._transform_frame(X_df.iloc[:1]) if len(X_df) > 0 else X_df
        self.output_features_: List[str] = list(engineered.columns)
        self.engineered_numeric_cols_: List[str] = [
            c
            for c in self.output_features_
            if c not in self.base_feature_cols_ and pd.api.types.is_numeric_dtype(engineered[c])
        ]
        self.engineered_categorical_cols_: List[str] = [
            c
            for c in self.output_features_
            if c not in self.base_feature_cols_ and c not in self.engineered_numeric_cols_
        ]
        return self

    def _transform_frame(self, X_df: pd.DataFrame) -> pd.DataFrame:
        out = X_df.copy()

        # Normalize categorical columns to object dtype with np.nan for pandas 3.x / sklearn safety
        for col in self.categorical_base_cols_:
            if col in out.columns:
                s = out[col].astype(object)
                out[col] = s.where(pd.notna(s), np.nan)

        for col in self.numeric_base_cols_:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

        if not self.add_domain_features:
            return out

        # Row-wise missingness count (zero leakage)
        out["missing_indicator_count"] = out[self.base_feature_cols_].isna().sum(axis=1).astype(float)

        # Credit-domain row-wise ratios & fixed-bin brackets
        if {"credit_amount", "duration"}.issubset(out.columns):
            safe_duration = out["duration"].replace(0.0, np.nan)
            out["credit_per_month"] = (out["credit_amount"] / safe_duration).astype(float)

        if {"credit_amount", "age"}.issubset(out.columns):
            safe_age = out["age"].clip(lower=18.0)
            out["amount_to_age_ratio"] = (out["credit_amount"] / safe_age).astype(float)

        if {"installment_commitment", "existing_credits"}.issubset(out.columns):
            out["installment_to_credits"] = (
                out["installment_commitment"] * out["existing_credits"]
            ).astype(float)

        if "age" in out.columns:
            bins = [-np.inf, 25.0, 35.0, 50.0, np.inf]
            labels = ["under_25", "25_to_35", "36_to_50", "over_50"]
            bracket = pd.cut(out["age"], bins=bins, labels=labels).astype(object)
            out["age_bracket"] = bracket.where(pd.notna(bracket), np.nan)

        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = pd.DataFrame(X).copy()
        return self._transform_frame(X_df)

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        return np.asarray(self.output_features_, dtype=object)


def build_preprocessing_pipeline(
    X_train_sample: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    handle_unknown: str = "ignore",
    add_domain_features: bool = True,
) -> Pipeline:
    """
    Build an unfitted Scikit-Learn Pipeline combining DomainFeatureEngineer and ColumnTransformer.

    Note: X_train_sample is inspected ONLY for column names and dtypes (never statistics).
    """
    engineer = DomainFeatureEngineer(add_domain_features=add_domain_features)
    engineer.fit(X_train_sample.iloc[: min(5, len(X_train_sample))])

    all_numeric_cols = engineer.numeric_base_cols_ + engineer.engineered_numeric_cols_
    all_categorical_cols = engineer.categorical_base_cols_ + engineer.engineered_categorical_cols_

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=categorical_strategy)),
            ("onehot", OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, all_numeric_cols),
            ("cat", categorical_pipeline, all_categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", DomainFeatureEngineer(add_domain_features=add_domain_features)),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(preprocessor: Pipeline) -> List[str]:
    """Return output feature names from the fitted ColumnTransformer."""
    ct = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]


def transform_to_dataframe(preprocessor: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform a feature DataFrame and return a labeled pandas DataFrame."""
    arr = preprocessor.transform(X)
    cols = get_transformed_feature_names(preprocessor)
    return pd.DataFrame(arr, columns=cols, index=X.index)


def build_before_after_comparison(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    preprocessor: Pipeline,
) -> Dict[str, Any]:
    """
    Generate concrete before-and-after preprocessing comparisons using fitted pipeline outputs.
    """
    X_train_eng = preprocessor.named_steps["feature_engineering"].transform(X_train)
    X_train_after = transform_to_dataframe(preprocessor, X_train)
    X_test_after = transform_to_dataframe(preprocessor, X_test)

    eng_step = preprocessor.named_steps["feature_engineering"]
    num_cols = eng_step.numeric_base_cols_
    cat_cols = eng_step.categorical_base_cols_

    raw_train_missing = int(X_train.isna().sum().sum())
    raw_test_missing = int(X_test.isna().sum().sum())
    after_train_missing = int(X_train_after.isna().sum().sum())
    after_test_missing = int(X_test_after.isna().sum().sum())

    numeric_before_after = []
    for col in num_cols:
        raw_s = X_train[col].dropna()
        tr_s = X_train_after[col]
        numeric_before_after.append(
            {
                "feature": col,
                "before_missing": int(X_train[col].isna().sum()),
                "before_mean": round(float(raw_s.mean()), 3),
                "before_std": round(float(raw_s.std()), 3),
                "before_min": round(float(raw_s.min()), 3),
                "before_max": round(float(raw_s.max()), 3),
                "after_missing": int(tr_s.isna().sum()),
                "after_mean": round(float(tr_s.mean()), 4),
                "after_std": round(float(tr_s.std(ddof=0)), 4),
                "after_min": round(float(tr_s.min()), 3),
                "after_max": round(float(tr_s.max()), 3),
            }
        )

    ct = preprocessor.named_steps["column_transformer"]
    ohe = ct.named_transformers_["cat"].named_steps["onehot"]
    ohe_feature_count = int(sum(len(cats) for cats in ohe.categories_))

    categorical_expansion = []
    all_cat_cols = eng_step.categorical_base_cols_ + eng_step.engineered_categorical_cols_
    for col, cats in zip(all_cat_cols, ohe.categories_):
        categorical_expansion.append(
            {
                "feature": col,
                "raw_missing_train": int(X_train_eng[col].isna().sum()),
                "unique_categories_learned": int(len(cats)),
                "onehot_columns_created": int(len(cats)),
            }
        )

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "raw_feature_count": int(X_train.shape[1]),
        "engineered_feature_count": int(X_train_eng.shape[1]),
        "transformed_feature_count": int(X_train_after.shape[1]),
        "engineered_features_added": eng_step.engineered_numeric_cols_ + eng_step.engineered_categorical_cols_,
        "ohe_encoded_columns_count": ohe_feature_count,
        "missing_values_before": {"train": raw_train_missing, "test": raw_test_missing},
        "missing_values_after": {"train": after_train_missing, "test": after_test_missing},
        "numeric_before_after": numeric_before_after,
        "categorical_expansion": categorical_expansion,
    }


def save_pipeline_artifact(pipeline_obj: Any, filepath: str) -> str:
    """Serialize fitted scikit-learn pipeline with joblib."""
    from pathlib import Path

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline_obj, path)
    return str(path)


def load_pipeline_artifact(filepath: str) -> Any:
    """Load serialized scikit-learn pipeline from disk."""
    return joblib.load(filepath)
