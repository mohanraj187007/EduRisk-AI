"""
Data Loading, Provenance Tracking, and Exploratory Analysis for Task 02.

Loads the public Statlog (German Credit Data) dataset via OpenML (ID: 31),
caches it locally with full provenance metadata, applies controlled MCAR
missingness when raw data has zero nulls (to exercise imputation pipelines),
and computes structured EDA & missing-value summaries.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.datasets import fetch_openml

TASK02_ROOT = Path(__file__).resolve().parent.parent


def load_task02_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Task 02 YAML configuration safely regardless of current working directory."""
    resolved = Path(config_path) if config_path else (TASK02_ROOT / "config" / "task02_config.yaml")
    if not resolved.exists():
        raise FileNotFoundError(f"Task 02 configuration file not found at '{resolved}'")
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_task02_path(relative_or_abs: str) -> Path:
    """Resolve a path relative to Task-02-Feature-Engineering root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (TASK02_ROOT / p)


def normalize_dataframe_dtypes(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Normalize non-numeric columns to object dtype with np.nan (instead of pandas StringDtype/pd.NA)
    to ensure full compatibility across pandas 3.x and scikit-learn imputers/encoders.
    """
    out = df.copy()
    for col in out.columns:
        if col == target_col:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(int)
        elif pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        else:
            series = out[col].astype(object)
            series = series.where(pd.notna(series), np.nan)
            out[col] = series
    return out


def _inject_mcar_missingness(
    df: pd.DataFrame, target_col: str, rate: float = 0.04, seed: int = 42
) -> pd.DataFrame:
    """
    Inject reproducible MCAR missing values into selected non-target columns
    when the canonical dataset has zero missing values.
    """
    if rate <= 0.0:
        return df
    out = df.copy()
    rng = np.random.default_rng(seed)
    feature_cols = [c for c in out.columns if c != target_col]
    # Select a representative subset of numerical and categorical features
    selected_cols = [
        c
        for c in [
            "duration",
            "credit_amount",
            "age",
            "residence_since",
            "savings_status",
            "employment",
            "property_magnitude",
            "other_payment_plans",
            "housing",
            "job",
        ]
        if c in feature_cols
    ]
    if not selected_cols:
        selected_cols = feature_cols[: min(6, len(feature_cols))]

    for col in selected_cols:
        mask = rng.random(len(out)) < rate
        if not mask.any() and len(out) > 0:
            mask[int(rng.integers(0, len(out)))] = True
        out.loc[mask, col] = np.nan
    return out


def _generate_offline_credit_fallback(seed: int = 42, n_samples: int = 1000) -> pd.DataFrame:
    """
    Deterministic schema-identical fallback matching OpenML Statlog German Credit (ID: 31)
    used ONLY if OpenML is unreachable in an air-gapped environment.
    """
    rng = np.random.default_rng(seed)
    duration = rng.integers(4, 61, size=n_samples).astype(float)
    credit_amount = np.round(rng.lognormal(mean=7.8, sigma=0.75, size=n_samples), 0)
    credit_amount = np.clip(credit_amount, 250.0, 18500.0)
    installment_commitment = rng.integers(1, 5, size=n_samples).astype(float)
    residence_since = rng.integers(1, 5, size=n_samples).astype(float)
    age = rng.integers(19, 76, size=n_samples).astype(float)
    existing_credits = rng.integers(1, 5, size=n_samples).astype(float)
    num_dependents = rng.choice([1.0, 2.0], size=n_samples, p=[0.84, 0.16])

    checking_status = rng.choice(
        ["<0", "0<=X<200", ">=200", "no checking"], size=n_samples, p=[0.27, 0.27, 0.06, 0.40]
    )
    credit_history = rng.choice(
        [
            "no credits/all paid",
            "all paid",
            "existing paid",
            "delayed previously",
            "critical/other existing credit",
        ],
        size=n_samples,
        p=[0.04, 0.05, 0.53, 0.09, 0.29],
    )
    purpose = rng.choice(
        ["radio/tv", "new car", "furniture/equipment", "used car", "business", "education", "repairs"],
        size=n_samples,
        p=[0.28, 0.23, 0.18, 0.10, 0.10, 0.06, 0.05],
    )
    savings_status = rng.choice(
        ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
        size=n_samples,
        p=[0.60, 0.10, 0.06, 0.05, 0.19],
    )
    employment = rng.choice(
        ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
        size=n_samples,
        p=[0.06, 0.17, 0.34, 0.18, 0.25],
    )
    personal_status = rng.choice(
        ["male single", "female div/dep/mar", "male mar/wid", "male div/sep"],
        size=n_samples,
        p=[0.55, 0.31, 0.09, 0.05],
    )
    other_parties = rng.choice(["none", "guarantor", "co applicant"], size=n_samples, p=[0.90, 0.05, 0.05])
    property_magnitude = rng.choice(
        ["real estate", "life insurance", "car", "no known property"],
        size=n_samples,
        p=[0.28, 0.23, 0.33, 0.16],
    )
    other_payment_plans = rng.choice(["none", "bank", "stores"], size=n_samples, p=[0.81, 0.14, 0.05])
    housing = rng.choice(["own", "rent", "for free"], size=n_samples, p=[0.71, 0.18, 0.11])
    job = rng.choice(
        ["skilled", "unskilled resident", "high qualif/self emp/mgmt", "unemp/unskilled non res"],
        size=n_samples,
        p=[0.63, 0.20, 0.15, 0.02],
    )
    own_telephone = rng.choice(["none", "yes"], size=n_samples, p=[0.60, 0.40])
    foreign_worker = rng.choice(["yes", "no"], size=n_samples, p=[0.96, 0.04])

    # Calibrated logistic default risk signal (~30% default prevalence)
    logit = (
        -1.35
        + 0.032 * (duration - 20.0)
        + 0.00014 * (credit_amount - 3200.0)
        - 0.025 * (age - 35.0)
        + 0.18 * (installment_commitment - 2.5)
        + np.where(checking_status == "<0", 1.15, 0.0)
        + np.where(checking_status == "no checking", -0.85, 0.0)
        + np.where(savings_status == "<100", 0.45, -0.35)
        + np.where(housing == "rent", 0.35, 0.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    default_risk = rng.binomial(1, probs).astype(int)

    return pd.DataFrame(
        {
            "checking_status": checking_status,
            "duration": duration,
            "credit_history": credit_history,
            "purpose": purpose,
            "credit_amount": credit_amount,
            "savings_status": savings_status,
            "employment": employment,
            "installment_commitment": installment_commitment,
            "personal_status": personal_status,
            "other_parties": other_parties,
            "residence_since": residence_since,
            "property_magnitude": property_magnitude,
            "age": age,
            "other_payment_plans": other_payment_plans,
            "housing": housing,
            "existing_credits": existing_credits,
            "job": job,
            "num_dependents": num_dependents,
            "own_telephone": own_telephone,
            "foreign_worker": foreign_worker,
            "default_risk": default_risk,
        }
    )


def load_credit_default_dataset(
    config: Optional[Dict[str, Any]] = None, force_refresh: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load the German Credit Default dataset with documented provenance.
    Caches locally after first fetch so all downstream steps and tests are deterministic.
    """
    if config is None:
        config = load_task02_config()

    ds_cfg = config["dataset"]
    target_col = ds_cfg["target_column"]
    positive_label = str(ds_cfg.get("positive_label", "bad")).strip().lower()
    seed = int(config["project"].get("random_seed", 42))
    raw_cache_path = resolve_task02_path(ds_cfg["raw_cache_path"])
    provenance_path = resolve_task02_path(ds_cfg["provenance_cache_path"])

    if raw_cache_path.exists() and not force_refresh:
        df = pd.read_csv(raw_cache_path)
        df = normalize_dataframe_dtypes(df, target_col=target_col)
        provenance = {}
        if provenance_path.exists():
            with open(provenance_path, "r", encoding="utf-8") as f:
                provenance = json.load(f)
        else:
            provenance = {
                "dataset_name": ds_cfg["name"],
                "source_mode": "cached_csv",
                "cache_path": str(raw_cache_path),
            }
        return df, provenance

    source_mode = "openml_credit_g"
    fetch_error = None
    try:
        bunch = fetch_openml(data_id=int(ds_cfg.get("openml_id", 31)), as_frame=True)
        raw_df = bunch.frame.copy()
        if "class" in raw_df.columns:
            y_raw = raw_df.pop("class")
        elif bunch.target is not None:
            y_raw = bunch.target
        else:
            raise ValueError("OpenML credit-g frame missing target column.")
        raw_df[target_col] = (y_raw.astype(str).str.strip().str.lower() == positive_label).astype(int)
        df = normalize_dataframe_dtypes(raw_df, target_col=target_col)
    except Exception as exc:
        source_mode = "offline_synthetic_fallback"
        fetch_error = str(exc)
        df = _generate_offline_credit_fallback(seed=seed, n_samples=1000)
        df = normalize_dataframe_dtypes(df, target_col=target_col)

    native_missing = int(df.isna().sum().sum())
    injected_missing = False
    if ds_cfg.get("inject_realistic_missingness", True) and native_missing == 0:
        df = _inject_mcar_missingness(
            df,
            target_col=target_col,
            rate=float(ds_cfg.get("missingness_rate", 0.04)),
            seed=seed,
        )
        df = normalize_dataframe_dtypes(df, target_col=target_col)
        injected_missing = True

    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_cache_path, index=False)

    provenance = {
        "dataset_name": ds_cfg["name"],
        "openml_id": int(ds_cfg.get("openml_id", 31)),
        "source_mode": source_mode,
        "fetch_error": fetch_error,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "target_column": target_col,
        "native_missing_cells": native_missing,
        "simulated_mcar_missingness_applied": injected_missing,
        "missingness_rate_configured": float(ds_cfg.get("missingness_rate", 0.04)),
        "total_missing_cells": int(df.isna().sum().sum()),
        "cache_path": str(ds_cfg["raw_cache_path"]),
    }
    with open(provenance_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    return df, provenance


def get_feature_types(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    """Return ordered lists of numerical and categorical input feature names."""
    feature_df = df.drop(columns=[target_col], errors="ignore")
    numeric_cols = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def compute_eda_summary(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """Compute exploratory statistics and missing-value breakdown for the dataset."""
    numeric_cols, categorical_cols = get_feature_types(df, target_col)
    total_rows = int(len(df))
    target_counts = df[target_col].value_counts().to_dict()
    pos_count = int(target_counts.get(1, 0))
    neg_count = int(target_counts.get(0, 0))

    missing_rows = []
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        null_pct = round((null_cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        missing_rows.append(
            {
                "column": col,
                "dtype": "numerical" if col in numeric_cols else ("target" if col == target_col else "categorical"),
                "missing_count": null_cnt,
                "missing_pct": null_pct,
                "non_null_count": total_rows - null_cnt,
            }
        )

    numeric_stats = []
    for col in numeric_cols:
        s = df[col].dropna()
        numeric_stats.append(
            {
                "feature": col,
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "max": round(float(s.max()), 3),
            }
        )

    categorical_stats = []
    for col in categorical_cols:
        s = df[col].dropna().astype(str)
        top_val = str(s.mode().iloc[0]) if len(s) > 0 else "N/A"
        top_freq = int((s == top_val).sum()) if len(s) > 0 else 0
        categorical_stats.append(
            {
                "feature": col,
                "unique_categories": int(s.nunique()),
                "top_category": top_val,
                "top_frequency": top_freq,
            }
        )

    return {
        "n_rows": total_rows,
        "n_total_columns": int(len(df.columns)),
        "n_features": int(len(numeric_cols) + len(categorical_cols)),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "target_distribution": {
            "low_risk_0": neg_count,
            "high_risk_1": pos_count,
            "prevalence_rate": round(pos_count / total_rows, 4) if total_rows > 0 else 0.0,
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "columns_with_missing_values": sum(1 for r in missing_rows if r["missing_count"] > 0),
        "missingness_by_column": missing_rows,
        "numeric_summary": numeric_stats,
        "categorical_summary": categorical_stats,
    }
