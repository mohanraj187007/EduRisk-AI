"""
Model Registry & Inference Manager for Task 05 REST API.

Loads the serialized Task 03 champion pipeline (`champion_model_pipeline.joblib`)
once at FastAPI startup without retraining.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.api_config import load_api_config, register_task05_packages, resolve_champion_paths
from src.schemas import CreditRiskFeatures

register_task05_packages()

logger = logging.getLogger("edurisk.api.registry")

EXPECTED_FEATURE_COLUMNS: List[str] = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]

_NUMERIC_COLUMNS = {
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
}


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a valid champion artifact is loaded."""


class ChampionModelManager:
    """Singleton-style lifecycle manager for the serialized Task 03 champion pipeline."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_api_config()
        self.paths = resolve_champion_paths(self.config)
        self.pipeline: Any = None
        self.summary: Dict[str, Any] = {}
        self.load_error: Optional[str] = None
        self.is_loaded: bool = False

    def load(
        self,
        model_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
    ) -> None:
        """Load the Task 03 champion joblib artifact and evaluation metadata once."""
        resolved_model = Path(model_path) if model_path else self.paths["champion_pipeline_path"]
        resolved_summary = Path(summary_path) if summary_path else self.paths["modeling_summary_path"]
        self.paths = {
            "champion_pipeline_path": resolved_model,
            "modeling_summary_path": resolved_summary,
        }

        self.is_loaded = False
        self.pipeline = None
        self.summary = {}
        self.load_error = None

        if not resolved_model.exists():
            self.load_error = (
                f"Champion model artifact not found at '{resolved_model}'. "
                "Run Task 03 modeling first: cd Task-03-Supervised-Modeling && "
                "..\\.venv\\Scripts\\python.exe -m src.run_modeling"
            )
            logger.error(self.load_error)
            return

        try:
            self.pipeline = joblib.load(resolved_model)
            if resolved_summary.exists():
                with open(resolved_summary, "r", encoding="utf-8") as f:
                    self.summary = json.load(f)
            self.is_loaded = True
            logger.info("Loaded Task 03 champion pipeline from %s", resolved_model)
        except Exception as exc:
            self.load_error = f"Failed to load champion pipeline from '{resolved_model}': {exc}"
            logger.exception("Failed to load champion model pipeline")

    def require_ready(self) -> None:
        if not self.is_loaded or self.pipeline is None:
            raise ModelNotReadyError(self.load_error or "Champion model pipeline is not loaded.")

    @property
    def model_version(self) -> str:
        return str(self.config.get("service", {}).get("model_version", "task03-champion-v1.0.0"))

    @property
    def champion_name(self) -> str:
        champ = self.summary.get("champion", {})
        if champ.get("champion_name"):
            return str(champ["champion_name"])
        if self.pipeline is not None and hasattr(self.pipeline, "named_steps"):
            clf = self.pipeline.named_steps.get("classifier")
            if clf is not None:
                return type(clf).__name__
        return "Task03ChampionPipeline"

    def get_model_info(self) -> Dict[str, Any]:
        self.require_ready()
        champ = self.summary.get("champion", {})
        gov = self.config.get("governance", {})

        transformed_count = None
        try:
            prep = self.pipeline.named_steps["preprocessor"]
            ct = prep.named_steps["column_transformer"]
            transformed_count = int(len(ct.get_feature_names_out()))
        except Exception:
            transformed_count = None

        return {
            "service_name": str(self.config.get("service", {}).get("name", "EduRisk-AI API")),
            "model_version": self.model_version,
            "champion_model": self.champion_name,
            "champion_key": champ.get("champion_key"),
            "selection_criterion": champ.get("selection_criterion"),
            "best_hyperparameters": champ.get("best_params", {}),
            "cv_metrics": champ.get("champion_cv_metrics", {}),
            "test_metrics": champ.get("champion_test_metrics", {}),
            "expected_features": EXPECTED_FEATURE_COLUMNS,
            "transformed_feature_count": transformed_count,
            "human_review_band": [
                float(gov.get("human_review_lower_threshold", 0.40)),
                float(gov.get("human_review_upper_threshold", 0.60)),
            ],
        }

    def _records_to_dataframe(self, records: List[CreditRiskFeatures]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for rec in records:
            raw = rec.model_dump()
            row: Dict[str, Any] = {}
            for col in EXPECTED_FEATURE_COLUMNS:
                val = raw.get(col)
                if val is None:
                    row[col] = np.nan
                elif col in _NUMERIC_COLUMNS:
                    row[col] = float(val)
                else:
                    row[col] = str(val)
            rows.append(row)

        df = pd.DataFrame(rows, columns=EXPECTED_FEATURE_COLUMNS)
        for col in EXPECTED_FEATURE_COLUMNS:
            if col in _NUMERIC_COLUMNS:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            else:
                s = df[col].astype(object)
                df[col] = s.where(pd.notna(s), np.nan)
        return df

    def predict_records(self, records: List[CreditRiskFeatures]) -> List[Dict[str, Any]]:
        self.require_ready()
        gov = self.config.get("governance", {})
        low_th = float(gov.get("human_review_lower_threshold", 0.40))
        high_th = float(gov.get("human_review_upper_threshold", 0.60))
        max_missing = int(gov.get("max_missing_optional_features", 5))

        t0 = time.perf_counter()
        df = self._records_to_dataframe(records)
        probs_all = self.pipeline.predict_proba(df)
        preds_all = (probs_all[:, 1] >= 0.5).astype(int)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_record_ms = total_ms / max(1, len(records))

        outputs: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            prob_low = float(probs_all[idx, 0])
            prob_high = float(probs_all[idx, 1])
            pred_cls = int(preds_all[idx])
            confidence = max(prob_low, prob_high)
            missing_cnt = int(df.iloc[idx].isna().sum())

            reasons: List[str] = []
            if low_th <= prob_high <= high_th:
                reasons.append(
                    f"High-risk probability ({prob_high:.3f}) falls inside uncertainty band [{low_th:.2f}, {high_th:.2f}]."
                )
            if missing_cnt > max_missing:
                reasons.append(
                    f"Elevated feature missingness ({missing_cnt} > {max_missing} optional fields imputed)."
                )

            human_review = len(reasons) > 0
            review_reason = (
                " ".join(reasons)
                if human_review
                else "High-confidence automated triage (outside uncertainty review band)."
            )

            outputs.append(
                {
                    "applicant_id": rec.applicant_id,
                    "predicted_class": pred_cls,
                    "predicted_label": "High Risk (1)" if pred_cls == 1 else "Low Risk (0)",
                    "probabilities": {
                        "low_risk": round(prob_low, 4),
                        "high_risk": round(prob_high, 4),
                    },
                    "confidence": round(confidence, 4),
                    "human_review_required": human_review,
                    "human_review_reason": review_reason,
                    "missing_features_imputed": missing_cnt,
                    "model_version": self.model_version,
                    "champion_model": self.champion_name,
                    "latency_ms": round(per_record_ms, 3),
                }
            )
        return outputs
