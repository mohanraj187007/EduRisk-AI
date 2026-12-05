"""
Pydantic v2 Request & Response Schemas for Task 05 Real-Time Inference API.

Matches the exact 20 input features expected by Task 03's champion_model_pipeline.joblib
(Statlog German Credit schema reused from Task 02 & Task 03).
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CreditRiskFeatures(BaseModel):
    """Input features for a single credit/risk applicant record."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "applicant_id": "APP_1001",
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
        },
    )

    applicant_id: Optional[str] = Field(
        default=None,
        description="Optional tracking identifier echoed in response; strictly excluded from model features.",
    )
    checking_status: str = Field(..., min_length=1, description="Checking account balance tier.")
    duration: Optional[float] = Field(default=None, gt=0, le=120, description="Loan duration in months (1-120).")
    credit_history: str = Field(..., min_length=1, description="Past credit repayment history.")
    purpose: str = Field(..., min_length=1, description="Stated purpose of the credit request.")
    credit_amount: Optional[float] = Field(default=None, gt=0, le=100000, description="Requested credit amount (> 0).")
    savings_status: Optional[str] = Field(default=None, min_length=1, description="Savings account / bonds tier.")
    employment: Optional[str] = Field(default=None, min_length=1, description="Current employment tenure tier.")
    installment_commitment: float = Field(..., ge=1, le=10, description="Installment rate (% of disposable income tier).")
    personal_status: str = Field(..., min_length=1, description="Personal status category.")
    other_parties: str = Field(..., min_length=1, description="Other debtors or guarantors.")
    residence_since: Optional[float] = Field(default=None, ge=0, le=50, description="Years at current residence.")
    property_magnitude: Optional[str] = Field(default=None, min_length=1, description="Primary collateral/property asset.")
    age: Optional[float] = Field(default=None, ge=18, le=100, description="Applicant age in years (18-100).")
    other_payment_plans: Optional[str] = Field(default=None, min_length=1, description="Other installment plans.")
    housing: Optional[str] = Field(default=None, min_length=1, description="Housing status (own, rent, for free).")
    existing_credits: float = Field(..., ge=0, le=20, description="Number of existing credits at this institution.")
    job: Optional[str] = Field(default=None, min_length=1, description="Employment skill category.")
    num_dependents: float = Field(..., ge=0, le=20, description="Number of dependents.")
    own_telephone: str = Field(..., min_length=1, description="Registered telephone indicator.")
    foreign_worker: str = Field(..., min_length=1, description="Foreign worker indicator.")


class BatchPredictRequest(BaseModel):
    """Batch inference payload."""

    model_config = ConfigDict(extra="forbid")
    records: List[CreditRiskFeatures] = Field(..., min_length=1, max_length=500)


class ClassProbabilities(BaseModel):
    low_risk: float = Field(..., ge=0.0, le=1.0)
    high_risk: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Structured inference response including confidence and human-review status."""

    applicant_id: Optional[str] = None
    predicted_class: int = Field(..., ge=0, le=1)
    predicted_label: str
    probabilities: ClassProbabilities
    confidence: float = Field(..., ge=0.0, le=1.0)
    human_review_required: bool
    human_review_reason: str
    missing_features_imputed: int = Field(..., ge=0)
    model_version: str
    champion_model: str
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictionResponse(BaseModel):
    count: int
    model_version: str
    champion_model: str
    human_review_flagged_count: int
    total_latency_ms: float
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    champion_model: Optional[str] = None
    artifact_path: str
    message: str


class ModelInfoResponse(BaseModel):
    service_name: str
    model_version: str
    champion_model: str
    champion_key: Optional[str] = None
    selection_criterion: Optional[str] = None
    best_hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    cv_metrics: Dict[str, Any] = Field(default_factory=dict)
    test_metrics: Dict[str, Any] = Field(default_factory=dict)
    expected_features: List[str]
    transformed_feature_count: Optional[int] = None
    human_review_band: List[float]
