"""
FastAPI Microservice for Real-Time ML Inference (Task 05 Capstone).

Endpoints:
- GET  /health
- GET  /model/info
- POST /predict
- POST /predict/batch

Loads Task 03's serialized champion model + fitted preprocessing pipeline once at startup.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api_config import load_api_config, register_task05_packages
from src.model_registry import ChampionModelManager, ModelNotReadyError
from src.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    CreditRiskFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

register_task05_packages()

config = load_api_config()
logging.basicConfig(
    level=getattr(logging, str(config.get("service", {}).get("log_level", "INFO")).upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("edurisk.api")


def create_app(manager: Optional[ChampionModelManager] = None) -> FastAPI:
    """Application factory supporting clean dependency injection in tests and production startup."""
    model_manager = manager or ChampionModelManager(config=config)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if not model_manager.is_loaded:
            model_manager.load()
        app_instance.state.model_manager = model_manager
        yield
        logger.info("Shutting down EduRisk-AI Inference API.")

    app_instance = FastAPI(
        title="EduRisk-AI Real-Time Inference REST API",
        description=(
            "Production-style FastAPI microservice serving Task 03's Champion Classification Pipeline "
            "(DomainFeatureEngineer + ColumnTransformer + Tuned Classifier) with Pydantic validation, "
            "probability confidence scores, and Responsible AI human-review triage flags."
        ),
        version=str(config.get("service", {}).get("version", "1.0.0")),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app_instance.state.model_manager = model_manager

    @app_instance.exception_handler(ModelNotReadyError)
    async def model_not_ready_handler(request: Request, exc: ModelNotReadyError):
        logger.warning("503 ModelNotReady on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc), "error_code": "MODEL_NOT_READY"},
        )

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning("422 ValidationError on %s: %s", request.url.path, exc.errors())
        return JSONResponse(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            content={"detail": exc.errors(), "error_code": "INVALID_INPUT_PAYLOAD"},
        )

    @app_instance.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("500 Internal Server Error on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal inference error.", "error_code": "INTERNAL_ERROR"},
        )

    @app_instance.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health_check(request: Request) -> HealthResponse:
        mgr: ChampionModelManager = request.app.state.model_manager
        if mgr.is_loaded:
            return HealthResponse(
                status="healthy",
                model_loaded=True,
                model_version=mgr.model_version,
                champion_model=mgr.champion_name,
                artifact_path=str(mgr.paths["champion_pipeline_path"]),
                message="Champion pipeline loaded and ready for inference.",
            )
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_version=mgr.model_version,
            champion_model=None,
            artifact_path=str(mgr.paths["champion_pipeline_path"]),
            message=mgr.load_error or "Champion artifact not loaded.",
        )

    @app_instance.get("/model/info", response_model=ModelInfoResponse, tags=["Model Metadata"])
    def get_model_info(request: Request) -> ModelInfoResponse:
        mgr: ChampionModelManager = request.app.state.model_manager
        return ModelInfoResponse(**mgr.get_model_info())

    @app_instance.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict_single(payload: CreditRiskFeatures, request: Request) -> PredictionResponse:
        mgr: ChampionModelManager = request.app.state.model_manager
        result = mgr.predict_records([payload])[0]
        logger.info(
            "POST /predict applicant_id=%s pred=%s conf=%.4f review=%s",
            result["applicant_id"],
            result["predicted_class"],
            result["confidence"],
            result["human_review_required"],
        )
        return PredictionResponse(**result)

    @app_instance.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictionResponse:
        mgr: ChampionModelManager = request.app.state.model_manager
        t0 = time.perf_counter()
        results = mgr.predict_records(payload.records)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        review_cnt = sum(1 for r in results if r["human_review_required"])
        logger.info(
            "POST /predict/batch count=%d review_flagged=%d latency_ms=%.2f",
            len(results),
            review_cnt,
            total_ms,
        )
        return BatchPredictionResponse(
            count=len(results),
            model_version=mgr.model_version,
            champion_model=mgr.champion_name,
            human_review_flagged_count=review_cnt,
            total_latency_ms=total_ms,
            predictions=[PredictionResponse(**r) for r in results],
        )

    return app_instance


app = create_app()
