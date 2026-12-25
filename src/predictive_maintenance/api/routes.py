import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from predictive_maintenance.predictor import MaintenancePredictor, PredictionError
from predictive_maintenance.schemas import PredictionRequest, PredictionResponse, PredictionAuditRecord
from predictive_maintenance.repository.repository import (
    PredictionRepository,
    build_session_factory,
    init_db,
)

logger = logging.getLogger("uvicorn.error")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model_v1.joblib"))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./data/predictions.db")

@asynccontextmanager
async def lifespan(app: FastAPI):
    engine, session_factory = build_session_factory(DATABASE_URL)
    app.state.engine = engine
    app.state.repo = PredictionRepository(session_factory)

    try:
        app.state.predictor = MaintenancePredictor.from_artifact(MODEL_PATH)
        await init_db(engine)
    except Exception:
        logger.exception("Failed to initialize model or DB during startup")
        await engine.dispose()
        raise
    yield
    await engine.dispose()


app = FastAPI(lifespan=lifespan)


def get_predictor(request: Request) -> MaintenancePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded or failed to initialize.",
        )
    return predictor


def get_repository(request: Request) -> PredictionRepository:
    repo = getattr(request.app.state, "repo", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Repository not initialized.",
        )
    return repo


@app.exception_handler(PredictionError)
async def prediction_error_handler(request: Request, exc: PredictionError):
    logger.error(f"Prediction error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": str(exc)},
    )


@app.get("/health")
def health(request: Request):
    if getattr(request.app.state, "predictor", None) is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy"},
        )
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request_body: PredictionRequest,
    response: Response,
    predictor: MaintenancePredictor = Depends(get_predictor),
    repo: PredictionRepository = Depends(get_repository),
):
    predict_input = request_body.model_dump(by_alias=True)  # for predictor.predict(), expects aliases
    input_for_db = request_body.model_dump()  # snake_case for DB storage
    start = time.perf_counter()
    prediction = await run_in_threadpool(predictor.predict, predict_input)
    latency_ms = (time.perf_counter() - start) * 1000
    request_id = str(uuid.uuid4())
    response.headers["X-Request-ID"] = request_id
    try:
        await repo.add_prediction(
            request_id=request_id,
            model_version=prediction.model_version,
            input_json=input_for_db,
            failure_probability=prediction.failure_probability,
            is_failure_predicted=prediction.is_failure_predicted,
            risk_tier=prediction.risk_tier,
            threshold_applied=prediction.threshold_applied,
            latency_ms=latency_ms,
        )
    except Exception as ex:
        logger.error("Failed to persist prediction (request_id=%s): %s", request_id, ex, exc_info=True)
    return prediction.model_copy(update={"request_id": request_id})

@app.get("/predictions", response_model=List[PredictionAuditRecord])
async def get_predictions(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    repo: PredictionRepository = Depends(get_repository),
):
    records = await repo.list_predictions(limit=limit, offset=offset)
    return records
