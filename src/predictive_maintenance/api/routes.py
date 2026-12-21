import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from predictive_maintenance.predictor import MaintenancePredictor, PredictionError
from predictive_maintenance.schemas import PredictionRequest, PredictionResponse

logger = logging.getLogger("uvicorn.error")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model_v1.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = MaintenancePredictor.from_artifact(MODEL_PATH)
    except Exception:
        logger.exception("Failed to load model artifact during startup")
        raise
    yield


app = FastAPI(lifespan=lifespan)


def get_predictor(request: Request) -> MaintenancePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded or failed to initialize.",
        )
    return predictor


@app.get("/health")
def health(request: Request):
    if getattr(request.app.state, "predictor", None) is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy"},
        )
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request_body: PredictionRequest,
    predictor: MaintenancePredictor = Depends(get_predictor),
) -> PredictionResponse:
    input_data = request_body.model_dump(by_alias=True)
    try:
        return predictor.predict(input_data)
    except PredictionError as ex:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(ex),
        ) from ex