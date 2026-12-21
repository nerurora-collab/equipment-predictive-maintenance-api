import os
from pathlib import Path
import logging
from contextlib import asynccontextmanager  # <-- Import added here
from fastapi import FastAPI, Depends, HTTPException, status, Request
from fastapi.responses import JSONResponse
from predictive_maintenance.predictor import MaintenancePredictor, PredictionError
from predictive_maintenance.schemas import PredictionRequest, PredictionResponse
logger = logging.getLogger("uvicorn.error")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model_pipeline.joblib"))

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor = MaintenancePredictor.from_artifact(MODEL_PATH)
        app.state.predictor = predictor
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
):
    input_data = request_body.model_dump(by_alias=True)
    try:
        result = predictor.predict(input_data)
        return result
    except PredictionError as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))