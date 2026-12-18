from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

FEATURES = ["zone", "hour", "dow", "is_weekend", "lag_1", "lag_24", "lag_168", "roll_3"]

app = FastAPI(title="Ride Demand API", version="1.0")
model = joblib.load(Path(__file__).resolve().parent.parent / "model.joblib")


class DemandRequest(BaseModel):
    zone: int = Field(..., ge=1, le=265, description="NYC taxi zone ID")
    hour: int = Field(..., ge=0, le=23)
    dow: int = Field(..., ge=0, le=6, description="0=Monday ... 6=Sunday")
    lag_1: float = Field(..., ge=0, description="Pickups in the previous hour")
    lag_24: float = Field(..., ge=0, description="Pickups 24 hours ago")
    lag_168: float = Field(..., ge=0, description="Pickups 7 days ago")
    roll_3: float = Field(..., ge=0, description="Average of the last 3 hours")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: DemandRequest):
    row = req.model_dump()
    row["is_weekend"] = int(row["dow"] >= 5)
    X = pd.DataFrame([row])[FEATURES]
    pred = max(float(model.predict(X)[0]), 0.0)
    return {"zone": req.zone, "predicted_demand": round(pred, 2)}