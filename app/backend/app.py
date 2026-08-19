"""
Cataria HDB Resale Valuation API
Run: uvicorn app:app --reload --port 8000
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from predictor import HDBPricePredictor

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'hdb_resale_model.pkl')

app = FastAPI(title="Cataria HDB Resale Valuation API", version="1.0")

# Allow the static frontend (served from any origin/local file) to call this API.
# For production, replace "*" with Cataria's actual frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = HDBPricePredictor(MODEL_PATH)


class ValuationRequest(BaseModel):
    flat_type: str
    town: str
    flat_model: str
    floor_area_sqm: float
    storey_mid: float
    remaining_lease_years: float
    flat_age: float
    txn_year: int
    txn_month: int
    interval: float = 0.90


@app.get("/api/meta")
def get_meta():
    """Returns model metadata, valid category options, and typical numeric ranges —
    used by the frontend to populate dropdowns and validate input client-side."""
    return predictor.metadata()


@app.post("/api/predict")
def predict(req: ValuationRequest):
    record = req.dict(exclude={"interval"})
    result = predictor.predict(record, interval=req.interval)
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": predictor.bundle["version"]}
