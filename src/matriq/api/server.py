"""Optional local FastAPI backend for MATRIQ Virtual Creep-Test Lab."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from matriq.api.inference import get_engine
from matriq.models.baselines import CORE_ELEMENTS_ACTIVE
from matriq.physics.protocol_generator import generate_test_protocol, render_protocol_markdown

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BUNDLE_PATH = PROJECT_ROOT / "results" / "phase4" / "twin_bundle.json"

app = FastAPI(
    title="MATRIQ Virtual Creep-Test Lab API",
    version="0.1.0",
    description="Optional local inference & protocol backend for the MATRIQ digital twin.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    alloy_name: str = "Custom SX Alloy"
    temperature_C: float = Field(default=980.0, ge=700.0, le=1250.0)
    stress_MPa: float = Field(default=220.0, ge=50.0, le=900.0)
    rpm: float = Field(default=12000.0, ge=2000.0, le=20000.0)
    t_peak_C: float = Field(default=1050.0, ge=850.0, le=1200.0)
    Al: float = 5.6
    B: float = 0.0
    C: float = 0.0
    Co: float = 9.0
    Cr: float = 6.5
    Hf: float = 0.1
    Ir: float = 0.0
    Mo: float = 0.6
    Nb: float = 0.0
    Ni: float = 61.7
    Re: float = 3.0
    Ru: float = 0.0
    Si: float = 0.0
    Ta: float = 6.5
    Ti: float = 1.0
    W: float = 6.0
    Y: float = 0.0
    Zr: float = 0.0


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "matriq-api", "version": "0.1.0"}


@app.get("/api/bundle")
def get_static_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Static bundle not exported; run python -m matriq.api.export_static")
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    payload = req.model_dump()
    features = {k: float(payload[k]) for k in CORE_ELEMENTS_ACTIVE + ["temperature_C", "stress_MPa"]}
    engine = get_engine()
    return engine.predict_custom(
        features=features,
        rpm=req.rpm,
        t_peak_C=req.t_peak_C,
        alloy_name=req.alloy_name,
    )


@app.post("/api/protocol")
def protocol(req: PredictRequest) -> dict:
    res = predict(req)
    return res["test_protocol"]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("matriq.api.server:app", host="127.0.0.1", port=8000, reload=False)
