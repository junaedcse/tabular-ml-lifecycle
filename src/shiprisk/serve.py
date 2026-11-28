"""FastAPI scoring service that loads whatever model holds the ``champion`` alias."""

from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from shiprisk import registry
from shiprisk.data import CARRIERS, REGIONS, SERVICE
from shiprisk.model import FEATURES

THRESHOLD = float(os.environ.get("SHIPRISK_THRESHOLD", "0.06"))
app = FastAPI(title="late-delivery-risk", version="1.0")


DOMAINS = {
    "carrier": CARRIERS,
    "origin_region": REGIONS,
    "dest_region": REGIONS,
    "service_level": SERVICE,
}


class Shipment(BaseModel):
    carrier: str
    origin_region: str
    dest_region: str
    service_level: str
    distance_km: float = Field(ge=0, le=20000)
    weight_kg: float = Field(ge=0, le=5000)
    warehouse_load_pct: float | None = Field(default=None, ge=0, le=100)
    weather_severity: float = Field(ge=0, le=10)
    ship_weekday: int = Field(ge=0, le=6)
    is_holiday_week: bool = False
    promised_days: int = Field(ge=1, le=30)

    @field_validator("carrier", "origin_region", "dest_region", "service_level")
    @classmethod
    def _known_category(cls, v: str, info: object) -> str:
        field = getattr(info, "field_name", "")
        if v not in DOMAINS[field]:
            raise ValueError(f"{field} must be one of {DOMAINS[field]}")
        return v


class Prediction(BaseModel):
    late_probability: float
    notify_customer: bool
    model_alias: str = "champion"


@lru_cache(maxsize=1)
def model():  # type: ignore[no-untyped-def]
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        registry.setup(uri)
    return registry.load("champion")


@app.post("/predict", response_model=Prediction)
def predict(s: Shipment) -> Prediction:
    p = float(model().predict_proba(pd.DataFrame([s.model_dump()])[FEATURES])[0, 1])
    return Prediction(late_probability=round(p, 4), notify_customer=p >= THRESHOLD)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
