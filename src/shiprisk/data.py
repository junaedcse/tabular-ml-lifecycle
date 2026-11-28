"""Seeded shipment generator with realistic delay drivers and scheduled concept drift.

Months 1-6 follow one regime. From month 7 a regional carrier's on-time performance
degrades and winter weather intensifies: the kind of shift that silently erodes a
deployed model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CARRIERS = ["NorthStar", "Maple Freight", "QuickShip", "Pacific Lines", "Laurentian"]
REGIONS = ["ON", "QC", "BC", "AB", "MB", "NS"]
SERVICE = ["standard", "express", "economy"]


def generate(
    n_per_month: int = 4000, months: int = 9, seed: int = 42, drift_from_month: int = 7
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for m in range(1, months + 1):
        n = n_per_month
        drift = m >= drift_from_month
        df = pd.DataFrame(
            {
                "month": m,
                # from the drift month a regional carrier wins volume while its service degrades
                "carrier": rng.choice(
                    CARRIERS,
                    n,
                    p=[0.22, 0.16, 0.16, 0.12, 0.34] if drift else [0.3, 0.2, 0.2, 0.15, 0.15],
                ),
                "origin_region": rng.choice(REGIONS, n),
                "dest_region": rng.choice(REGIONS, n),
                "service_level": rng.choice(SERVICE, n, p=[0.6, 0.25, 0.15]),
                "distance_km": rng.gamma(2.2, 420, n).round(1),
                "weight_kg": rng.lognormal(1.6, 0.9, n).round(2),
                "warehouse_load_pct": np.clip(rng.normal(68 + 4 * (m % 3), 14, n), 5, 100).round(1),
                "weather_severity": np.clip(
                    rng.gamma(1.3 + (1.2 if drift else 0), 0.9, n), 0, 10
                ).round(2),
                "ship_weekday": rng.integers(0, 7, n),
                "is_holiday_week": rng.random(n) < (0.08 if m in (5, 9) else 0.02),
                "promised_days": rng.choice([1, 2, 3, 5, 7], n, p=[0.1, 0.25, 0.3, 0.25, 0.1]),
            }
        )
        cross = (df["origin_region"] != df["dest_region"]).astype(float)
        carrier_risk = df["carrier"].map(
            {
                "NorthStar": -0.3,
                "Maple Freight": 0.1,
                "QuickShip": 0.0,
                "Pacific Lines": 0.25,
                "Laurentian": 1.3 if drift else -0.1,
            }
        )
        logit = (
            -2.6
            + 0.0009 * df["distance_km"]
            - 0.32 * df["promised_days"]
            + 0.032 * (df["warehouse_load_pct"] - 65)
            + 0.38 * df["weather_severity"]
            + 0.55 * cross
            + 0.9 * df["is_holiday_week"]
            + carrier_risk
            + df["service_level"].map({"standard": 0.0, "express": -0.6, "economy": 0.5})
            + 0.25 * (df["ship_weekday"] >= 4)
            + 0.04 * np.log1p(df["weight_kg"])
            + 0.35 * (df["weather_severity"] > 4) * cross
        )
        df["late"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # realistic data-quality noise: a few missing loads, rare negative distances upstream bug
    miss = rng.random(len(out)) < 0.01
    out.loc[miss, "warehouse_load_pct"] = np.nan
    return out
