"""Feature pipeline, candidate models, calibration and cost-optimal thresholding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["carrier", "origin_region", "dest_region", "service_level"]
NUMERIC = [
    "distance_km",
    "weight_kg",
    "warehouse_load_pct",
    "weather_severity",
    "ship_weekday",
    "promised_days",
]
BOOLEAN = ["is_holiday_week"]
FEATURES = [*CATEGORICAL, *NUMERIC, *BOOLEAN]
TARGET = "late"

# Business costs (per shipment): a missed late delivery triggers a complaint/churn risk;
# a false alarm costs a proactive notification and some support time.
COST_MISSED_LATE = 25.0
COST_FALSE_ALARM = 1.5

Array = npt.NDArray[np.float64]


def preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
            ("num", num, NUMERIC),
            ("bool", "passthrough", BOOLEAN),
        ]
    )


def candidates(seed: int = 0) -> dict[str, Any]:
    gbm = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        verbose=-1,
    )
    return {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000, C=0.5),
        "lightgbm": gbm,
        "lightgbm_calibrated": CalibratedClassifierCV(gbm, method="isotonic", cv=3),
    }


def build(estimator: Any) -> Pipeline:
    return Pipeline([("features", preprocessor()), ("model", estimator)])


def ece(y: Array, p: Array, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def expected_cost(y: Array, p: Array, threshold: float) -> float:
    flag = p >= threshold
    missed = ((y == 1) & ~flag).sum() * COST_MISSED_LATE
    alarms = ((y == 0) & flag).sum() * COST_FALSE_ALARM
    return float((missed + alarms) / len(y))


def best_threshold(y: Array, p: Array) -> float:
    grid = np.linspace(0.01, 0.9, 90)
    costs = [expected_cost(y, p, t) for t in grid]
    return float(grid[int(np.argmin(costs))])


@dataclass(frozen=True)
class Scores:
    roc_auc: float
    pr_auc: float
    brier: float
    ece: float
    cost_per_shipment: float
    threshold: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def score(y: Array, p: Array, threshold: float) -> Scores:
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return Scores(
        float(auc),
        float(average_precision_score(y, p)),
        float(brier_score_loss(y, p)),
        ece(y, p),
        expected_cost(y, p, threshold),
        threshold,
    )


def predict(pipe: Pipeline, df: pd.DataFrame) -> Array:
    return np.asarray(pipe.predict_proba(df[FEATURES])[:, 1], dtype=np.float64)
