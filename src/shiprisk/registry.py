"""MLflow experiment tracking + model registry with champion/challenger aliases and an
explicit, auditable promotion gate."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

# No outbound usage telemetry from training jobs or CI; no console hints.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
MODEL_NAME = "late-delivery-risk"

# Models are serialised with skops (no arbitrary pickle execution on load). Only these
# reviewed types may appear; anything new fails the save and needs a code review.
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.compose._column_transformer._RemainderColsList",
]


def setup(tracking_uri: str, experiment: str = "shiprisk") -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    return MlflowClient()


def log_candidate(
    name: str,
    pipe: Pipeline,
    params: dict[str, Any],
    metrics: dict[str, float],
    example: pd.DataFrame,
    tags: dict[str, str],
) -> str:
    """Log one trained candidate as a run and register it as a new model version."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=example.head(3),
            registered_model_name=MODEL_NAME,
            skops_trusted_types=TRUSTED_TYPES,
        )
        return str(run.info.run_id)


@dataclass(frozen=True)
class GateResult:
    promote: bool
    reasons: list[str]


def promotion_gate(
    challenger: dict[str, float],
    champion: dict[str, float] | None,
    slice_auc: dict[str, float],
    min_auc_gain: float = 0.002,
    max_ece: float = 0.05,
    min_slice_auc: float = 0.65,
) -> GateResult:
    """A challenger is promoted only if it is better on cost AND AUC, well calibrated, and
    no region slice falls below the floor. Every decision is explained."""
    reasons, ok = [], True
    if challenger["ece"] > max_ece:
        ok = False
        reasons.append(f"ECE {challenger['ece']:.3f} > {max_ece}")
    weak = {k: v for k, v in slice_auc.items() if v < min_slice_auc}
    if weak:
        ok = False
        reasons.append(f"weak slices: {weak}")
    if champion is not None:
        if challenger["roc_auc"] < champion["roc_auc"] + min_auc_gain:
            ok = False
            reasons.append(
                f"AUC {challenger['roc_auc']:.4f} not > champion "
                f"{champion['roc_auc']:.4f} + {min_auc_gain}"
            )
        if challenger["cost_per_shipment"] > champion["cost_per_shipment"]:
            ok = False
            reasons.append("higher business cost than champion")
    if ok:
        reasons.append("all gates passed")
    return GateResult(ok, reasons)


def set_alias(client: MlflowClient, alias: str, version: str) -> None:
    client.set_registered_model_alias(MODEL_NAME, alias, version)


def latest_version(client: MlflowClient, run_id: str) -> str:
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if mv.run_id == run_id:
            return str(mv.version)
    raise LookupError(run_id)


def load(alias: str = "champion") -> Pipeline:
    """Load by alias; the skops trusted-type list recorded at save time is enforced."""
    model: Pipeline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")
    return model
