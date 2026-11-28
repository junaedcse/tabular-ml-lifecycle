import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shiprisk import lifecycle, registry, serve


def test_full_lifecycle_with_real_mlflow(
    df: pd.DataFrame, tracking: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = registry.setup(tracking)
    original = lifecycle.candidates
    monkeypatch.setattr(
        lifecycle,
        "candidates",
        lambda seed=0: {
            k: v
            for k, v in original(seed).items()
            if k in ("baseline_prior", "logistic_regression")
        },
    )
    res = lifecycle.run(df, client, monitor_months=(7, 8))
    assert res.champion.name == "logistic_regression"
    assert {a["alias"] for a in res.aliases} >= {"champion"}
    assert len(res.monthly) == 2 and res.monthly[0]["retrain_triggered"]
    champion_alias = client.get_model_version_by_alias(registry.MODEL_NAME, "champion")
    last_champion = [a for a in res.aliases if a["alias"] == "champion"][-1]
    assert str(champion_alias.version) == last_champion["version"]

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    serve.model.cache_clear()
    api = TestClient(serve.app)
    row = df.drop(columns=["month", "late"]).iloc[0].to_dict()
    row["is_holiday_week"] = bool(row["is_holiday_week"])
    r = api.post("/predict", json=row)
    assert r.status_code == 200 and 0 <= r.json()["late_probability"] <= 1
    assert api.post("/predict", json={**row, "distance_km": -3}).status_code == 422
    assert api.get("/healthz").json() == {"status": "ok"}


def test_contract_failure_stops_pipeline(df: pd.DataFrame, tracking: str) -> None:
    bad = df.copy()
    bad.loc[bad.index[:5], "service_level"] = "teleport"
    with pytest.raises(ValueError, match="data contract"):
        lifecycle.run(bad, registry.setup(tracking))


def test_unknown_category_rejected_by_api() -> None:
    api = TestClient(serve.app)
    r = api.post(
        "/predict",
        json={
            "carrier": "Nope",
            "origin_region": "ON",
            "dest_region": "QC",
            "service_level": "standard",
            "distance_km": 10,
            "weight_kg": 1,
            "weather_severity": 1,
            "ship_weekday": 1,
            "promised_days": 2,
        },
    )
    assert r.status_code == 422
