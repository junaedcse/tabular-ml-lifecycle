import numpy as np
import pandas as pd

from shiprisk.model import FEATURES, TARGET, best_threshold, build, candidates, ece, expected_cost
from shiprisk.monitoring import PSI_ALERT, drift_report, psi
from shiprisk.registry import promotion_gate


def test_metrics_helpers() -> None:
    y = np.array([0, 0, 1, 1], dtype=float)
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert ece(y, p) < 0.2
    assert expected_cost(y, p, 0.5) == 0.0
    assert expected_cost(y, p, 0.95) == 2 * 25 / 4
    assert 0.2 < best_threshold(y, p) <= 0.8


def test_lightgbm_beats_prior(df: pd.DataFrame) -> None:
    tr, te = df[df.month <= 4], df[df.month == 6]
    from sklearn.metrics import roc_auc_score

    aucs = {}
    for name in ("baseline_prior", "lightgbm"):
        pipe = build(candidates()[name]).fit(tr[FEATURES], tr[TARGET])
        aucs[name] = roc_auc_score(te[TARGET], pipe.predict_proba(te[FEATURES])[:, 1])
    assert aucs["lightgbm"] > aucs["baseline_prior"] + 0.15


def test_psi_detects_shift(df: pd.DataFrame) -> None:
    ref, cur = df[df.month == 5], df[df.month == 8]
    assert psi(ref.weather_severity, df[df.month == 6].weather_severity) < 0.1
    assert psi(ref.weather_severity, cur.weather_severity) >= PSI_ALERT
    assert psi(ref.carrier, cur.carrier) > psi(ref.carrier, df[df.month == 6].carrier)
    rep = drift_report(ref, cur, np.full(len(ref), 0.2), np.full(len(cur), 0.2), 0.70, 0.76)
    assert rep.retrain and any("AUC dropped" in r for r in rep.reasons)


def test_promotion_gate_explains_decisions() -> None:
    good = {"roc_auc": 0.80, "ece": 0.02, "cost_per_shipment": 0.9}
    champ = {"roc_auc": 0.78, "ece": 0.03, "cost_per_shipment": 1.0}
    assert promotion_gate(good, champ, {"ON": 0.8}).promote
    r = promotion_gate({**good, "ece": 0.09}, champ, {"ON": 0.5})
    assert not r.promote and len(r.reasons) == 2
    r = promotion_gate({**good, "roc_auc": 0.78, "cost_per_shipment": 1.1}, champ, {})
    assert not r.promote and "higher business cost than champion" in r.reasons
