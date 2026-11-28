"""Drift monitoring: Population Stability Index per feature, prediction drift, and a
retraining trigger combining drift with observed performance decay."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from shiprisk.model import CATEGORICAL, NUMERIC

PSI_WARN, PSI_ALERT = 0.1, 0.2


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    if expected.name in CATEGORICAL or expected.dtype == object:
        cats = sorted(set(expected.dropna()) | set(actual.dropna()))
        e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.nanquantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected.dropna(), edges)[0] / max(1, expected.notna().sum())
        a = np.histogram(actual.dropna(), edges)[0] / max(1, actual.notna().sum())
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class DriftReport:
    feature_psi: dict[str, float]
    prediction_psi: float
    auc: float | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def max_psi(self) -> float:
        return max(self.feature_psi.values())

    @property
    def retrain(self) -> bool:
        return bool(self.reasons)


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    ref_pred: npt.NDArray[np.float64],
    cur_pred: npt.NDArray[np.float64],
    auc: float | None,
    ref_auc: float,
    max_auc_drop: float = 0.03,
) -> DriftReport:
    feats = {c: round(psi(reference[c], current[c]), 4) for c in [*CATEGORICAL, *NUMERIC]}
    pred = round(psi(pd.Series(ref_pred, name="p"), pd.Series(cur_pred, name="p")), 4)
    rep = DriftReport(feats, pred, auc)
    alerts = [f for f, v in feats.items() if v >= PSI_ALERT]
    if alerts:
        rep.reasons.append(f"feature drift PSI>={PSI_ALERT}: {', '.join(alerts)}")
    if pred >= PSI_ALERT:
        rep.reasons.append(f"prediction drift PSI={pred}")
    if auc is not None and ref_auc - auc > max_auc_drop:
        rep.reasons.append(f"AUC dropped {ref_auc - auc:.3f} (> {max_auc_drop})")
    return rep
