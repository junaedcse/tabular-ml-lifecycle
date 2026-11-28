"""Orchestrates the full lifecycle; each stage is a small, testable function.

validate -> train candidates -> select on validation -> gate -> register (champion)
-> monitor monthly -> retrain on trigger -> gate challenger -> promote
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from shiprisk import registry
from shiprisk.contracts import validate
from shiprisk.model import (
    FEATURES,
    TARGET,
    Scores,
    best_threshold,
    build,
    candidates,
    predict,
    score,
)
from shiprisk.monitoring import DriftReport, drift_report


@dataclass
class Trained:
    name: str
    pipe: Pipeline
    val: Scores
    test: Scores
    run_id: str = ""


@dataclass
class LifecycleResult:
    candidates: list[Trained]
    champion: Trained
    gate_log: list[dict[str, Any]] = field(default_factory=list)
    monthly: list[dict[str, Any]] = field(default_factory=list)
    drift: dict[int, DriftReport] = field(default_factory=dict)
    aliases: list[dict[str, str]] = field(default_factory=list)


def slice_auc(
    pipe: Pipeline, df: pd.DataFrame, col: str = "dest_region", min_rows: int = 200
) -> dict[str, float]:
    """AUC per slice. Slices below ``min_rows`` are skipped: their AUC is too noisy to
    gate on (a 120-row slice swings several AUC points between resamples)."""
    p = predict(pipe, df)
    out = {}
    for k, idx in df.groupby(col).indices.items():
        y = df[TARGET].to_numpy()[idx]
        if len(idx) >= min_rows and len(np.unique(y)) > 1:
            out[str(k)] = round(float(roc_auc_score(y, p[idx])), 4)
    return out


def train_candidates(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, seed: int = 0
) -> list[Trained]:
    out = []
    for name, est in candidates(seed).items():
        pipe = build(est).fit(train[FEATURES], train[TARGET])
        pv, pt = predict(pipe, val), predict(pipe, test)
        thr = best_threshold(val[TARGET].to_numpy(), pv)
        out.append(
            Trained(
                name,
                pipe,
                score(val[TARGET].to_numpy(), pv, thr),
                score(test[TARGET].to_numpy(), pt, thr),
            )
        )
    return out


def run(
    df: pd.DataFrame,
    client: MlflowClient,
    train_months: tuple[int, int] = (1, 4),
    val_month: int = 5,
    test_month: int = 6,
    monitor_months: tuple[int, ...] = (7, 8, 9),
    retrain: bool = True,
) -> LifecycleResult:
    for m, batch in df.groupby("month"):
        contract = validate(batch)
        if not contract.ok:
            raise ValueError(f"month {m} failed data contract: {contract.errors}")
    tr = df[df.month.between(*train_months)]
    va, te = df[df.month == val_month], df[df.month == test_month]

    trained = train_candidates(tr, va, te)
    for t in trained:
        t.run_id = registry.log_candidate(
            t.name,
            t.pipe,
            {"model": t.name, "train_months": train_months},
            {
                **{f"val_{k}": v for k, v in t.val.as_dict().items()},
                **{f"test_{k}": v for k, v in t.test.as_dict().items()},
            },
            te[FEATURES],
            {"stage": "initial"},
        )
    best = min(trained, key=lambda t: (t.val.cost_per_shipment, -t.val.roc_auc))
    gate = registry.promotion_gate(best.test.as_dict(), None, slice_auc(best.pipe, te))
    result = LifecycleResult(trained, best)
    result.gate_log.append(
        {"candidate": best.name, "promote": gate.promote, "reasons": gate.reasons}
    )
    if not gate.promote:
        raise RuntimeError(f"no model passed the gate: {gate.reasons}")
    version = registry.latest_version(client, best.run_id)
    registry.set_alias(client, "champion", version)
    result.aliases.append(
        {"alias": "champion", "version": version, "model": best.name, "at_month": str(test_month)}
    )

    champion = best
    static = best  # what you'd have without monitoring
    ref_pred = predict(champion.pipe, te)
    window_start = train_months[0]
    for m in monitor_months:
        cur = df[df.month == m]
        y = cur[TARGET].to_numpy()
        p_champ, p_static = predict(champion.pipe, cur), predict(static.pipe, cur)
        rep = drift_report(
            te, cur, ref_pred, p_champ, float(roc_auc_score(y, p_champ)), champion.test.roc_auc
        )
        result.drift[m] = rep
        result.monthly.append(
            {
                "month": m,
                "static_auc": round(float(roc_auc_score(y, p_static)), 4),
                "static_cost": round(
                    score(y, p_static, static.test.threshold).cost_per_shipment, 4
                ),
                "managed_auc": round(float(roc_auc_score(y, p_champ)), 4),
                "managed_cost": round(
                    score(y, p_champ, champion.test.threshold).cost_per_shipment, 4
                ),
                "max_feature_psi": round(rep.max_psi, 4),
                "retrain_triggered": rep.retrain,
                "champion": champion.name + f"@v{result.aliases[-1]['version']}",
            }
        )
        if retrain and rep.retrain:
            # Month m labels have just arrived. Split them: half joins the training window,
            # half is a holdout for the gate. No later month is ever used for the decision.
            cur_fit = cur.sample(frac=0.5, random_state=m)
            cur_hold = cur.drop(cur_fit.index)
            window_start = max(window_start, m - 3)
            new_tr = pd.concat([df[df.month.between(window_start, m - 1)], cur_fit])
            challenger = next(
                t for t in train_candidates(new_tr, cur_fit, cur_hold) if t.name == champion.name
            )
            champ_hold = score(
                cur_hold[TARGET].to_numpy(),
                predict(champion.pipe, cur_hold),
                champion.test.threshold,
            )
            g = registry.promotion_gate(
                challenger.test.as_dict(),
                champ_hold.as_dict(),
                slice_auc(challenger.pipe, cur_hold),
            )
            result.gate_log.append(
                {
                    "month": m,
                    "candidate": f"{challenger.name} (retrained)",
                    "promote": g.promote,
                    "reasons": g.reasons,
                    "challenger_holdout": challenger.test.as_dict(),
                    "champion_holdout": champ_hold.as_dict(),
                }
            )
            challenger.run_id = registry.log_candidate(
                f"{challenger.name}-retrain-m{m}",
                challenger.pipe,
                {"model": challenger.name, "train_months": (window_start, m)},
                {f"holdout_{k}": v for k, v in challenger.test.as_dict().items()},
                cur_hold[FEATURES],
                {"stage": "retrain", "trigger": "; ".join(rep.reasons)},
            )
            v = registry.latest_version(client, challenger.run_id)
            registry.set_alias(client, "challenger", v)
            result.aliases.append(
                {"alias": "challenger", "version": v, "model": challenger.name, "at_month": str(m)}
            )
            if g.promote:
                registry.set_alias(client, "champion", v)
                result.aliases.append(
                    {
                        "alias": "champion",
                        "version": v,
                        "model": challenger.name,
                        "at_month": str(m),
                    }
                )
                champion = challenger
                te = cur  # new drift reference: the month the new champion was fit on
                ref_pred = predict(champion.pipe, cur)
    return result
