"""Run the whole lifecycle end to end and publish its evidence.

python -m harness.run [--out results]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from harness.plots import grouped_bars, line_chart
from shiprisk import registry
from shiprisk.contracts import validate
from shiprisk.data import generate
from shiprisk.lifecycle import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    df = generate()
    bad = df[df.month == 1].copy()
    bad.loc[bad.index[:25], "carrier"] = "UnknownCarrier"
    bad.loc[bad.index[:10], "distance_km"] = -5.0
    contract_demo = validate(bad)

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        client = registry.setup(f"sqlite:///{tmp}/mlflow.db")
        res = run(df, client)
        versions = len(client.search_model_versions(f"name='{registry.MODEL_NAME}'"))

    cands = {
        t.name: {
            **{f"val_{k}": v for k, v in t.val.as_dict().items()},
            **{f"test_{k}": v for k, v in t.test.as_dict().items()},
        }
        for t in res.candidates
    }
    table = {
        "rows": len(df),
        "late_rate": round(float(df.late.mean()), 4),
        "candidates": cands,
        "selected": res.champion.name if res.aliases else None,
        "gates": res.gate_log,
        "monitoring": res.monthly,
        "drift_psi": {m: r.feature_psi for m, r in res.drift.items()},
        "registry": {"model_versions": versions, "alias_history": res.aliases},
        "contract_demo": {"ok": contract_demo.ok, "errors": contract_demo.errors},
    }
    (out / "metrics.json").write_text(json.dumps(table, indent=2, default=str) + "\n")

    grouped_bars(
        {
            n: {
                "roc_auc": c["test_roc_auc"],
                "pr_auc": c["test_pr_auc"],
                "1 - ece": 1 - c["test_ece"],
            }
            for n, c in cands.items()
        },
        ["roc_auc", "pr_auc", "1 - ece"],
        "Candidate models on held-out month 6",
        out / "candidates.png",
    )
    months = [r["month"] for r in res.monthly]
    line_chart(
        months,
        {
            "static model AUC": [r["static_auc"] for r in res.monthly],
            "monitored + retrained AUC": [r["managed_auc"] for r in res.monthly],
        },
        "Post-deployment AUC under concept drift (drift starts month 7)",
        "month",
        out / "drift_auc.png",
        ylim=(0.70, 0.80),
        ylabel="ROC-AUC",
    )
    line_chart(
        months,
        {
            "static model": [r["static_cost"] for r in res.monthly],
            "monitored + retrained": [r["managed_cost"] for r in res.monthly],
        },
        "Business cost per shipment (lower is better)",
        "month",
        out / "drift_cost.png",
        ylim=(0.90, 1.06),
        ylabel="cost units",
    )
    line_chart(
        months,
        {"max feature PSI": [r["max_feature_psi"] for r in res.monthly]},
        "Max feature PSI per month (alert at 0.2)",
        "month",
        out / "psi.png",
        ylim=None,
        ylabel="PSI",
    )

    print(json.dumps({k: table[k] for k in ("rows", "late_rate", "selected")}))
    for n, c in cands.items():
        print(
            f"{n:<22} test AUC {c['test_roc_auc']:.3f} PR {c['test_pr_auc']:.3f} "
            f"ECE {c['test_ece']:.3f} cost {c['test_cost_per_shipment']:.3f}"
        )
    for r in res.monthly:
        print(r)
    for g in res.gate_log:
        print(g)
    print("contract demo:", contract_demo.errors)


if __name__ == "__main__":
    main()
