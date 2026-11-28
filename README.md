<div align="center">

# Tabular ML Lifecycle: Late-Delivery Risk

**From raw shipments to a monitored, self-correcting production model: data contracts → training → MLflow registry → promotion gates → serving → drift detection → retraining**

[![CI](https://github.com/junaedcse/tabular-ml-lifecycle/actions/workflows/ci.yml/badge.svg)](https://github.com/junaedcse/tabular-ml-lifecycle/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-candidate-9ACD32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)
![skops](https://img.shields.io/badge/serialisation-skops%20(no%20pickle)-6B7280)
![Coverage](https://img.shields.io/badge/coverage-98%25-22C55E)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)

</div>

---

> [!IMPORTANT]
> **What this achieves.** A complete, automated model lifecycle on 36,000 shipments over 9 months, with concept drift starting in month 7 (a regional carrier gains volume while its service degrades, and winter weather intensifies). Monitoring flags the drift immediately (max PSI **1.02**). The promotion gate **rejects** the first retrained model, which has *better AUC but poor calibration*, and promotes a sound one a month later. By month 9 the managed model reaches **ROC-AUC 0.788 vs 0.740** and **8% lower business cost per shipment** than the same model left unmonitored. Every decision is logged in MLflow and explained.

## Results

### 1 · Model selection (held-out month 6)

| Candidate | ROC-AUC | PR-AUC | ECE ↓ | Business cost / shipment ↓ | Selected |
|---|:---:|:---:|:---:|:---:|:---:|
| Prior (baseline) | 0.500 | 0.193 | 0.011 | 1.210 | |
| **Logistic regression** | **0.763** | **0.465** | **0.011** | **1.140** | ✅ |
| LightGBM | 0.745 | 0.444 | 0.017 | 1.167 | |
| LightGBM + isotonic calibration | 0.748 | 0.446 | 0.013 | 1.149 | |

> [!NOTE]
> **The simpler model won, and was shipped.** Delay risk here is mostly additive (distance, promised days, load, weather, carrier), so gradient boosting has little to add, and its extra variance costs more than it gains. Selection is by *validation* business cost, never by test metrics.

<p align="center"><img src="results/candidates.png" width="80%" alt="Candidates"/></p>

### 2 · Post-deployment: static vs. monitored + retrained

| Month | Max feature PSI | Retrain triggered | Gate decision | Static AUC | **Managed AUC** | Static cost | **Managed cost** |
|:---:|:---:|:---:|---|:---:|:---:|:---:|:---:|
| 7 | **1.02** 🔴 | ✅ | ❌ rejected: ECE 0.057 > 0.05 | 0.744 | 0.744 | 1.014 | 1.014 |
| 8 | 0.90 🔴 | ✅ | ✅ promoted (v5) | 0.735 | 0.735 | 0.987 | 0.987 |
| 9 | 0.31 🔴 | ✅ | ✅ promoted (v6) | 0.740 | **0.788** | 1.032 | **0.950** |

<table>
<tr>
<td width="50%"><img src="results/drift_auc.png" alt="AUC under drift"/></td>
<td width="50%"><img src="results/drift_cost.png" alt="Cost under drift"/></td>
</tr>
</table>

**Why the month-7 rejection matters:** the challenger had a clearly higher holdout AUC (0.775 vs 0.742), and an AUC-only gate would have shipped it. It was trained on half a month of the new regime, so its probabilities were miscalibrated, and downstream thresholds (who gets a proactive notification) would have misfired. The gate held the line until a well-calibrated model was available.

### 3 · Data contracts block bad batches

A corrupted batch (unknown carrier codes and negative distances from an upstream bug) is rejected before it can train or be scored:

```text
carrier: unexpected categories ['UnknownCarrier']
distance_km: 10 values < 0
```

## Lifecycle architecture

```mermaid
flowchart LR
    D[(Shipments<br/>monthly batches)]:::data --> C{Data contract<br/>types · ranges ·<br/>categories · nulls}:::gate
    C -- fail --> X([Batch quarantined]):::err
    C -- pass --> T[Train candidates<br/>prior · LR · LGBM · LGBM+iso]:::step
    T --> S[Select on validation<br/>business cost]:::step
    S --> G{Promotion gate<br/>AUC↑ · cost↓ · ECE ·<br/>slice floors}:::gate
    G -- pass --> R[(MLflow registry<br/>@champion)]:::reg
    G -- fail --> L[(Logged as<br/>@challenger)]:::reg
    R --> API[FastAPI<br/>/predict]:::serve
    API --> M[Monitor<br/>PSI · prediction drift ·<br/>AUC on late labels]:::step
    M -- drift --> RT[Retrain on sliding window<br/>+ half of new month]:::step
    RT --> G

    classDef data fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef gate fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef err fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    classDef step fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef reg fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef serve fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
```

| Stage | Implementation | Guardrail |
|---|---|---|
| Data contract | [`contracts.py`](src/shiprisk/contracts.py): typed columns, ranges, allowed categories, null budgets | Pipeline refuses to train on a failing batch |
| Features | `ColumnTransformer` fitted on train only; shipped *inside* the model artifact | No training/serving skew |
| Thresholding | Cost-optimal threshold (missed late = 25, false alarm = 1.5) chosen on validation | Business-aligned decisions |
| Tracking | MLflow runs: params, val/test metrics, tags (stage, trigger reason) | Full lineage |
| Registry | Versions + `@champion` / `@challenger` aliases | Serving resolves the alias, not a hard-coded version |
| Promotion gate | AUC gain, lower cost, ECE ≤ 0.05, per-region AUC ≥ 0.65 (slices ≥ 200 rows) | Explicit, logged reasons for every decision |
| Serialisation | **skops** with a reviewed trusted-type allowlist | Loading a model cannot execute arbitrary code |
| Monitoring | PSI per feature and on predictions; AUC on late-arriving labels | Retrain trigger with recorded reasons |
| Retraining | Sliding window + half of the new month; the other half is the gate's holdout | **No future data** in promotion decisions |

## Quickstart

```bash
git clone https://github.com/junaedcse/tabular-ml-lifecycle.git
cd tabular-ml-lifecycle
python -m venv .venv && source .venv/bin/activate
make install
make all                  # lint → mypy --strict → tests → full 9-month lifecycle
```

**Run the lifecycle against your own MLflow**

```python
from shiprisk import registry
from shiprisk.data import generate
from shiprisk.lifecycle import run

client = registry.setup("sqlite:///mlflow.db")      # or an MLflow server URL
result = run(generate(), client)
result.gate_log        # every promotion decision with reasons
result.monthly         # static vs. managed performance per month
```

**Serve the champion**

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uvicorn shiprisk.serve:app --port 8080          # or: docker build -t shiprisk . && docker run ...
curl -s localhost:8080/predict -H 'content-type: application/json' -d '{
  "carrier":"Laurentian","origin_region":"ON","dest_region":"QC","service_level":"standard",
  "distance_km":540,"weight_kg":3.2,"warehouse_load_pct":81,"weather_severity":5.5,
  "ship_weekday":4,"is_holiday_week":false,"promised_days":2}'
# → {"late_probability": <0-1>, "notify_customer": <prob ≥ cost-optimal threshold>, "model_alias": "champion"}
```

## Evaluation methodology

* **Data:** seeded generator ([`data.py`](src/shiprisk/data.py)), 4,000 shipments/month × 9 months, late rate 26%. Delay risk depends on distance, promised days, warehouse load, weather (with a cross-region interaction), carrier, service level, weekday and holidays. 1% of warehouse-load values are missing.
* **Drift (month ≥ 7):** the Laurentian carrier's share grows from 15% to 34% while its delay propensity rises; weather severity increases.
* **Splits are temporal:** train on months 1–4, select and threshold on month 5, test on month 6, monitor months 7–9.
* **Fair comparison:** "static" is the identical champion, never retrained. "Managed" applies the monitoring, retraining and gate policy.

## Engineering notes

* **No telemetry:** `MLFLOW_DISABLE_TELEMETRY` and `DO_NOT_TRACK` are set by the code and the container, so training jobs make no outbound usage calls.
* **Reproducible:** seeded data and models; the harness rebuilds a fresh MLflow SQLite registry on every run.
* **Tests (9):** contracts, metrics, PSI, gate logic, and an **integration test with a real MLflow registry**: train → register → alias → serve over FastAPI.

## Project layout

```text
src/shiprisk/
├── data.py          # seeded shipments with scheduled drift
├── contracts.py     # data contract + validation report
├── model.py         # features, candidates, calibration metrics, cost-optimal threshold
├── registry.py      # MLflow tracking/registry, skops allowlist, promotion gate
├── monitoring.py    # PSI, drift report, retrain trigger
├── lifecycle.py     # orchestration of every stage
└── serve.py         # FastAPI scoring by registry alias
harness/run.py       # end-to-end run → results/
```

## Quality gates

```text
ruff ✔   mypy --strict ✔   pytest ✔ 9 passed (98% coverage, incl. real MLflow)   lifecycle ✔ in CI
```

## Limitations & next steps

- [ ] Orchestrate with Airflow/Prefect and schedule monthly monitoring
- [ ] Shadow deployment of challengers before promotion
- [ ] Segment-level drift attribution (which carrier/region drove the PSI)
- [ ] Feature store integration for point-in-time-correct training sets

## License

MIT © Md Junaedur Rahman
