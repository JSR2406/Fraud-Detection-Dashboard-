# January 2027 ML roadmap checkpoint — Fraud Detection Dashboard

## Existing architecture and completed implementation

Streamlit + FastAPI, explicit demo/authorized IEEE-CIS ingestion, timestamp-group chronological partitioning, row-local feature schema, validation-only model/threshold selection, artifact provenance, and descriptive drift reports. See historical [implementation report](IMPLEMENTATION_REPORT.md); this checkpoint records a newer source state.

| Roadmap item | Current evidence | Remaining gate |
|---|---|---|
| Classification | Logistic Regression, Random Forest, LightGBM in `fraud_ml/models/train.py` | Prospective authorized real records, independent calibration and holdout |
| Anomaly discovery | New isolated `fraud_ml/models/anomaly_demo.py` fits an IsolationForest on synthetic first partition, cutoff from validation scores, held-out AP and amount-only comparison | No integration into fraud decisions; real-data performance and anomaly labels not established |
| Customer segmentation | `customer_intelligence.py` computes cutoff-safe RFM + KMeans + PCA; `segmentation_algorithms.py` compares KMeans/GMM/DBSCAN; `segmentation_temporal.py` evaluates early-fit/later snapshot stability | Separate from fraud scoring; internal cluster metrics are descriptive, not supervised fraud evidence |
| MLOps | `models/tuning.py`, `calibration.py`, `explain.py`, `mlops/tracking.py`, `registry.py`, `monitoring/drift.py` | Optuna/MLflow/SHAP integrations and local CI exist; not newly run on paid infrastructure, no registry promotion, real alerting or production calibration |
| Agentic AI | Not justified for fixed tabular scoring; use deterministic model and explicit review threshold | No invented LangGraph, RAG, MCP, A2A, or LLM claim |

## Actual fresh synthetic training on Jan 2 (preceding PR #7 exact head)

Source `6713645065bd4806bb7e751192c3e34a58fd7103`; Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, LightGBM 4.7.0; 5,000 generated rows seed 42. 3,500 chronological train, 750 validation, 750 held-out. No external records, provider, remote tracking, model registration or hyperparameter search. Validation AP selected LightGBM; validation calibration and selection share a partition. Test prevalence/no-skill AP 0.036.

| Candidate | Validation AP | Held-out AP | Held-out ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.38184 | 0.36723 | 0.72937 |
| Random Forest | 0.41954 | 0.28418 | 0.72973 |
| LightGBM (validation-selected) | 0.43630 | 0.31811 | 0.74279 |

Artifact SHA256 `4c36127b1e0ebce5dfe3a97ba44a42489db97ddf6c968c11ac232e254f2b9102` (local artifact only, not distributed or activated); dataset fingerprint `9dadf621fec9445f-fddcecc2`. Synthetic label generator creates amount/target correlation; the numbers cannot establish real fraud performance, transaction approval, realized losses/savings, or calibrated probability. The preceding exact-head CI [run 53143577353](https://github.com/JSR2406/Fraud-Detection-Dashboard-/actions/runs/53143577353) succeeded. No new real training or deploy.

## Reproduce isolated experiments on an approved compute environment, not a resource-constrained laptop

Use repository Python environment. Classification reproduction code avoids any remote tracking or registration:

```python
from fraud_ml.data.ingestion import load_dataset
from fraud_ml.models.train import train_models
from tempfile import TemporaryDirectory
data, source = load_dataset("demo", seed=42, sample_rows=5000)
with TemporaryDirectory() as output:
    result = train_models(data, seed=42, artifact_dir=output,
                          register=False, log_tracking=False,
                          tune_lightgbm_trials=0)
    print(result["best_name"])
```

Anomaly experiment: `python -m fraud_ml.models.anomaly_demo --rows 5000 --seed 42` prints metrics and source fingerprint only. Model fitting uses no labels; the review-rate cutoff uses validation scores, held-out labels only evaluate. Run `python -m pytest tests/test_anomaly_demo.py -q` and the existing full suite. Fresh cloud CPU run of the exact new experiment code (5,000 synthetic records) completed successfully. Frozen cutoff 0.566733; held-out anomaly AP 0.15416 versus amount-only AP 0.40947 and prevalence 0.036; flagged 5.73% of held-out records, precision 0.23256 and recall 0.37037. Validation anomaly AP 0.11126, amount-only AP 0.43965. The simpler amount baseline is materially stronger on this generator; do **not** promote the anomaly model. A separate 2,000-row repeat produced exactly the same report twice. No artifact serialized. Verify the new branch Actions result before claiming the full suite PASS.

## Unresolved production requirements

Confirm data rights and provenance; fit on authorized data with time-based and entity-aware splits, independent calibration, tuned alert budget, tenant authentication, validated business assumptions, monitored drift/restore, operator review, and security tests. No automated financial decisions. Preserve source and prior artifact rather than overwrite or publish executable serialized models.
