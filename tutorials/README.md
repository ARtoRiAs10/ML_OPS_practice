# Tutorials & standard docs — ML_OPS_practice

Concept tutorials (read in order for the full lifecycle), then runnable projects in `../examples/`.

| # | Tutorial | Covers |
|---|---|---|
| 0 | [Standard architecture](00-standard-architecture.md) | The canonical train→evaluate→register→serve→monitor layout used by this repo |
| 1 | [Experiment tracking](01-experiment-tracking.md) | Parameters/metrics/artifacts per run; local `metrics.json` today, MLflow path |
| 2 | [Data versioning](02-data-versioning.md) | DVC / Git-LFS / object-storage patterns; dataset cards |
| 3 | [Model registry & rollback](03-model-registry.md) | Versioned artifacts, checksums, `load_version` rollback drills |
| 4 | [Evaluation & quality gates](04-evaluation-and-gates.md) | Held-out sets, PR-AUC vs accuracy, F1 gates, CV spread |
| 5 | [Drift monitoring](05-drift-monitoring.md) | PSI thresholds, retraining triggers, what to alert on |
| 6 | [Deployment strategies](06-deployment-strategies.md) | Shadow/canary/blue-green, serving contracts, rollback |
| 7 | [CI/CD for ML](07-cicd-for-ml.md) | How this repo's CI gates data/model/code changes |

Runnable projects: `../examples/01` is the core pipeline (src), `churn_classification.py` (intermediate), `house_price_regression.py` + `anomaly_detection.py` (advanced).
