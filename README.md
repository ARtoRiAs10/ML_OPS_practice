# ML_OPS_practice

Production-grade MLOps practice pipeline: **train → evaluate → quality-gate → register → serve → drift-check**, with reproducible seeded runs, versioned checksum-verified artifacts, TDD/BDD tests, and Docker deployment. (It replaces an empty course template — python 3.8 + TensorFlow/GPT-2-at-import — whose name promised MLOps but contained none; see [AUDIT.md](AUDIT.md).)

## Quick start
```bash
pip install -e .
mlops-practice train                 # trains, gates (F1>=0.80), registers artifacts/classifier/v001/
mlops-practice evaluate              # latest registered metrics
PYTHONPATH=src uvicorn mlops_practice.serving:app --port 8000   # /health /ready /predict
docker build -t mlops-practice . && docker run -p 8000:8000 mlops-practice   # trains at build, then serves
```

## Tests & benchmarks
```bash
pip install -r requirements-dev.txt
ruff check . && PYTHONPATH=src python -m pytest -q --cov=src/mlops_practice
PYTHONPATH=src python benchmarks/bench.py
```

## Benchmark results (measured — [BENCHMARKS.md](BENCHMARKS.md))
| n_samples | Production accuracy | Dummy baseline | Improvement | F1 (gate ≥0.80) |
|---|---|---|---|---|
| 2,000 | 80.25% | 50.00% | **+30.25 pp** | 0.8049 |
| 50,000 | 84.80% | 50.03% | **+34.77 pp** | 0.8470 |

Tests: **19 passing**, 89% coverage of the core package (examples covered by metric-threshold tests) (`src/mlops_practice`).

## What improved — X improved Y by doing Z
| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Template only: py3.8 EOL, TF 2.9/GPT-2 loaded at import, no training/eval/tests | Working MLOps loop | Real pipeline in `src/mlops_practice/` (data→features→train→evaluate→registry→serving→drift), slim current deps |
| Unbounded `/generate`, no health | Validated serving | Model loaded once at startup (checksum-verified), `/health`+`/ready`, feature-count validation (422) |
| Nothing reproducible | Seeded, gated, versioned runs | `TrainConfig` (seed/sizes/gate) + stratified splits + F1 gate (failed runs register nothing) + registry `v001…` with model cards & SHA-256 |
| Scaler-before-split leakage risk (typical template pattern) | Leakage-safe preprocessing | `StandardScaler` inside the sklearn Pipeline (fit on train only) |
| 0 tests | **16 tests (TDD+BDD), 89% cov** | Unit (split determinism, PSI, config), integration (train→register→tamper-reject, serving, CLI), Gherkin scenarios in `tests/bdd/` |
| Accuracy unmeasured | **+30.25→+34.77 pp vs dummy** | `benchmarks/bench.py`: production Pipeline vs majority-class baseline across 2k/10k/50k samples |

## Examples & tutorials (intermediate → advanced)
| Project | Level | Lesson | Run |
|---|---|---|---|
| Core pipeline (`src/`, CLI) | beginner→intermediate | seeded train/gate/register/serve/drift | `mlops-practice train` |
| `examples/churn_classification.py` | intermediate | imbalanced data: PR-AUC + recall, not accuracy (PR-AUC 0.9125, churn recall 0.8527 @16% base rate) | `PYTHONPATH=src:. python examples/churn_classification.py` |
| `examples/house_price_regression.py` | advanced | CV mean±std RMSE (48.36±2.48), out-of-fold residual diagnostics | `PYTHONPATH=src:. python examples/house_price_regression.py` |
| `examples/anomaly_detection.py` | advanced | IsolationForest, precision/recall @2% contamination (0.68/0.68) | `PYTHONPATH=src:. python examples/anomaly_detection.py` |

Standard docs: [`tutorials/`](tutorials/README.md) — 00 architecture · 01 experiment tracking · 02 data versioning · 03 registry & rollback · 04 evaluation & gates · 05 drift monitoring · 06 deployment strategies · 07 CI/CD for ML — plus [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and the dataset/model cards.

## Architecture
```mermaid
flowchart LR
  CFG["config<br/>TrainConfig (seed, gate)"] --> DATA["data<br/>synthetic / validated CSV + stratified split"]
  DATA --> FEAT["features<br/>Pipeline: scaler+logreg (train-only fit)"]
  FEAT --> TRAIN["train + evaluate<br/>F1 quality gate"]
  TRAIN --> REG["registry<br/>vNNN + metrics + model card + SHA-256"]
  REG --> SERVE["serving (FastAPI)<br/>/health /ready /predict"]
  REG --> DRIFT["drift<br/>PSI per feature"]
  CLI["cli: train | evaluate | drift"] -.-> TRAIN
```

## Deployment
Best fit: single Docker web service (included `Dockerfile`, python:3.12-slim, non-root, trains a verified artifact at build time, `HEALTHCHECK /health`). Verified locally end-to-end (`docker run` → `/health` and `/ready` 200). On Render/Fly/Railway: deploy the Dockerfile as a web service, port 8000 — no env vars or secrets needed for the synthetic demo. For real data, mount/replace the artifact store and put auth in front of `/predict` (see SECURITY.md).

## Docs & license
[AUDIT.md](AUDIT.md) · [BENCHMARKS.md](BENCHMARKS.md) · [SECURITY.md](SECURITY.md) (OWASP + pickle warning) · [docs/DATASET_CARD.md](docs/DATASET_CARD.md) · [docs/MODEL_CARD.md](docs/MODEL_CARD.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)
License: **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
