# Changelog

## 1.1.0
- Examples: intermediate churn classification (PR-AUC/recall under imbalance), advanced house-price regression (CV spread + residuals), advanced anomaly detection (precision@contamination 0.68).
- Standard docs: `tutorials/` 00–07 (architecture, experiment tracking, data versioning, registry/rollback, evaluation gates, drift, deployment strategies, CI/CD for ML) + `docs/ARCHITECTURE.md`.
- Tests 16 → 19 (example metric thresholds). Bench now includes the three example projects.

## 1.0.0 — template replaced with real MLOps practice pipeline
- Removed course template (python:3.8, tensorflow/transformers GPT-2-at-import webapp, MIT template licence).
- Added `src/mlops_practice/`: config, data (seeded synthetic + validated CSV), leakage-safe Pipeline, train/evaluate with F1 quality gate, drift (PSI), checksum-verified versioned registry + model cards, FastAPI serving (`/health` `/ready` `/predict`), CLI (`train|evaluate|drift`).
- Tests: 16 (unit + integration incl. serving/CLI + BDD Gherkin), 89% coverage. Benchmarks vs dummy baseline in BENCHMARKS.md (+30.25 → +34.77 pp accuracy).
- CI (ruff/pytest/bench/docker), Dependabot, GPL-3.0-or-later.
