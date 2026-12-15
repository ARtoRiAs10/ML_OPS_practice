# Benchmarks — ML_OPS_practice

Reproduce: `PYTHONPATH=src python benchmarks/bench.py` (seeded synthetic data, no downloads).

## What was done and what improved (measured 2026-12-15)

Production pipeline (StandardScaler + LogisticRegression in an sklearn
Pipeline, fitted on train split only) vs majority-class `DummyClassifier`
baseline, evaluated on the held-out stratified test split:

| n_samples | Production accuracy | Dummy accuracy | Improvement | Production F1 | Train time |
|---|---|---|---|---|---|
| 2,000 | 80.25% | 50.00% | **+30.25 pp** | 0.8049 | 0.008 s |
| 10,000 | 81.95% | 50.10% | **+31.85 pp** | 0.8180 | 0.017 s |
| 50,000 | 84.80% | 50.03% | **+34.77 pp** | 0.8470 | 0.111 s |

Notes: dummy F1 is 0.0 at n≥10k (it never predicts the positive class) so
accuracy is the honest headline metric; F1 is reported for the production
model against its 0.80 quality gate. Accuracy rises with n (+4.55 pp from
2k→50k samples) at ~0.11 s train time — i.e. the pipeline scales linearly
and cheaply at this size. Live/virtualised hardware differs; rerun locally.

| Gate | Before (template) | After |
|---|---|---|
| Tests | 0 | **14 passing** (unit + integration/serving + 2 BDD scenarios), **89% coverage** of `src/mlops_practice` |
| Docker smoke | EOL python:3.8, TF/GPT-2 at import | python:3.12-slim, trains+verifies artifact at build, `/health`+`/ready` 200 (verified with `docker run`) |
