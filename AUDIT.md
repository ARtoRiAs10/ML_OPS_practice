# AUDIT — ML_OPS_practice (SKILL.md Module C: AI/ML + serving)

Detected: **AI/ML training + model serving** (evidence: containerised
FastAPI `webapp/main.py` serving a `transformers` text-generation pipeline)
— but the repo was a third-party course *template* ("Container MLOps
Template", MIT/2022), not this project's MLOps practice work.

## Template flaws found
- **P0/P1 EOL + unpatched stack**: `python:3.8` (EOL), `tensorflow==2.9.1`, `transformers==4.20.1`, `fastapi==0.78` — known-vulnerable, unmaintained pins; multi-GB image for a 20-line app.
- **P1 Model at import time**: GPT-2 pipeline loaded on module import — slow/failing startup, no health/readiness, untestable. Root `/` returned raw HTML string as `Response` with no content type; `/generate` accepted unbounded text (`max_length` model-side only, input unbounded).
- **P1 No MLOps substance**: no training code, data handling, evaluation, seeds/config, experiment/artifact tracking, tests, or CI — the name promised MLOps practice the repo didn't contain.
- **P2** No security/observability/docs beyond template README; LICENSE was the template author's MIT.

## Corrected architecture (this pass)
`src/mlops_practice/`: `config` (typed, validated run config; YAML) → `data`
(seeded synthetic or schema-validated CSV, stratified deterministic split) →
`features` (Pipeline: scaler fitted on train only — leakage guard) →
`train`/`evaluate` (held-out metrics + F1 quality gate; failed runs register
nothing) → `registry` (versioned artifacts `v001…` + model card + SHA-256
checksums, verified on load) → `serving` (FastAPI: model loaded once at
startup, `/health`, `/ready`, bounded `/predict`) + `drift` (per-feature PSI).
CLI: `mlops-practice train|evaluate|drift`. Deps slimmed to
numpy/pandas/scikit-learn/joblib/FastAPI (no TF/transformers).

Gates: ruff ✓ | pytest 14 ✓ (89% cov) | bench +30.25pp→+34.77pp vs dummy ✓ | docker build+run /health /ready ✓
Needs human: for real data, replace synthetic generator in `data.make_synthetic`, review DATASET_CARD/MODEL_CARD, and sign artifacts before loading any you did not produce (pickle warning in SECURITY.md).
