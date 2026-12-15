# Architecture — ML_OPS_practice (standard docs)

```
config.py ── TrainConfig (typed, validated, YAML-loadable)
data.py ──── seeded synthetic / schema-validated CSV, stratified seeded splits
features.py ─ Pipeline(StandardScaler → LogisticRegression)  [fit on train only]
train.py ─── orchestration: data → split → fit → evaluate → assert_quality → register
evaluate.py ─ held-out accuracy/precision/recall/F1 + quality gate
registry.py ─ versioned artifacts vNNN + metrics.json + MODEL_CARD.md + SHA-256 checksums (verified on load; load_version = rollback)
drift.py ─── PSI per feature vs reference (retraining triggers)
serving.py ─ FastAPI: load-once at startup, /health /ready /predict (bounded inputs)
cli.py ───── train | evaluate | drift
examples/ ── 02 churn (intermediate) · 03 regression+CV (advanced) · 04 anomaly detection (advanced)
tutorials/ ─ 00-07 standard lifecycle docs
```
Dependency direction: config/data/features have no internal deps; train composes them; serving depends only on registry+config. Tests mirror the layers (unit / integration / BDD).
