# 05 · Drift monitoring

Two different things drift:
1. **Input drift** — feature distributions shift (PSI per feature in `drift.py`; <0.1 stable, 0.1–0.25 watch, >0.25 act). Compute against the *training* reference distribution stored at registration time.
2. **Performance drift** — labels arrive late; monitor the gated metric (e.g. F1/PR-AUC) on recent labelled data and alert when it crosses the gate.

```bash
PYTHONPATH=src python -m mlops_practice.cli drift reference.csv current.csv
```

Retraining trigger policy (write yours down): e.g. "retrain when max PSI ≥ 0.25 sustained 3 checks OR gated metric drops 5pp vs registry version". Always re-run the full gate + registry flow on retrain — never hot-swap weights in serving.
