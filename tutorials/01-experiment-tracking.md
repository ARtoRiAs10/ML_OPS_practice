# 01 · Experiment tracking

An experiment = (code version, data version, config, metrics, artifacts). If you can't answer "which data + config produced model v003?", you don't have tracking yet.

**This repo (local, zero-service):** every registry version stores `metrics.json` including the full config dict and `train_seconds`, plus a model card. List/compare runs with:
```bash
PYTHONPATH=src python -m mlops_practice.cli train
ls artifacts/classifier/            # v001 v002 …
cat artifacts/classifier/v001/metrics.json
cat artifacts/classifier/v001/MODEL_CARD.md
```

**Scaling up (MLflow):** set `MLFLOW_TRACKING_URI` (see `.env.example`), then log params/metrics/artifacts per run beside the git SHA + data hash. The registry concepts map 1:1 (registered model versions ≈ our `vNNN` dirs). Pitfall: tracking metrics without tracking *data version* — a metric you can't reproduce is a rumour.
