# Model card (template — a filled copy is written into every registry version)

- **Model**: sklearn Pipeline(StandardScaler → LogisticRegression(max_iter=1000)), `src/mlops_practice/features.py`.
- **Intended use**: practice MLOps pipeline (train/evaluate/register/serve/drift) on tabular binary classification. Not for production decisions about people.
- **Metrics**: held-out accuracy/precision/recall/F1 recorded in `metrics.json` per version; quality gate `min_f1=0.80` (config) must pass before registration.
- **Limits**: synthetic-data accuracy (~80–85%) does not transfer to real data; no fairness evaluation (no protected attributes in synthetic data); retrain + drift-check (PSI) before any real use.
- **Provenance**: config (seed/sizes/thresholds) + SHA-256 checksums stored beside the artifact; see SECURITY.md on pickle loading.
