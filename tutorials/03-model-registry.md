# 03 · Model registry & rollback

This repo's registry (`src/mlops_practice/registry.py`): append-only version dirs
`artifacts/<name>/vNNN/{model.joblib, metrics.json, MODEL_CARD.md, checksums.json}`.

- **Register** only after the quality gate passes (`train()` asserts before registering).
- **Verify on load**: SHA-256 per file; mismatch ⇒ refuse to load (tested with tampering).
- **Rollback drill**: `Registry.load_version(name, 1)` pins an older known-good version; serving can be pointed at it without retraining. Practice: train twice, break v002's metrics file, confirm load_latest refuses but load_version(1) still works.
- **Pickle warning**: joblib/pickle artifacts execute code on load. Integrity checksums ≠ provenance. For third-party models use ONNX/safetensors and trusted publishers; for shared environments use a real registry (MLflow/SageMaker/GCS-backed) with signing.

Promotion checklist before any version serves traffic: gate metrics recorded, card reviewed, drift baseline stored, rollback target identified.
