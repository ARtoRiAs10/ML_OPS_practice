# 02 · Data versioning

Data changes silently unless you version it. Options by scale:

| Approach | When | How |
|---|---|---|
| Seeded generators (this repo) | Synthetic/demo data | `make_classification(..., random_state=cfg.seed)` — data is code |
| Git-LFS | Small files, single repo | `git lfs track "*.csv"`; commit pointers |
| DVC | ML datasets tied to code runs | `dvc add data.csv` → `data.csv.dvc` in git, bytes in remote storage |
| Object storage + manifest | Large/production data | `s3://bucket/data/<name>/<version>/` + a manifest pinning the exact version/hash in config |

Always pair data with a **dataset card** (`docs/DATASET_CARD.md`): source, licence, size, PII status, known biases, extraction date. And validate at load (`data.load_csv` rejects missing targets, NaNs, non-numeric features) — versioned garbage is still garbage.
