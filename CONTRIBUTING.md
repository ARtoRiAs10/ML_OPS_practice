# Contributing

```bash
pip install -e . -r requirements-dev.txt
ruff check .
PYTHONPATH=src python -m pytest -q --cov=src/mlops_practice
PYTHONPATH=src python benchmarks/bench.py
PYTHONPATH=src python -m mlops_practice.cli train
```

Rules: fixed seeds everywhere; preprocessing inside the Pipeline (no leakage); every behaviour change gets a test (BDD scenarios in `tests/bdd/`); artifacts/data stay out of git. GPL-3.0-or-later.
