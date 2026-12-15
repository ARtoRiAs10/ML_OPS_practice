# 04 · Evaluation & quality gates

- **Held-out, untouched test set** for the headline number; CV for variance (project 03 reports mean±std RMSE across folds — a single split number without spread is not a measurement).
- **Match the metric to the class balance**: churn at 16% positives — accuracy lies (predict-all-negative ≈ 84%); we report PR-AUC + churn recall (`examples/02`). Anomalies at 2% — precision@contamination, not accuracy (`examples/04`).
- **Gate in code**: `min_f1` in config; failing runs raise and register nothing. Gates belong in CI for model-changing PRs (metric-regression check).
- **Slices**: check metrics per subgroup/features where decisions affect people; a global average can hide a broken slice.
- **Tiny-overfit smoke**: `test_tiny_overfit_memorizes_ten_examples` proves the fit path can memorise 10 points — catches silent pipeline breakage fast.
