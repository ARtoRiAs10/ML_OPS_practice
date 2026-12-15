# 07 · CI/CD for ML

This repo's CI (`.github/workflows/ci.yml`): ruff → pytest (unit + integration + BDD, incl. tiny-overfit + registry-tamper + serving tests) → benchmarks → Docker build. Extend it for real projects:

1. **Code PRs**: lint/types/tests on CPU with tiny data (smoke run: ≤1 epoch / small n).
2. **Data/config PRs**: data validation suite (schema, freshness, PSI vs previous version) + training smoke.
3. **Model PRs**: full training run in CI (or a scheduled job), metric-regression gate vs current registry version, model card diff in the PR description.
4. **Promote**: merge → build image with pinned artifact version → deploy (canary per tutorial 06) → watch gated metrics + drift; auto-rollback on breach.

Secrets (cloud/registry) via OIDC/federated credentials, never committed keys (see SECURITY.md).
