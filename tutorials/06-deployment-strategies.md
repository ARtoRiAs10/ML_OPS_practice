# 06 · Deployment strategies (serving)

This repo serves via FastAPI (`serving.py`): model loaded once at startup from the
checksum-verified registry, `/health` (process), `/ready` (model + metrics loaded),
`/predict` with strict feature-count validation.

| Strategy | How | Rollback |
|---|---|---|
| Direct replace | deploy new container | `load_version`/redeploy previous vNNN |
| Shadow | serve new model to logged-but-unused traffic, compare predictions offline | none needed (no user impact) |
| Canary | route % of traffic (ingress weights / Argo Rollouts — see kubernetes_practice) | shift weights back |
| Blue/green | two stacks, flip ingress/DNS | flip back |

Standalone: `docker build -t mlops .` trains+verifies at build, serves on :8000 (see README). For real deployments: pin the registry version in the deployment config (never "latest" unpinned), put auth/rate-limiting at the gateway, and load-test one critical path before promotion.
