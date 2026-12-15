# Security & OWASP checklist (+ ML-specific)

Report via GitHub Security Advisories. No secrets are needed by this repo (`.env.example` documents the optional ones); never commit real data or tuned artifacts produced from sensitive data.

| OWASP 2021 / ML risk | Control |
|---|---|
| A03 Injection / unsafe deserialization | **joblib/pickle loads execute code.** `Registry.load_latest` verifies SHA-256 checksums before loading and refuses mismatches (tested). Only ever load artifacts you produced; for third-party models use a safe format (ONNX/safetensors) instead. |
| A05 Misconfiguration | Server validates input size/count (`features` length must equal model's `n_features`, else 422); `/health` leaks no internals, `/ready` metrics are aggregate-only. Docker: non-root user, slim pinned major base, read-only-capable. |
| A06 Vulnerable components | EOL template stack (py3.8/TF2.9) removed; dependencies are current majors, Dependabot pip weekly, CI + docker build on every PR. |
| A04 Insecure design / cost abuse | Quality gate (min F1) prevents silently registering bad models; training is seeded/reproducible; registry versions are append-only (`exist_ok=False`). |
| A07 Auth failures | Serving app has no auth — deploy behind your platform's auth/gateway if exposed publicly; do not expose raw on the internet with real models. |
| Data leakage (train/test) | Scaler is inside the Pipeline (fit on train only); evaluation is on a stratified held-out split; CSV loader rejects NaNs/non-numeric features instead of guessing. |
| A09 Logging | Metrics + checksums written per version; errors raise with context, no secrets in logs (there are none to log). |
