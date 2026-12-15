# 00 · Standard architecture (the shape every project here follows)

```
data (versioned) -> features (fit on train only) -> train (seeded, config-driven)
  -> evaluate (held-out + gate) -> registry (versioned artifact + model card + checksums)
  -> serving (load once, validated inputs) -> monitoring (drift, metrics) -> retrain trigger
```

Rules that make a project "production-shaped" rather than a notebook:
1. **Config is data** — seeds, sizes, thresholds live in a typed config (`TrainConfig`), never as magic numbers in scripts.
2. **No leakage** — preprocessing inside the sklearn Pipeline (fit on train split only); splits are seeded + stratified where applicable.
3. **Gate before registry** — a run that misses its quality threshold registers nothing (`assert_quality`).
4. **Artifacts are immutable + verifiable** — `v001/…` dirs are never overwritten; SHA-256 checksums guard integrity (pickle warning: only load artifacts you produced).
5. **Every run leaves evidence** — metrics.json (with config + timing), model card, dataset card.
6. **Serving is a contract** — `/health` + `/ready`, bounded validated inputs, model loaded once at startup.
