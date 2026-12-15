"""Input-drift detection via Population Stability Index (PSI) per feature.
Rule of thumb: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift."""
import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / exp_counts.sum(), 1e-6, None)
    act_pct = np.clip(act_counts / act_counts.sum(), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def drift_report(reference: dict, current: dict, threshold: float = 0.25) -> dict:
    per_feature = {k: round(psi(np.asarray(reference[k], float), np.asarray(current[k], float)), 4)
                   for k in reference}
    drifted = sorted(k for k, v in per_feature.items() if v >= threshold)
    return {"psi": per_feature, "drifted_features": drifted, "threshold": threshold,
            "max_psi": max(per_feature.values(), default=0.0)}
