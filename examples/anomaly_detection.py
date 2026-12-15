"""Advanced project: anomaly detection on mostly-normal synthetic telemetry.

Lesson: with ~2% anomalies, evaluate precision at K (top-ranked points) not
accuracy; IsolationForest scores are relative, so calibrate the threshold on
the expected anomaly rate and report the contamination assumption.
Run: PYTHONPATH=src:. python examples/anomaly_detection.py
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score


def train_anomaly(n=5000, contamination=0.02, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 8))
    y = np.zeros(n, dtype=int)
    idx = rng.choice(n, int(n * contamination), replace=False)
    X[idx] += rng.normal(1.2, 1, (len(idx), 8))  # injected anomalies
    y[idx] = 1
    model = IsolationForest(contamination=contamination, random_state=seed).fit(X)
    pred = (model.predict(X) == -1).astype(int)
    return {"precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred)), 4),
            "anomaly_rate": float(contamination)}


if __name__ == "__main__":
    print(train_anomaly())
