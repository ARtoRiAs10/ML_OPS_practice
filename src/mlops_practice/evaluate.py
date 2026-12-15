"""Held-out evaluation + regression gate. A run whose F1 drops below the
configured threshold fails loudly instead of silently registering a bad model."""
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "n_eval": len(y),
    }


def assert_quality(metrics: dict, min_f1: float) -> None:
    if metrics["f1"] < min_f1:
        raise RuntimeError(f"quality gate failed: f1={metrics['f1']} < min_f1={min_f1}")
