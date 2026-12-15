"""Feature pipeline. The scaler is fitted inside the sklearn Pipeline, i.e. on
training data only at fit time — fitting preprocessing on all data before the
split would leak test information into training (train/test leakage guard)."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
