"""Data loading + deterministic splitting. Synthetic default (seeded, no downloads);
CSV path validates schema before anything downstream touches the data."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def make_synthetic(cfg) -> tuple[pd.DataFrame, pd.Series]:
    X, y = make_classification(
        n_samples=cfg.n_samples, n_features=cfg.n_features,
        n_informative=cfg.n_informative, random_state=cfg.seed)
    cols = [f"f{i}" for i in range(cfg.n_features)]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="target")


def load_csv(path: str, target: str = "target") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"target column {target!r} missing; columns={list(df.columns)}")
    if df.empty:
        raise ValueError("empty dataset")
    X, y = df.drop(columns=[target]), df[target]
    if X.isna().any().any() or y.isna().any():
        raise ValueError("dataset contains NaN values; clean before training")
    if not all(np.issubdtype(dt, np.number) for dt in X.dtypes):
        raise ValueError("all feature columns must be numeric")
    return X.astype(float), y


def split(X, y, cfg):
    """Stratified, seeded split — same seed always yields the same partition (reproducibility)."""
    return train_test_split(X, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=y)
