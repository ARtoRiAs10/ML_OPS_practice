import numpy as np
import pytest

from mlops_practice.config import TrainConfig
from mlops_practice.data import make_synthetic, split
from mlops_practice.drift import drift_report, psi


def test_split_is_deterministic_and_stratified():
    cfg = TrainConfig(n_samples=1000)
    X, y = make_synthetic(cfg)
    a1, b1, _, _ = split(X, y, cfg)
    a2, b2, _, _ = split(X, y, cfg)
    assert a1.index.equals(a2.index) and b1.equals(b2)
    assert len(a1) == 800  # 80% train at test_size=0.2

def test_config_validation():
    with pytest.raises(ValueError): TrainConfig(test_size=1.5)
    with pytest.raises(ValueError): TrainConfig(n_samples=10)
    with pytest.raises(ValueError): TrainConfig(n_informative=99, n_features=20)

def test_psi_identical_is_zero_and_shifted_is_large():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, x.copy()) < 1e-9
    assert psi(x, rng.normal(3, 1, 5000)) > 0.25

def test_drift_report_flags_shifted_feature():
    rng = np.random.default_rng(1)
    ref = {"a": rng.normal(0, 1, 2000), "b": rng.normal(0, 1, 2000)}
    cur = {"a": rng.normal(0, 1, 2000), "b": rng.normal(4, 1, 2000)}
    rep = drift_report(ref, cur)
    assert rep["drifted_features"] == ["b"]
