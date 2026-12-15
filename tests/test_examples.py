"""Example projects: terminate with sane metrics (imported as packages, not run as scripts)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_churn_pr_auc_beats_naive_baseline():
    mod = _load("churn_classification")
    m = mod.train_churn(n=2000)
    assert m["pr_auc"] > 0.5 and m["recall_churn"] > 0.5, m


def test_regression_cv_spread_reported():
    mod = _load("house_price_regression")
    m = mod.train_regression(n=1500)
    assert m["cv_rmse_std"] > 0 and abs(m["residual_mean"]) < 5 * m["cv_rmse_std"]


def test_anomaly_precision_at_contamination():
    mod = _load("anomaly_detection")
    m = mod.train_anomaly()
    assert m["precision"] > 0.5 and m["recall"] > 0.5, m
