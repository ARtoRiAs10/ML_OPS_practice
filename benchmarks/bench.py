"""Benchmarks — run: PYTHONPATH=src python benchmarks/bench.py

1. Accuracy/latency: production pipeline (scaler+logistic regression) vs
   majority-class dummy baseline, on held-out data.
2. Training latency at growing sample sizes.
No network. Methodology: BENCHMARKS.md."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.dummy import DummyClassifier

from mlops_practice.config import TrainConfig
from mlops_practice.data import make_synthetic, split
from mlops_practice.evaluate import evaluate
from mlops_practice.features import build_pipeline


def main():
    for n in (2000, 10000, 50000):
        cfg = TrainConfig(n_samples=n)
        X, y = make_synthetic(cfg)
        Xtr, Xte, ytr, yte = split(X, y, cfg)
        t0 = time.perf_counter()
        prod = build_pipeline(cfg.seed).fit(Xtr, ytr)
        t_prod = time.perf_counter() - t0
        dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
        m_prod, m_dummy = evaluate(prod, Xte, yte), evaluate(dummy, Xte, yte)
        print(f"n={n}: production f1={m_prod['f1']:.4f} acc={m_prod['accuracy']:.4f} train={t_prod:.3f}s "
              f"| dummy f1={m_dummy['f1']:.4f} acc={m_dummy['accuracy']:.4f}")


def bench_examples():
    """Advanced/intermediate example projects vs their naive baselines."""
    import importlib.util
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "src"))
    for name in ("churn_classification", "house_price_regression", "anomaly_detection"):
        spec = importlib.util.spec_from_file_location(name, root / "examples" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = getattr(mod, "train_" + ("churn" if name.startswith("churn") else "regression" if name.startswith("house") else "anomaly"))
        print(name, fn())


if __name__ == "__main__":
    main()
    bench_examples()

