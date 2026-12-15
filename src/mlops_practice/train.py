"""End-to-end training run: data -> split -> pipeline -> evaluate -> quality gate -> register.
Returns (version_dir, metrics). Raises if the quality gate fails (nothing is registered)."""
import time

from .config import TrainConfig
from .data import make_synthetic, split
from .evaluate import assert_quality, evaluate
from .features import build_pipeline
from .registry import Registry


def train(cfg: TrainConfig | None = None, register: bool = True):
    cfg = cfg or TrainConfig()
    t0 = time.perf_counter()
    X, y = make_synthetic(cfg)
    X_train, X_test, y_train, y_test = split(X, y, cfg)
    model = build_pipeline(cfg.seed)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    metrics["train_seconds"] = round(time.perf_counter() - t0, 3)
    metrics["config"] = {k: getattr(cfg, k) for k in
                         ("n_samples", "n_features", "n_informative", "test_size", "seed", "min_f1")}
    assert_quality(metrics, cfg.min_f1)
    vdir = Registry(cfg.artifact_dir).register(cfg.model_name, model, metrics) if register else None
    return vdir, metrics
