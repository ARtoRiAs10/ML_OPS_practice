
import pytest

from mlops_practice.config import TrainConfig
from mlops_practice.data import load_csv, make_synthetic, split
from mlops_practice.evaluate import assert_quality, evaluate
from mlops_practice.features import build_pipeline
from mlops_practice.registry import Registry
from mlops_practice.train import train


def test_tiny_overfit_and_heldout_quality():
    cfg = TrainConfig(n_samples=2000)
    X, y = make_synthetic(cfg)
    Xtr, Xte, ytr, yte = split(X, y, cfg)
    m = build_pipeline(cfg.seed).fit(Xtr, ytr)
    metrics = evaluate(m, Xte, yte)
    assert metrics["f1"] >= 0.80, metrics

def test_quality_gate_rejects_bad_model():
    with pytest.raises(RuntimeError):
        assert_quality({"f1": 0.1}, min_f1=0.8)

def test_train_registers_versioned_artifact_with_model_card(tmp_path):
    cfg = TrainConfig(n_samples=1000, artifact_dir=str(tmp_path / "artifacts"))
    vdir, metrics = train(cfg)
    assert vdir.name == "v001" and (vdir / "MODEL_CARD.md").exists()
    assert (vdir / "checksums.json").exists()
    _model, loaded_metrics, _ = Registry(cfg.artifact_dir).load_latest(cfg.model_name)
    assert loaded_metrics["f1"] == metrics["f1"]
    # versioning: second run -> v002
    vdir2, _ = train(cfg)
    assert vdir2.name == "v002"

def test_registry_rejects_tampered_artifact(tmp_path):
    cfg = TrainConfig(n_samples=1000, artifact_dir=str(tmp_path / "a"))
    vdir, _ = train(cfg)
    with open(vdir / "metrics.json", "a") as fh:
        fh.write("tampered")
    with pytest.raises(ValueError, match="checksum"):
        Registry(cfg.artifact_dir).load_latest(cfg.model_name)

def test_csv_schema_validation(tmp_path):
    X, y = make_synthetic(TrainConfig(n_samples=200))
    df = X.copy(); df["target"] = y
    bad = tmp_path / "bad.csv"; df.drop(columns=["target"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="target column"):
        load_csv(str(bad))
    good = tmp_path / "good.csv"; df.to_csv(good, index=False)
    X2, _y2 = load_csv(str(good)); assert X2.shape == X.shape


def test_tiny_overfit_memorizes_ten_examples():
    """SKILL Module C smoke: the pipeline can overfit 10 examples (sanity of fit path)."""
    cfg = TrainConfig(n_samples=200, n_features=5, n_informative=3, seed=7)
    X, y = make_synthetic(cfg)
    m = build_pipeline(cfg.seed).fit(X.iloc[:10], y.iloc[:10])
    assert m.score(X.iloc[:10], y.iloc[:10]) == 1.0


def test_rollback_loads_specific_version(tmp_path):
    cfg = TrainConfig(n_samples=1000, artifact_dir=str(tmp_path / "a"))
    train(cfg); train(cfg)
    _, _metrics, vdir = Registry(cfg.artifact_dir).load_version(cfg.model_name, 1)
    assert vdir.name == "v001"
    with pytest.raises(FileNotFoundError):
        Registry(cfg.artifact_dir).load_version(cfg.model_name, 99)
