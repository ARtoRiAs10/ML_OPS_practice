"""Serving + CLI integration: model loads once (checksum-verified) at startup."""
import pytest
from fastapi.testclient import TestClient

from mlops_practice.cli import main
from mlops_practice.config import TrainConfig
from mlops_practice.serving import app
from mlops_practice.train import train


@pytest.fixture()
def trained_app(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # default artifact_dir="artifacts" lands here
    train(TrainConfig(n_samples=1000))
    with TestClient(app) as c:
        yield c


def test_health_and_ready(trained_app):
    assert trained_app.get("/health").json()["status"] == "healthy"
    ready = trained_app.get("/ready")
    assert ready.status_code == 200 and ready.json()["metrics"]["f1"] >= 0.8


def test_predict_validates_feature_count(trained_app):
    n = TrainConfig().n_features
    ok = trained_app.post("/predict", json={"features": [0.0] * n})
    assert ok.status_code == 200 and ok.json()["prediction"] in (0, 1)
    assert trained_app.post("/predict", json={"features": [0.0]}).status_code == 422


def test_cli_train_and_evaluate(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    main(["train", "--samples", "1000"])
    assert "v001" in capsys.readouterr().out
    main(["evaluate"])
    assert "f1" in capsys.readouterr().out
