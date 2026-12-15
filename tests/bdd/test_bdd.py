"""BDD scenarios mirroring tests/bdd/mlops_pipeline.feature."""
import pytest
from pytest_bdd import given, parsers, scenario, then, when

from mlops_practice.config import TrainConfig
from mlops_practice.registry import Registry
from mlops_practice.train import train


@pytest.fixture()
def state(tmp_path):
    return {"tmp_path": tmp_path}


@scenario("mlops_pipeline.feature", "A training run registers a quality-gated model")
def test_train_scenario(): pass


@scenario("mlops_pipeline.feature", "A tampered artifact is refused at load time")
def test_tamper_scenario(): pass


@given(parsers.parse("a training configuration with {n:d} samples"))
def given_cfg(state, n):
    state["cfg"] = TrainConfig(n_samples=n, artifact_dir=str(state["tmp_path"] / "artifacts"))


@given("a registered model artifact")
def given_registered(state):
    state["cfg"] = TrainConfig(n_samples=1000, artifact_dir=str(state["tmp_path"] / "artifacts"))
    state["vdir"], _ = train(state["cfg"])


@when("I train the model")
def when_train(state):
    state["vdir"], state["metrics"] = train(state["cfg"])


@when("the metrics file is modified after registration")
def when_tamper(state):
    with open(state["vdir"] / "metrics.json", "a") as fh:
        fh.write("tampered")


@then(parsers.parse("the held-out F1 is at least {threshold:f}"))
def then_f1(state, threshold):
    assert state["metrics"]["f1"] >= threshold


@then("a versioned artifact with a model card exists")
def then_artifact(state):
    assert state["vdir"].name == "v001"
    assert (state["vdir"] / "MODEL_CARD.md").exists()


@then("loading the latest model fails with a checksum error")
def then_refused(state):
    with pytest.raises(ValueError, match="checksum"):
        Registry(state["cfg"].artifact_dir).load_latest(state["cfg"].model_name)
