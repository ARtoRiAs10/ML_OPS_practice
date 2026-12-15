"""Typed run configuration. Every knob a run needs lives here (SKILL Module C: no magic constants in scripts)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    n_samples: int = 2000
    n_features: int = 20
    n_informative: int = 15
    test_size: float = 0.2
    seed: int = 42
    min_f1: float = 0.80          # regression gate: training fails below this held-out F1
    artifact_dir: str = "artifacts"
    model_name: str = "classifier"

    def __post_init__(self):
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be in (0, 1)")
        if self.n_samples < 100:
            raise ValueError("n_samples must be >= 100 for a meaningful split")
        if self.n_informative > self.n_features:
            raise ValueError("n_informative must be <= n_features")
        if not 0 <= self.min_f1 <= 1:
            raise ValueError("min_f1 must be in [0, 1]")

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        import yaml
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        unknown = set(data) - {f.name for f in cls.__dataclass_fields__.values()}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)
