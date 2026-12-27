"""Explicit, serializable feature and model configuration."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FeatureConfig:
    hilbert_window: int = 128
    fft_window_size: int = 128
    fft_window: str = "hann"
    fft_scaling_factor: float = 1.0
    rolling_window: int = 3
    hype_cap: float = 50.0
    profile: str = "legacy"

    def __post_init__(self):
        for name in ("hilbert_window", "fft_window_size", "rolling_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.profile not in {"legacy", "market"}:
            raise ValueError("profile must be legacy or market")
        if self.fft_window not in {"hann", "none"}:
            raise ValueError("fft_window must be 'hann' or 'none'")
        for name in ("fft_scaling_factor", "hype_cap"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ModelConfig:
    mode: str = "xgb"
    seed: int = 42
    n_estimators: int = 200
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.5
    ensemble_ratio: float = 0.5
    lstm_layers: int = 2
    lstm_units: int = 64
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 0.001
    lstm_epochs: int = 20
    lstm_batch_size: int = 64
    threads: int = 2
    target: str = "legacy"
    assignment: str = "hungarian"
    prediction_weight: float = 1.0

    def __post_init__(self):
        if self.mode not in {"xgb", "ensemble", "persistence", "momentum"}:
            raise ValueError("mode must be xgb, ensemble, persistence or momentum")
        if self.target not in {"legacy", "censored"}:
            raise ValueError("target must be legacy or censored")
        if self.assignment not in {"hungarian", "ordered"}:
            raise ValueError("assignment must be hungarian or ordered")
        if not math.isfinite(self.prediction_weight) or not 0 <= self.prediction_weight <= 1:
            raise ValueError("prediction_weight must be in [0, 1]")
        for name in (
            "n_estimators",
            "max_depth",
            "lstm_layers",
            "lstm_units",
            "lstm_epochs",
            "lstm_batch_size",
            "threads",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be an integer in [0, 2**31)")
        for name in ("learning_rate", "lstm_learning_rate", "subsample", "colsample_bytree"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.ensemble_ratio <= 1 or not 0 <= self.lstm_dropout < 1:
            raise ValueError("Invalid ensemble ratio or dropout")


@dataclass(frozen=True)
class Config:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self):
        if self.model.mode == "momentum" and self.features.profile != "market":
            raise ValueError("Momentum requires the market feature profile")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        unexpected = set(value) - {"features", "model"}
        if unexpected:
            raise ValueError(f"Unknown configuration sections: {sorted(unexpected)}")
        return cls(
            FeatureConfig(**value.get("features", {})), ModelConfig(**value.get("model", {}))
        )

    @classmethod
    def load(cls, path=None):
        return cls() if path is None else cls.from_dict(json.loads(Path(path).read_text()))
