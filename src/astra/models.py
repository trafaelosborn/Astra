"""Chronologically bounded training and portable, non-pickle model artifacts."""

import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from .config import Config
from .data import chart_fingerprint, normalize_chart
from .features import (
    FEATURE_COLUMNS,
    build_features,
    censored_next_day_targets,
    feature_columns,
    next_day_targets,
)


@dataclass
class ModelBundle:
    config: Config
    x_scaler: MinMaxScaler | None
    y_scaler: MinMaxScaler | None
    xgb: object
    neural: object
    metadata: dict

    @property
    def available_through(self):
        """Latest date used in training OR configuration selection."""
        return max(
            pd.Timestamp(self.metadata["observed_through"]),
            pd.Timestamp(self.metadata.get("selection_through", self.metadata["observed_through"])),
        )

    def predict_delta(self, features):
        mode = self.config.model.mode
        weight = self.config.model.prediction_weight
        if mode == "persistence":
            return np.zeros(len(features))
        if mode == "momentum":
            # Forecast relative stream share using trailing per-day log-share change.
            scores = features["log_share"] + weight * features["share_delta_3"]
            ordered = features.assign(_score=scores, _index=np.arange(len(features))).sort_values(
                ["date", "_score", "rank"], ascending=[True, False, True]
            )
            forecast = ordered.groupby("date").cumcount() + 1
            delta = np.empty(len(features), dtype=float)
            delta[ordered["_index"].to_numpy()] = forecast.to_numpy() - ordered["rank"].to_numpy()
            return delta
        matrix = features[feature_columns(self.config.features)].to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Prediction features must be finite")
        scaled = self.x_scaler.transform(matrix)
        prediction = np.asarray(self.xgb.predict(scaled)).reshape(-1)
        if self.config.model.mode == "ensemble":
            if self.neural is None:
                raise ValueError("Ensemble model has no LSTM component")
            neural_prediction = np.asarray(self.neural(scaled[:, None, :], training=False)).reshape(
                -1
            )
            ratio = self.config.model.ensemble_ratio
            prediction = ratio * prediction + (1 - ratio) * neural_prediction
        return weight * self.y_scaler.inverse_transform(prediction[:, None]).reshape(-1)


def _train_lstm(x_train, y_train, config):
    # TensorFlow is optional; importing astra or using XGBoost never imports it.
    import tensorflow as tf

    tf.keras.utils.set_random_seed(config.seed)
    model = tf.keras.Sequential([tf.keras.Input(shape=(1, x_train.shape[1]))])
    for layer in range(config.lstm_layers):
        model.add(
            tf.keras.layers.LSTM(config.lstm_units, return_sequences=layer < config.lstm_layers - 1)
        )
        model.add(tf.keras.layers.Dropout(config.lstm_dropout))
    model.add(tf.keras.layers.Dense(1))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.lstm_learning_rate, clipnorm=1.0),
        loss="mean_squared_error",
    )
    # Explicit batches avoid framework-created dataset thread pools on desktop systems.
    # This is the original single-timestep architecture, not a sequence-history LSTM.
    for _ in range(config.lstm_epochs):
        for start in range(0, len(x_train), config.lstm_batch_size):
            end = start + config.lstm_batch_size
            model.train_on_batch(x_train[start:end, None, :], y_train[start:end])
    return model


def train_model(frame, train_through, config=None):
    config = config or Config()
    cutoff = pd.Timestamp(train_through).normalize()
    raw = normalize_chart(frame)
    if cutoff < raw["date"].min() or cutoff > raw["date"].max():
        raise ValueError("Training cutoff must be within the observed date range")
    prefix = raw[raw["date"] <= cutoff].copy()
    features = build_features(prefix, config.features)
    columns = feature_columns(config.features)
    params = config.model
    learned = params.mode in {"xgb", "ensemble"}
    train = (
        (
            censored_next_day_targets(features)
            if params.target == "censored"
            else next_day_targets(features)
        )
        if learned
        else None
    )
    x_scaler = y_scaler = model = neural = None
    if learned:
        if len(train) < 2:
            raise ValueError("Training needs at least two consecutive-day labeled observations")
        # Restrict raw history FIRST: neither labels nor transforms see the holdout.
        assert train["target_date"].max() <= cutoff
        x_scaler, y_scaler = MinMaxScaler(), MinMaxScaler()
        x_train = x_scaler.fit_transform(train[columns].to_numpy(dtype=float))
        y_train = y_scaler.fit_transform(train[["delta_rank"]].to_numpy(dtype=float))
        model = XGBRegressor(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
            learning_rate=params.learning_rate,
            subsample=params.subsample,
            colsample_bytree=params.colsample_bytree,
            random_state=params.seed,
            tree_method="hist",
            n_jobs=params.threads,
            objective="reg:squarederror",
        )
        model.fit(x_train, y_train.ravel())
        neural = _train_lstm(x_train, y_train, params) if params.mode == "ensemble" else None
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost"]
    if neural is not None:
        # CPU-only installations expose the same tensorflow import but different metadata.
        try:
            version("tensorflow")
            packages.append("tensorflow")
        except PackageNotFoundError:
            packages.append("tensorflow-cpu")
    metadata = {
        "format_version": 2,
        "feature_columns": columns,
        "observed_through": cutoff.strftime("%Y-%m-%d"),
        "first_observation": prefix["date"].min().strftime("%Y-%m-%d"),
        "last_training_origin": train["date"].max().strftime("%Y-%m-%d") if learned else None,
        "last_training_target": train["target_date"].max().strftime("%Y-%m-%d")
        if learned
        else None,
        "training_rows": len(train) if learned else 0,
        "training_departures": int(train["departed"].sum())
        if learned and params.target == "censored"
        else 0,
        "training_data_sha256": chart_fingerprint(prefix),
        "versions": {package: version(package) for package in packages},
    }
    return ModelBundle(config, x_scaler, y_scaler, model, neural, metadata)


def _scaler_state(scaler):
    names = ("min_", "scale_", "data_min_", "data_max_", "data_range_")
    return {
        **{name: getattr(scaler, name).tolist() for name in names},
        "n_features_in_": int(scaler.n_features_in_),
        "n_samples_seen_": int(scaler.n_samples_seen_),
    }


def _restore_scaler(state, expected_features):
    if state["n_features_in_"] != expected_features:
        raise ValueError("Artifact scaler does not match the feature schema")
    scaler = MinMaxScaler()
    for name in ("min_", "scale_", "data_min_", "data_max_", "data_range_"):
        values = np.asarray(state[name], dtype=float)
        if values.shape != (expected_features,) or not np.isfinite(values).all():
            raise ValueError("Invalid scaler state")
        setattr(scaler, name, values)
    scaler.n_features_in_ = expected_features
    scaler.n_samples_seen_ = int(state["n_samples_seen_"])
    return scaler


def save_model(bundle, path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("Model destination is not empty; choose a new directory")
    path.mkdir(parents=True, exist_ok=True)
    if bundle.xgb is not None:
        bundle.xgb.save_model(path / "xgboost.json")
    if bundle.neural is not None:
        bundle.neural.save(path / "lstm.keras")
    manifest = {
        "config": bundle.config.to_dict(),
        "metadata": bundle.metadata,
        "x_scaler": _scaler_state(bundle.x_scaler) if bundle.x_scaler is not None else None,
        "y_scaler": _scaler_state(bundle.y_scaler) if bundle.y_scaler is not None else None,
    }
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_model(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    config = Config.from_dict(manifest["config"])
    columns = feature_columns(config.features)
    fmt = metadata["format_version"]
    if (
        fmt not in {1, 2}
        or metadata["feature_columns"] != columns
        or (
            fmt == 1
            and (
                columns != FEATURE_COLUMNS
                or config.model.mode not in {"xgb", "ensemble"}
                or config.model.target != "legacy"
                or config.model.assignment != "hungarian"
                or config.model.prediction_weight != 1
            )
        )
    ):
        raise ValueError("Incompatible model artifact; retrain with this version of Astra")
    learned = config.model.mode in {"xgb", "ensemble"}
    model = None
    if learned:
        model = XGBRegressor()
        model.load_model(path / "xgboost.json")
    neural = None
    if config.model.mode == "ensemble":
        import tensorflow as tf

        neural = tf.keras.models.load_model(path / "lstm.keras", safe_mode=True, compile=False)
    return ModelBundle(
        config,
        _restore_scaler(manifest["x_scaler"], len(columns)) if learned else None,
        _restore_scaler(manifest["y_scaler"], 1) if learned else None,
        model,
        neural,
        metadata,
    )
