"""Frozen one-day stream race. Rebuild explicitly with python -m astra.frozen.

Inference accepts normalized chart history through the origin, a prepared catalog
for the next day and the pre-allocation prior. It never fits or looks up outcomes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from . import debut, launch, race, retention
from .data import read_chart_csv

FOLDER = Path("data/forward/frozen")
VOLUME_WEIGHT = 0.5  # Selected by validation Brier through 2024-12-31.
# Only the exact private release may be loaded. Rebuilding on another toolchain
# requires deliberate review, replay and an explicit update of the source pin.
PIN = "3566ed7f569c85023b9c63e38003b35fcd5b9a12496c85200bab062244835b66"
COLUMNS = [
    "candidate_id",
    "kind",
    "title",
    "artist",
    "position",
    "known_at",
    "album_id",
    "album_artist",
]


def _linear(pipeline):
    scale, model = pipeline
    return dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        beta=model.coef_.ravel().tolist(),
        bias=float(np.ravel(model.intercept_)[0]),
    )


class _Linear:
    def __init__(self, params):
        self.params = params

    def decision_function(self, x):
        p = self.params
        return ((x.to_numpy(float) - p["mean"]) / p["scale"]) @ p["beta"] + p["bias"]


def _trees(model):
    # Export numeric splits and leaf values, never executable estimator objects.
    trees = []
    for (predictor,) in model._predictors:
        tree = []
        for node in predictor.nodes:
            if node["is_categorical"]:
                raise ValueError("Expected numeric stream features")
            if node["is_leaf"]:
                tree.append(float(node["value"]))
            else:
                tree.append(
                    [
                        int(node["feature_idx"]),
                        float(node["num_threshold"]),
                        int(node["left"]),
                        int(node["right"]),
                    ]
                )
        trees.append(tree)
    return dict(init=model._baseline_prediction.item(), trees=trees)


def _tree_prediction(params, x):
    if not np.isfinite(x).all():
        raise ValueError("Incomplete debut history features")
    result = np.full(len(x), params["init"])
    for tree in params["trees"]:
        for i, row in enumerate(x):
            node = tree[0]
            while isinstance(node, list):
                j, threshold, left, right = node
                node = tree[left if row[j] <= threshold else right]
            result[i] += node
    return result


def _history(raw):
    return launch.LaunchHistory(raw, pd.DataFrame(columns=["artist_key", "date", "views"]))


def _digest(params, model):
    return hashlib.sha256(
        hashlib.sha256(params).digest() + hashlib.sha256(model).digest()
    ).hexdigest()


def freeze(raw, catalog, folder=FOLDER):
    """Explicit rebuild using only the original training and calibration windows."""
    raw = raw[raw.date.le(launch.CAL_END)]
    catalog = catalog[catalog.target.le(launch.CAL_END)]
    if not (catalog.target - catalog.origin).eq(debut.DAY).all():
        raise ValueError("Expected H1 catalog")
    x = retention.features(raw, 1)
    names = [k for k in x if k not in ("origin", "target", "candidate_id", "current_streams")]
    train = retention.with_labels(x[x.target.le(launch.TRAIN_END)], raw).dropna(subset=["growth"])
    model = retention.fit_quantiles(train, names)
    cal = x[x.target.gt(launch.TRAIN_END) & x.target.le(launch.CAL_END)].copy()
    cal["mu"], cal["sigma"] = retention.predict_quantiles(model, cal, names)
    calibration = retention.calibrate(retention.with_labels(cal, raw))
    history = _history(raw)
    models = launch.fit_models(history.training(1))
    offsets, _ = launch.fit_offsets(catalog, history.friday_rate(1))
    proxy, features = debut.history_tables(raw, 1, history=history)
    groups = debut.group_features(catalog, features)
    early = debut.dated_labels(catalog, raw)
    spread, _ = debut.track_spread(early)
    modes = {}
    fitted = {}
    for mode in debut.MODES:
        _, errors, constant, info = debut.fit_peaks(proxy, groups, mode, fitted=fitted)
        ridge, hist = fitted[mode]
        _, entry = debut.fit_entry(groups, early, mode)
        modes[mode] = dict(
            launch=_linear(models[mode][1]),
            ridge=_linear(ridge),
            hist=_trees(hist),
            errors=errors.tolist(),
            center=info["bias"],
            entry=entry,
        )
    params = dict(
        features=names,
        calibration=calibration,
        offsets=offsets,
        modes=modes,
        spread=spread,
        constant=constant,
        train_end=str(launch.TRAIN_END.date()),
        calibration_end=str(launch.CAL_END.date()),
        volume_weight=VOLUME_WEIGHT,
    )
    encoded = json.dumps(params, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    native = model.get_booster().save_raw(raw_format="ubj")
    digest = _digest(encoded, native)
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    if digest != PIN:
        raise ValueError(f"Refusing to replace frozen models with a different fit ({digest})")
    (out / "volume.json").write_bytes(encoded)
    (out / "volume.ubj").write_bytes(native)
    return digest


def _load(folder):
    encoded = (Path(folder) / "volume.json").read_bytes()
    native = (Path(folder) / "volume.ubj").read_bytes()
    if _digest(encoded, native) != PIN:
        raise ValueError("Frozen volume model hash mismatch")
    model = XGBRegressor(n_jobs=1)
    model.load_model(bytearray(native))
    return json.loads(encoded), model


def main():
    raw = read_chart_csv("data/user-archive/mongo-us-complete.csv")
    catalog = pd.read_csv("data/album-study/h1/candidates.csv.gz", parse_dates=["origin", "target"])
    catalog["known_at"] = pd.to_datetime(catalog.known_at, format="mixed", utc=True)
    with threadpool_limits(1):
        print(freeze(raw, catalog))


def _catalog(catalog, origin):
    target = origin + debut.DAY
    if catalog is None or catalog.empty:
        return pd.DataFrame(columns=[*COLUMNS, "origin", "target", "group_id"])
    for field, expected in (("origin", origin), ("target", target)):
        if field in catalog and not pd.to_datetime(catalog[field]).eq(expected).all():
            raise ValueError("Catalog does not match chart origin")
    day = catalog.reindex(columns=COLUMNS).copy()
    if day[COLUMNS[:6]].isna().any().any() or day.candidate_id.duplicated().any():
        raise ValueError("Missing or duplicate announcement")
    if not day.kind.isin(["single", "album_track"]).all():
        raise ValueError("Unknown release kind")
    if not day.known_at.astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        raise ValueError("Expected timezone-aware known_at")
    day["known_at"] = pd.to_datetime(day.known_at, format="mixed", utc=True)
    if not day.known_at.lt(target.tz_localize("UTC")).all():
        raise ValueError("Announcement after cutoff")
    pos = pd.to_numeric(day.position)
    if not ((pos >= 1) & (pos % 1 == 0)).all():
        raise ValueError("Expected positive integer track positions")
    day["position"] = pos
    album = day[day.kind.eq("album_track")]
    if (
        album[["album_id", "album_artist"]].isna().any().any()
        or album.duplicated(["album_id", "position"]).any()
    ):
        raise ValueError("Invalid album metadata")
    # Artist share is used only in the legacy allocation variants, never dynamic_log.
    return day.assign(
        origin=origin, target=target, artist_share90=0.0, artist_share365=0.0
    ).sort_values("candidate_id")


def _groups(day, history, params, raw):
    models = {
        mode: (launch.HISTORY + [mode], _Linear(p["launch"])) for mode, p in params["modes"].items()
    }
    day = launch.add_launch_features(day, history, 1, models)
    _, features = debut.history_tables(raw, 1, history=history, include_training=False)
    g = debut.group_features(day, features)
    g["constant"] = np.exp(params["constant"]) * g.scale
    for mode, p in params["modes"].items():
        x = g[debut.PROFILE + [mode]]
        ridge = _Linear(p["ridge"]).decision_function(x)
        trees = _tree_prediction(p["hist"], x.to_numpy(float))
        lift = 0.25 * g["guest_" + mode].clip(0, 1.5)
        g["loc_" + mode] = np.log(g.scale) + (ridge + trees) / 2 + p["center"] + lift
        entry = p["entry"]
        z = np.column_stack([g["prior_" + mode], g.catalog / 2, g.n_debut, g.is_album * 2])
        g["entry_" + mode] = expit(z @ entry["coefficients"] + entry["intercept"])
    return day, g


def predict(raw, catalog=None, folder=FOLDER):
    """Prepare the H1 race without fitting. Last normalized chart date is the origin."""
    params, model = _load(folder)
    origin = raw.date.max()
    if pd.isna(origin) or origin < retention.VAL_END:
        raise ValueError("Need post-fit chart history")
    day = _catalog(catalog, origin)
    x = retention.features(raw, 1)
    songs = x[x.origin.eq(origin)].copy()
    if len(songs) != 30:
        raise ValueError("Incomplete origin top 30")
    songs["mu"], songs["sigma"] = retention.predict_quantiles(model, songs, params["features"])
    songs = retention.apply_calibration(songs, params["calibration"])[retention.OUTPUT].reset_index(
        drop=True
    )
    groups = pd.DataFrame()
    if not day.empty:
        day, groups = _groups(day, _history(raw), params, raw)
    errors = {m: np.array(p["errors"]) for m, p in params["modes"].items()}
    return songs, day, groups, errors, params["spread"], params["offsets"]


def simulate(raw, catalog, base, folder=FOLDER):
    """Return a label-free forecast plus simulated track and group diagnostics."""
    songs, day, groups, errors, spread, offsets = predict(raw, catalog, folder)
    if "candidate_id" not in base:
        base = base.rename(columns={"track_id": "candidate_id"})
    cols = ["candidate_id", "origin", "target", "is_leader", "is_other", "probability"]
    b = base[cols].copy().reset_index(drop=True)
    for field in ("origin", "target"):
        if not b[field].eq(songs[field].iat[0]).all():
            raise ValueError("Prior does not match chart origin")
    if b.candidate_id.duplicated().any() or b.is_leader.sum() != 1:
        raise ValueError("Invalid prior identities")
    old, new = launch.allocate(day, b, "dynamic_log", offsets)
    names = raw.sort_values("date").drop_duplicates("track_id", keep="last").set_index("track_id")
    b["title"] = b.candidate_id.map(names.track_name).fillna("")
    b["artist"] = b.candidate_id.map(names.artist_names).fillna("")
    b["is_release"] = 0
    b["known_at"] = pd.Series(pd.NaT, dtype="datetime64[ns, UTC]", index=b.index)
    b["probability"] = old
    if not day.empty:
        extra = day.assign(is_release=1, is_other=0, is_leader=0, probability=new)
        b = pd.concat([b, extra[b.columns]], ignore_index=True)
    forecasts, tracks, releases = race.simulate(b, songs, day, groups, errors, spread)
    frame = b.assign(**forecasts)
    frame["hybrid"] = VOLUME_WEIGHT * frame.volume + (1 - VOLUME_WEIGHT) * frame.dynamic_log
    frame["probability"] = frame.volume
    return frame, tracks, releases


if __name__ == "__main__":
    main()
