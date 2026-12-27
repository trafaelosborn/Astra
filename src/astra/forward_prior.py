"""Freeze and score the H1 competition prior selected in the historical study.

Training ends in December 2023, calibration in June 2024. The two XGBoost
models and the Friday unseen-risk adjustment were selected on H2 2024.
Forecasting uses only the supplied chart prefix, with no invented target day.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit

from .data import chart_fingerprint, normalize_chart
from .evolution import Groups, calibration, candidate_features, fit_challenger_xgb
from .release_risk import label_days, train_prior
from .transition import (
    CHALLENGER,
    DAY,
    augment_context,
    binary_calibration,
    factor_probabilities,
    fit_binary_xgb,
    named_change_rows,
    named_rows,
)

TRAIN_END = pd.Timestamp("2023-12-31")
CAL_END = pd.Timestamp("2024-06-30")
SELECTION_END = pd.Timestamp("2024-12-31")
FOLDER = Path("data/forward/frozen")
FIT_SHA256 = "57fa88901b51c5f39fff2bd3f3400ca582bcb5d9a4667b82da203541b5baa65f"
PRIOR_SHA256 = "4be43c7401b804a5b47ca089b2b55fb91379b2d819db086cf1e56a35c5a21c31"
OUTPUT = ["origin", "target", "track_id", "rank", "age", "is_leader", "is_other"]


def _margin(model, rows, cols):
    return model.predict(rows[cols].to_numpy(float), output_margin=True).astype(float)


def _fit(pool, days, released, folder):
    train = days[days.target.le(TRAIN_END)]
    cal = days[days.target.gt(TRAIN_END) & days.target.le(CAL_END)]
    hazard = fit_binary_xgb(train, "change")
    slope, intercept = binary_calibration(_margin(hazard, cal, DAY), cal.change)

    fit_rows = named_change_rows(pool, train)
    cal_rows = named_change_rows(pool, cal)
    challenger = fit_challenger_xgb(fit_rows[CHALLENGER].to_numpy(float), Groups(fit_rows))
    temperature = calibration(_margin(challenger, cal_rows, CHALLENGER), Groups(cal_rows))

    # The adjusted archive overwrites the old linear unknown factor entirely.
    unseen = train_prior(released[released.target.le(TRAIN_END)], stratified=True)
    risks = unseen(pd.DataFrame({"friday": [False, True]}))
    info = {
        "version": 1,
        "xgboost": xgb.__version__,
        "train_through": TRAIN_END.date().isoformat(),
        "calibrate_through": CAL_END.date().isoformat(),
        "select_through": SELECTION_END.date().isoformat(),
        "features": {"hazard": DAY, "challenger": CHALLENGER},
        "hazard_slope": slope,
        "hazard_intercept": intercept,
        "named_temperature": temperature,
        "conditional_unseen": {"friday": risks[1], "other": risks[0]},
        "sha256": {},
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, model in (("hazard", hazard), ("challenger", challenger)):
        path = folder / f"{name}.ubj"
        model.save_model(path)
        info["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def freeze(raw, folder=FOLDER):
    """Rebuild the selected H1 prior, rejecting a different historical training set."""
    folder = Path(folder)
    raw = normalize_chart(raw)
    fit_raw = raw[raw.date.le(CAL_END)]
    digest = chart_fingerprint(fit_raw)
    if digest != FIT_SHA256:
        raise ValueError("Historical H1 training/calibration chart fingerprint mismatch")
    pool, days = augment_context(candidate_features(fit_raw), fit_raw)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        info = _fit(pool, days, label_days(fit_raw), stage)
        info["fit_chart_sha256"] = digest
        data = (json.dumps(info, indent=2, allow_nan=False) + "\n").encode()
        if hashlib.sha256(data).hexdigest() != PRIOR_SHA256:
            raise ValueError("Rebuild differs from frozen H1 prior. Check package versions.")
        (stage / "prior.json").write_bytes(data)
        for name in ("hazard.ubj", "challenger.ubj", "prior.json"):
            (stage / name).replace(folder / name)
    return info


def _load(folder, info, name):
    data = (folder / f"{name}.ubj").read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"][name]:
        raise ValueError(f"Frozen H1 {name} checksum mismatch")
    model = xgb.XGBClassifier(n_jobs=2)
    model.load_model(bytearray(data))
    return model


def _score(pool, day, folder):
    data = (folder / "prior.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != PRIOR_SHA256:
        raise ValueError("Frozen H1 prior manifest checksum mismatch")
    info = json.loads(data)
    if (
        info["version"] != 1
        or info["fit_chart_sha256"] != FIT_SHA256
        or info["features"] != {"hazard": DAY, "challenger": CHALLENGER}
    ):
        raise ValueError("Incompatible frozen H1 prior")
    hazard = _load(folder, info, "hazard")
    challenger = _load(folder, info, "challenger")
    h = expit(info["hazard_slope"] * _margin(hazard, day, DAY) + info["hazard_intercept"])
    risks = info["conditional_unseen"]
    u = np.where(day.target.dt.dayofweek.eq(4), risks["friday"], risks["other"])
    named = named_rows(pool)
    logits = info["named_temperature"] * _margin(challenger, named, CHALLENGER)
    conditional = np.exp(Groups(named).logp(logits))
    p = factor_probabilities(pool, day, h, u, conditional)
    return pool[OUTPUT].assign(probability=p)


def predict(raw, folder=FOLDER):
    """Score the next calendar day after the last supplied chart, without any refit."""
    raw = normalize_chart(raw)
    origin = raw.date.max()
    if origin < SELECTION_END:
        raise ValueError("H1 target must follow the model selection period")
    if raw.date.eq(origin).sum() < 2:
        raise ValueError("At least two current tracks required for the H1 prior")
    pool, day = augment_context(candidate_features(raw, forward=True), raw)
    return _score(pool, day, Path(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args()
    print(json.dumps(freeze(pd.read_csv(args.chart), args.output), indent=2))


if __name__ == "__main__":
    main()
