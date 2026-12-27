"""Point-in-time stream distributions for songs already in the top 30.

A shared standard normal shock has coefficient 'shared' in log-stream units.
Each song also takes an independent standard normal shock with coefficient
sqrt(sigma**2 - shared**2). The forecast median in streams is exp(mu).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from xgboost import XGBRegressor

from .launch import credits

TRAIN_END = pd.Timestamp("2023-12-31")
CAL_END = pd.Timestamp("2024-06-30")
VAL_END = pd.Timestamp("2024-12-31")
TEST_END = pd.Timestamp("2025-08-12")
Z80 = float(ndtri(0.90))
OUTPUT = ["origin", "target", "candidate_id", "rank", "mu", "sigma", "shared", "current_streams"]


def features(raw, horizon):
    """Create forecast rows even when the target chart has not been published.

    Input is the result of astra.data.normalize_chart. Calendar joins leave
    missing chart days or absent tracks as NaN, never as the prior available day.
    """
    if horizon not in (1, 2):
        raise ValueError("Use a one- or two-day horizon")
    r = raw.sort_values(["date", "rank"]).copy()
    if r.empty or not r.streams.gt(0).all():
        raise ValueError("Positive observed chart volumes are required")
    r["volume"] = np.log(r.streams)
    r["market"] = np.log(r.groupby("date").streams.transform("sum"))
    r["share"] = r.volume - r.market
    r["peak"] = r.groupby("track_id").volume.cummax()
    r["tenure"] = r.groupby("track_id").cumcount()
    r["age"] = (r.date - r.groupby("track_id").date.cummin()).dt.days
    r["gap"] = r.groupby("date").volume.transform("max") - r.volume
    r["step"] = r.groupby("date").volume.diff()
    r["below"] = -r.groupby("date").volume.diff(-1)
    r["new_entry"] = r.tenure.eq(0).astype(int)
    leader = r.artist_names.map({s: credits(s)[0] for s in r.artist_names.unique()})
    r["batch"] = r.groupby(["date", leader]).new_entry.transform("sum")
    r["other_tracks"] = r.groupby(["date", leader]).volume.transform("size") - 1
    r["new_count"] = r.groupby("date").new_entry.transform("sum")
    pr = r.loc[r["rank"].le(30)].reset_index(drop=True)
    x = pr[["track_id", "date", "rank", "streams"]].rename(
        columns={"date": "origin", "track_id": "candidate_id", "streams": "current_streams"}
    )
    x["target"] = x.origin + pd.Timedelta(days=horizon)
    for col in [
        "volume",
        "share",
        "market",
        "tenure",
        "age",
        "gap",
        "step",
        "below",
        "batch",
        "other_tracks",
        "new_count",
    ]:
        x[col] = pr[col]
    x["decline"] = pr.volume - pr.peak
    x["dow"] = x.target.dt.dayofweek
    x["month"] = x.target.dt.month
    x["monthday"] = x.target.dt.day
    x["weekend"] = x.dow.ge(5).astype(int)
    x["friday"] = x.dow.eq(4).astype(int)
    # Days from Christmas can identify abrupt changes in seasonal listenership.
    x["holiday"] = np.where(
        x.target.dt.month.eq(12),
        x.target.dt.day - 25,
        np.where(x.target.dt.month.eq(1), x.target.dt.day + 6, -40),
    )
    history = r.set_index(["track_id", "date"])[["volume", "share", "rank"]]
    past = {}
    for lag in sorted({1, 2, 3, 7, 14, 28, 7 - horizon, 14 - horizon}):
        ids = pd.MultiIndex.from_arrays([pr.track_id, pr.date - pd.Timedelta(days=lag)])
        z = history.reindex(ids).reset_index(drop=True)
        past[lag] = z
        if lag in (1, 2, 3, 7, 14, 28):
            x[f"change_{lag}"] = pr.volume - z.volume
            x[f"relative_{lag}"] = pr.share - z.share
            x[f"rise_{lag}"] = z["rank"] - pr["rank"]
    x["acceleration"] = 2 * x.change_1 - x.change_2
    for lag in (7, 14):
        # Same weekday pair one/two weeks earlier.
        x[f"weekly_{lag}"] = past[lag - horizon].volume - past[lag].volume
        x[f"weekly_relative_{lag}"] = past[lag - horizon].share - past[lag].share
    return x


def with_labels(frame, raw):
    """Join exact volume only for fitting and evaluation, flag chart exits."""
    y = raw[["date", "track_id", "streams"]].rename(
        columns={"date": "target", "track_id": "candidate_id", "streams": "actual"}
    )
    f = frame.merge(y, on=["target", "candidate_id"], how="left", validate="one_to_one")
    floor = raw.groupby("date").streams.min()
    f["chart_floor"] = f.target.map(floor)
    # Disappearance yields a censored upper bound, not an observation of zero.
    f["growth"] = np.log(f.actual.fillna(f.chart_floor) / f.current_streams)
    return f


def fit_quantiles(train, feature_names, train_end=TRAIN_END):
    if train.target.max() > train_end or train.growth.isna().any():
        raise ValueError("Invalid volume training window or target")
    # Fixed before scoring validation and test. Give high ranks extra weight.
    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=[0.1, 0.5, 0.9],
        n_estimators=160,
        learning_rate=0.055,
        max_depth=4,
        min_child_weight=24,
        reg_lambda=3,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        n_jobs=1,
        random_state=319,
    )
    model.fit(train[feature_names], train.growth, sample_weight=1 + 2 / np.sqrt(train["rank"]))
    return model


def quantile_predictions(train, future, feature_names, train_end=TRAIN_END):
    model = fit_quantiles(train, feature_names, train_end)
    return predict_quantiles(model, future, feature_names)


def predict_quantiles(model, future, feature_names):
    q = model.predict(future[feature_names]).astype(float)
    # Quantile estimates can cross. Rearranging retains an ordered triple.
    q.sort(axis=1)
    return future.volume.to_numpy() + q[:, 1], np.maximum((q[:, 2] - q[:, 0]) / (2 * Z80), 0.012)


def calibrate(frame, train_end=TRAIN_END, cal_end=CAL_END):
    """Calibrate location and 80% interval width on a disjoint calibration window."""
    if frame.empty or frame.target.min() <= train_end or frame.target.max() > cal_end:
        raise ValueError("Invalid volume calibration window")
    f = frame.dropna(subset=["actual"]).copy()
    f["error"] = np.log(f.actual) - f.mu
    f["group"] = np.select([f["rank"].eq(1), f["rank"].le(5)], [0, 1], default=2)
    factors = []
    for i in range(3):
        g = f[f.group.eq(i)]
        if g.empty:
            raise ValueError("Missing calibration rank group")
        center = float(g.error.median())
        factor = max(0.1, float(((g.error - center).abs() / g.sigma).quantile(0.8) / Z80))
        factors.append(dict(rows=len(g), offset=center, multiplier=factor))
        f.loc[g.index, "standardized"] = (g.error - center) / (g.sigma * factor)
    # Cross-song correlation from within-date pairs. Winsorization gives isolated
    # title changes or disappearances little influence on the shared component.
    z = f.standardized.clip(-3, 3)
    z = (z - z.mean()) / max(z.std(ddof=0), 1e-8)
    groups = z.groupby(f.target)
    n = groups.size()
    denom = (n * (n - 1)).sum()
    rho = float(
        np.clip((groups.sum() ** 2 - (z**2).groupby(f.target).sum()).sum() / max(denom, 1), 0, 0.95)
    )
    return dict(rank_groups=factors, shared_rho=rho, days=f.target.nunique())


def apply_calibration(frame, cal):
    out = frame.copy()
    for c, mask in zip(
        cal["rank_groups"],
        [out["rank"].eq(1), out["rank"].between(2, 5), out["rank"].gt(5)],
        strict=True,
    ):
        out.loc[mask, "mu"] += c["offset"]
        out.loc[mask, "sigma"] *= c["multiplier"]
    out["shared"] = out.sigma * np.sqrt(cal["shared_rho"])
    if (
        not np.isfinite(out[["mu", "sigma", "shared"]]).all().all()
        or not out.sigma.gt(out.shared).all()
    ):
        raise ValueError("Invalid volume distribution")
    return out


def metrics(rows):
    y = rows.dropna(subset=["actual"])
    if y.empty:
        return dict(observed=0, eligible=len(rows))
    med = np.exp(y.mu)
    z = (np.log(y.actual) - y.mu) / y.sigma
    return dict(
        eligible=len(rows),
        observed=len(y),
        mae=float((med - y.actual).abs().mean()),
        unchanged_mae=float((y.current_streams - y.actual).abs().mean()),
        median_absolute_percent_error=float(((med / y.actual - 1).abs() * 100).median()),
        coverage80=float(z.abs().le(Z80).mean()),
        mean_log_sigma=float(y.sigma.mean()),
        bias_streams=float((med - y.actual).mean()),
    )


def run(raw, horizon, out, cutoffs=(TRAIN_END, CAL_END, VAL_END, TEST_END)):
    """Fit once and use disjoint calibration, validation and test target dates.

    Cutoffs are inclusive. By default fit on 2022–23, calibrate on H1 2024.
    """
    train_end, cal_end, val_end, test_end = map(pd.Timestamp, cutoffs)
    if not train_end < cal_end < val_end < test_end:
        raise ValueError("Expected increasing training, calibration, validation and test cutoffs")
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    x = features(raw, horizon)
    names = [
        k for k in x.columns if k not in ("origin", "target", "candidate_id", "current_streams")
    ]
    train = with_labels(x[x.target.le(train_end)], raw).dropna(subset=["growth"])
    pred = x[x.target.gt(train_end) & x.target.le(test_end)].copy()
    pred["mu"], pred["sigma"] = quantile_predictions(train, pred, names, train_end)
    # The earliest validation origin can precede the calibration cutoff for H2.
    # Keep both fitted stages frozen before their first forecast is issued.
    last_cal_target = cal_end - pd.Timedelta(days=horizon - 1)
    calibration = pred[pred.origin.ge(train_end) & pred.target.le(last_cal_target)]
    cal = calibrate(with_labels(calibration, raw), train_end, last_cal_target)
    df = apply_calibration(pred[pred.target.gt(cal_end)], cal)[OUTPUT].reset_index(drop=True)
    df.to_csv(dest / "existing.csv.gz", index=False)
    evaluation = with_labels(df, raw).dropna(subset=["chart_floor"])
    report = dict(
        horizon=horizon,
        train_rows=len(train),
        train_exits=int(train.actual.isna().sum()),
        train_end=str(train_end.date()),
        cal_end=str(cal_end.date()),
        first_cal_target=str(calibration.target.min().date()),
        last_cal_target=str(calibration.target.max().date()),
        val_end=str(val_end.date()),
        test_end=str(test_end.date()),
        calibration=cal,
        method="Fixed XGBoost growth quantiles at 10/50/90%, calibrated by ranks 1, 2–5, 6–30. Fit chart exits at the observed chart floor as an upper bound. Score exact observations only.",
    )
    for name, split in [
        ("val", evaluation.target.le(val_end)),
        ("test", evaluation.target.gt(val_end)),
    ]:
        rows = evaluation[split]
        report[name] = dict(
            days=rows.target.nunique(),
            incumbent=metrics(rows[rows["rank"].eq(1)]),
            challengers=metrics(rows[rows["rank"].between(2, 5)]),
            top30=metrics(rows),
        )
    (dest / "existing-summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return df
