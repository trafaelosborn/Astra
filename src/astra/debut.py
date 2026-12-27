"""Censored debut distributions. A release group is a single or one announced album."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .launch import CAL_END, HISTORY, TRAIN_END, LaunchHistory

PROFILE = HISTORY + ["recent_max", "recent_average", "last_volume"]
DAY = pd.Timedelta(days=1)
MODES = ("log", "raw")


def dated_labels(candidates, raw):
    """Add observations for scoring only. Unmatched releases have no recorded stream count."""
    f = candidates.copy()
    daily = raw[["date", "track_id", "streams", "rank"]].rename(
        columns={"date": "target", "track_id": "matched_id", "rank": "actual_rank"}
    )
    f = f.merge(daily, on=["target", "matched_id"], how="left", validate="many_to_one")
    if not f.matched_rank.eq(f.actual_rank.fillna(0)).all():
        raise ValueError("Mismatch between catalog and actual chart")
    first = raw.groupby("track_id").date.min()
    f["first_on_date"] = f.matched_id.map(first).eq(f.target)
    return f


def market_scale(raw):
    """Smooth the bottom chart volume over observed days, with calendar gaps left missing."""
    floor = raw.groupby("date").streams.min().sort_index()
    if not floor.gt(0).all():
        raise ValueError("Nonpositive chart volume")
    return floor.rolling("28D", min_periods=1).median()


def history_tables(raw, horizon, *, history=None, include_training=True):
    """First-chart proxy per lead artist and release date, with strict origin-only features."""
    if history is None:
        history = LaunchHistory(raw, pd.DataFrame(columns=["artist_key", "date", "views"]))
    scale = market_scale(raw)
    first = history.first[history.first.date.ge(history.dates.min() + 60 * DAY)].copy()
    first["adjusted"] = np.log(first.streams / first.date.map(scale))
    primary = first.groupby(["primary", "date"], as_index=False).agg(
        peak_volume=("streams", "max"), adjusted=("adjusted", "max")
    )
    by_lead = {k: (g.date.to_numpy(), g.adjusted.to_numpy()) for k, g in primary.groupby("primary")}

    def features(lead, origin):
        stats = history.stats(lead, origin, horizon).copy()
        mx = avg = last = 0.0
        if lead in by_lead:
            dt, z = by_lead[lead]
            mask = (dt <= origin.to_datetime64()) & (dt > (origin - 730 * DAY).to_datetime64())
            if mask.any():
                recency = np.exp2(
                    -((origin.to_datetime64() - dt[mask]) / np.timedelta64(1, "D")) / 365
                )
                mx = float((z[mask] * np.sqrt(recency)).max())
                avg = float((z[mask] @ recency) / (recency.sum() + 1))
                last = float(z[mask][-1] * recency[-1])
        return dict(
            stats, recent_max=mx, recent_average=avg, last_volume=last, scale=scale.loc[origin]
        )

    if not include_training:
        return None, features
    rows = []
    for r in primary.itertuples():
        origin = r.date - horizon * DAY
        if (
            r.date < history.dates.min() + 180 * DAY
            or r.date > CAL_END - (horizon - 1) * DAY
            or origin not in scale.index
        ):
            continue
        row = features(r.primary, origin)
        row.update(
            primary=r.primary,
            target=r.date,
            origin=origin,
            response=np.log(r.peak_volume / row["scale"]),
        )
        rows.append(row)
    return pd.DataFrame(rows), features


def group_features(candidates, features):
    """No future IDs or target ranks are passed to the volume or entry models."""
    rows = []
    for (target, group), g in candidates.groupby(["target", "group_id"]):
        r = g.iloc[0]
        if g.origin.nunique() != 1 or g.lead.nunique() != 1 or g.kind.nunique() != 1:
            raise ValueError("Ambiguous release group")
        if g.known_at.isna().any() or not (g.known_at < target.tz_localize("UTC")).all():
            raise ValueError("Release unavailable by cutoff")
        row = features(r.lead, r.origin)
        album = int(r.kind == "album_track")
        row.update(
            origin=r.origin,
            target=target,
            group_id=group,
            artist=r.album_artist if album else r.artist,
            is_album=album,
            tracks=len(g),
            known_at=g.known_at.max(),
        )
        for mode in MODES:
            row["guest_" + mode] = 0.0 if album else float(r["bonus_" + mode])
            row["prior_" + mode] = float(r["score_" + mode])
        rows.append(row)
    return pd.DataFrame(rows)


def fit_peaks(proxy, groups, mode, *, fitted=None):
    """Fit location through 2023. Calibrate with out-of-time early-2024 Friday errors."""
    x = PROFILE + [mode]
    train = proxy[proxy.target.le(TRAIN_END)]
    cal = proxy[proxy.origin.ge(TRAIN_END) & proxy.target.le(CAL_END) & proxy.friday.eq(1)]
    if train.empty or len(cal) < 20:
        raise ValueError("Insufficient history")
    models = [
        make_pipeline(StandardScaler(), Ridge(alpha=25)),
        HistGradientBoostingRegressor(
            max_iter=120,
            max_leaf_nodes=8,
            min_samples_leaf=18,
            l2_regularization=2,
            learning_rate=0.045,
            random_state=17,
            early_stopping=False,
        ),
    ]
    for m in models:
        m.fit(train[x], train.response)

    if fitted is not None:
        fitted[mode] = models

    def predict(frame):
        return np.mean([m.predict(frame[x]) for m in models], axis=0)

    err = cal.response.to_numpy() - predict(cal)
    center = float(np.median(err))
    # The group proxy did not observe the guest at training time. Treat a known
    # collaborator as a small, bounded prospective lift, never as an extra release.
    lift = 0.25 * groups["guest_" + mode].clip(0, 1.5)
    loc = np.log(groups.scale) + predict(groups) + center + lift
    baseline = float(train.loc[train.friday.eq(1), "response"].median())
    return (
        loc,
        err - center,
        baseline,
        dict(
            train=len(train),
            calibration_fridays=len(cal),
            bias=center,
            calibration_dates=int(cal.target.nunique()),
            constant_ratio=float(np.exp(baseline)),
            log_error_quantiles=np.quantile(err - center, [0.1, 0.5, 0.9]).tolist(),
        ),
    )


def fit_entry(groups, early_labels, mode):
    """Model the event of a matched chart entry, including the many unobserved titles."""
    if not early_labels.target.le(CAL_END).all():
        raise ValueError("No post-calibration outcomes in entry fit")
    hits = early_labels.groupby(["target", "group_id"]).matched_rank.max().gt(0).rename("hit")
    early = groups[groups.target.le(CAL_END)].join(
        hits, on=["target", "group_id"], validate="one_to_one"
    )
    if early.hit.isna().any() or early.hit.nunique() < 2:
        raise ValueError("Missing entry outcomes")

    # Fixed feature scales prevent the small number of albums from defining the penalty.
    def x(g):
        return np.column_stack([g["prior_" + mode], g.catalog / 2, g.n_debut, g.is_album * 2])

    clf = LogisticRegression(C=0.75, max_iter=1000).fit(x(early), early.hit.astype(int))
    return clf.predict_proba(x(groups))[:, 1], dict(
        groups=len(early),
        hits=int(early.hit.sum()),
        album_groups=int(early.is_album.sum()),
        dates=int(early.target.nunique()),
        coefficients=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
    )


def track_spread(early):
    """Estimate within-album dispersion after removing the common launch scale."""
    if not early.target.le(CAL_END).all():
        raise ValueError("No test releases in album calibration")
    g = early[early.kind.eq("album_track") & early.first_on_date].copy()
    g["relative"] = np.log(g.streams) + 0.27 * np.log(g.position) - 0.45 * g.bonus_log
    by = g.groupby(["target", "group_id"]).relative
    errors = (g.relative - by.transform("mean"))[by.transform("size").gt(1)]
    return float(np.clip(errors.std() if len(errors) > 4 else 0.35, 0.18, 0.65)), int(len(errors))


def fit(raw, catalog, horizon, out):
    if not (catalog.target - catalog.origin).dt.days.eq(horizon).all():
        raise ValueError("Mixed horizons")
    proxy, features = history_tables(raw, horizon)
    groups = group_features(catalog, features)
    early = dated_labels(catalog[catalog.target.le(CAL_END)], raw)
    spread, n = track_spread(early)
    errors = {}
    report = dict(within_album_log_sigma=spread, album_calibration_tracks=n)
    for mode in MODES:
        loc, errors[mode], constant, stats = fit_peaks(proxy, groups, mode)
        groups["loc_" + mode] = loc
        groups["entry_" + mode], stats["entry"] = fit_entry(groups, early, mode)
        report[mode] = stats
    groups["constant"] = np.exp(constant) * groups.scale
    proxy.to_csv(out / "debut-proxy.csv.gz", index=False)
    groups.to_csv(out / "release-inputs.csv.gz", index=False)
    pd.DataFrame(errors).to_csv(out / "peak-residuals.csv", index=False)
    return groups, errors, spread, report
