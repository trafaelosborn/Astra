"""Score completed release simulations. No outcome columns are used in prediction."""

import numpy as np
import pandas as pd

from astra.debut import dated_labels

GROUP = ["target", "group_id"]
TRACK = GROUP + ["candidate_id"]
QUANTILES = ["q10", "q50", "q90"]
EXCLUSIONS = {
    "all": [],
    "without_may16": ["2025-05-16"],
    "without_both_wallen": ["2025-04-18", "2025-05-16"],
}


def _join(pred, truth, keys, entry):
    if pred[keys].isna().any().any() or truth[keys].isna().any().any():
        raise ValueError("Missing forecast identity")
    columns = [entry, "p_beat", "p_race"]
    if not all(pred[k].between(0, 1).all() for k in columns):
        raise ValueError("Invalid probability")
    q = pred[QUANTILES]
    complete = q.notna().all(axis=1)
    if not complete.eq(q.notna().any(axis=1)).all():
        raise ValueError("Partial volume interval")
    values = q[complete].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values) < 0).any():
        raise ValueError("Invalid volume quantiles")
    selected = keys + columns + QUANTILES
    if entry == "entry":
        selected.append("constant")
        if not (np.isfinite(pred.constant) & pred.constant.gt(0)).all():
            raise ValueError("Invalid conditional constant")
    f = pred[selected].merge(truth, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not f.pop("_merge").eq("both").all():
        raise ValueError("Forecasts differ from simulated catalog")
    f["entry_brier"] = (f[entry] - f.charted.astype(float)) ** 2
    f["race_brier"] = (f.p_race - f.winner) ** 2
    f["beat_brier"] = (f.p_beat - f.beat) ** 2
    observed = f.peak_streams if entry == "entry" else f.streams
    valid = f.first_on_date & f.q50.notna()
    f["absolute_error"] = (observed - f.q50).abs().where(valid)
    f["covered80"] = observed.between(f.q10, f.q90).astype(float).where(valid)
    if entry == "entry":
        f["constant_error"] = (observed - f.constant).abs().where(valid)
    return f


def _summarize(f):
    report = dict(
        rows=len(f),
        dates=int(f.target.nunique()),
        charted=int(f.charted.sum()),
        winners=int(f.winner.sum()),
        beat_observable=int(f.beat.notna().sum()),
        beats=int(f.beat.sum()),
        first_on_date=int(f.first_on_date.sum()),
        volume_scored=int(f.absolute_error.notna().sum()),
        volume_dates=int(f.loc[f.absolute_error.notna(), "target"].nunique()),
    )
    metrics = dict(
        entry_brier="entry_brier",
        race_brier="race_brier",
        beat_brier="beat_brier",
        mae="absolute_error",
        coverage80="covered80",
    )
    if "constant_error" in f:
        metrics["constant_mae"] = "constant_error"
    # Equal date weight even for album drops. Dates with no usable label have no volume score.
    by_date = f.groupby("target")[list(metrics.values())].mean()
    for key, col in metrics.items():
        report[key] = float(f[col].mean()) if f[col].notna().any() else None
        report["date_" + key] = float(by_date[col].mean()) if by_date[col].notna().any() else None
    return report


def score(raw, catalog, tracks, groups):
    """Return per-track and per-release outcomes plus diagnostics for one simulated split.

    A chart match counts for entry even if the track previously charted. Volume errors
    compare first observed entries only. Albums contribute one peak over those entries.
    Unmatched titles have unknown streams. If neither competitor is on the target
    chart we cannot tell which had more streams, so head-to-head errors are missing.
    """
    if set(tracks.target) != set(groups.target):
        raise ValueError("Inconsistent simulation dates")
    selected = catalog[catalog.target.isin(tracks.target)]
    data = dated_labels(selected, raw)
    leaders = raw.loc[raw["rank"].eq(1)].set_index("date").track_id
    if not data.target.isin(leaders.index).all() or not data.origin.isin(leaders.index).all():
        raise ValueError("Missing chart day")
    data["incumbent"] = data.origin.map(leaders)
    chart = raw[["date", "track_id", "rank", "streams"]].rename(
        columns=dict(
            date="target", track_id="incumbent", rank="incumbent_rank", streams="incumbent_streams"
        )
    )
    data = data.merge(chart, on=["target", "incumbent"], how="left", validate="many_to_one")
    data["charted"] = data.actual_rank.notna()
    data["winner"] = data.actual_rank.eq(1).astype(int)
    data["beat"] = (
        data.actual_rank.lt(data.incumbent_rank.fillna(np.inf))
        .astype(float)
        .where(data.charted | data.incumbent_rank.notna())
    )
    metadata = [
        "origin",
        "kind",
        "title",
        "artist",
        "album",
        "album_artist",
        "position",
        "known_at",
        "matched_id",
        "matched_rank",
        "actual_rank",
        "first_on_date",
        "streams",
        "charted",
        "winner",
        "incumbent",
        "incumbent_rank",
        "incumbent_streams",
        "beat",
    ]
    t = _join(tracks, data[TRACK + [k for k in metadata if k in data]], TRACK, "p_chart")
    if "album" in data:
        data["title"] = data.album.fillna(data.title)
    if "album_artist" in data:
        data["artist"] = data.album_artist.fillna(data.artist)
    labels = data.groupby(GROUP, as_index=False).agg(
        origin=("origin", "first"),
        artist=("artist", "first"),
        title=("title", "first"),
        known_at=("known_at", "max"),
        tracks=("candidate_id", "size"),
        charted=("charted", "any"),
        charted_tracks=("charted", "sum"),
        first_on_date=("first_on_date", "any"),
        first_tracks=("first_on_date", "sum"),
        winner=("winner", "max"),
        best_rank=("actual_rank", "min"),
        incumbent=("incumbent", "first"),
        incumbent_rank=("incumbent_rank", "first"),
        incumbent_streams=("incumbent_streams", "first"),
        beat=("beat", "max"),
    )
    peaks = (
        t[t.first_on_date]
        .sort_values(["streams", "actual_rank"], ascending=[False, True])
        .drop_duplicates(GROUP)[GROUP + ["streams", "candidate_id", "title"]]
        .rename(columns=dict(streams="peak_streams", candidate_id="peak_id", title="peak_title"))
    )
    labels = labels.merge(peaks, on=GROUP, how="left", validate="one_to_one")
    g = _join(groups, labels, GROUP, "entry")
    report = {
        section: {
            name: _summarize(f[~f.target.isin(pd.to_datetime(exclude))])
            for name, f in (("groups", g), ("tracks", t))
        }
        for section, exclude in EXCLUSIONS.items()
    }
    return t, g, report
