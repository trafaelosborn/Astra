"""Reproduce the 2024 diagnostic and 2025 album study on the pinned chart archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from astra.data import normalize_chart
from astra.launch import (
    MODELS,
    LaunchHistory,
    add_launch_features,
    allocate,
    chart_for_matching,
    fit_models,
    fit_offsets,
    make_album_rows,
)
from astra.prerelease import attach_outcomes, candidate_features, strict_catalog

ROOT = Path("data/album-study")
PRE = Path("data/prerelease")
FORECAST = [
    "origin",
    "target",
    "candidate_id",
    "is_release",
    "is_other",
    "is_leader",
    "y",
    "title",
    "artist",
    "known_at",
]


def catalog(raw, h, shortlist, tracks, out):
    previews = strict_catalog(
        pd.read_csv(PRE / "weekly-releases.csv"), pd.read_csv(PRE / "source-timestamps.csv")
    )
    singles = candidate_features(previews, raw, h)
    singles["position"] = 1
    album = make_album_rows(tracks, shortlist, raw, singles, h)
    album.to_csv(out / "album-inclusion.csv", index=False)
    new = album[album.reason.eq("included")].merge(
        shortlist[["candidate_id", "artist_share90", "artist_share365"]].rename(
            columns={"candidate_id": "album_id"}
        ),
        on="album_id",
        validate="many_to_one",
    )
    return (
        pd.concat([singles, new], ignore_index=True)
        .sort_values(["target", "candidate_id"])
        .reset_index(drop=True)
    )


def split_base(h, split):
    path = (
        Path("data/competition/music-upload") / f"{split}-release-adjusted-probabilities.csv.gz"
        if h == 1
        else PRE / "h2-base" / f"{split}-probabilities.csv.gz"
    )
    f = pd.read_csv(path, parse_dates=["origin", "target"]).rename(
        columns={"track_id": "candidate_id"}
    )
    if not (f.target - f.origin).dt.days.eq(h).all():
        raise ValueError("Wrong horizon")
    f["is_release"] = 0
    f["title"] = ""
    f["artist"] = ""
    f["known_at"] = pd.Series(pd.NaT, dtype="datetime64[ns, UTC]", index=f.index)
    return f


def daily(base, day, offsets, split):
    b = base.reset_index(drop=True)
    day = day.reset_index(drop=True)
    # The predictors receive no rank/identity labels from the target chart.
    observed = int(b.loc[b.is_other.eq(1), "y"].item())
    day["y"] = day.winner.astype(int)
    if day.y.sum() != 1 or not observed:
        day["y"] = 0
    b.loc[b.is_other.eq(1), "y"] = observed - day.y.sum()
    day["is_release"] = 1
    day["is_other"] = day["is_leader"] = 0
    entities = pd.concat([b[FORECAST], day[FORECAST]], ignore_index=True)
    y = entities.y.to_numpy()
    if y.sum() != 1:
        raise ValueError("Expected exactly one winner")
    truth = int(np.argmax(y))
    view = day.drop(columns=["y", "winner", "matched_rank", "matched_id", "ambiguous", "top20"])
    best = day.loc[day.matched_rank.gt(0), "matched_rank"].min()
    best_ids = np.flatnonzero(day.matched_rank.eq(best))
    for m in MODELS:
        old, q = allocate(view, b.drop(columns="y"), m, offsets)
        p = np.r_[old, q]
        winprob = p[truth]
        best_index = int(p.argmax())
        is_release = truth >= len(b)
        release_idx = truth - len(b)

        def position(index):
            if q[index] <= 0:
                return None
            # Require unique top rank. Use the worst tied position.
            return int((q >= q[index]).sum())

        label = entities.iloc[truth]
        row = dict(
            target=b.target.iloc[0],
            split=split,
            model=m,
            truth=label.candidate_id,
            actual_release=bool(is_release),
            actual_album=bool(is_release and day.iloc[release_idx].kind == "album_track"),
            winner_title=label.title,
            winner_prob=float(winprob),
            release_mass=float(q.sum()),
            residual_other=float(p[entities.is_other.eq(1).to_numpy()][0]),
            incumbent=float(p[entities.is_leader.eq(1).to_numpy()][0]),
            has_catalog=bool(len(q)),
            other_won=bool(observed),
            changed=not bool(label.is_leader),
            top1=int(truth == best_index),
            named_top1=int(truth == best_index and not label.is_other),
            named_change_hit=int(
                truth == best_index and not label.is_leader and not label.is_other
            ),
            brier=float(np.square(p - y).sum()),
            release_brier=float((q.sum() - is_release) ** 2),
            nll=-np.log(winprob) if winprob > 0 else None,
            release_rank=position(release_idx) if is_release else None,
            best_release_rank=position(best_ids[0]) if len(best_ids) == 1 else None,
            listed_charted=bool(len(best_ids) == 1),
            argmax=entities.candidate_id.iloc[best_index],
        )
        yield entities.assign(model=m, probability=p), row


def summarize(g):
    c = g[g.has_catalog]
    release = c[c.actual_release]
    return dict(
        days=len(g),
        brier=g.brier.mean(),
        catalog_days=len(c),
        catalog_brier=c.brier.mean(),
        release_event_brier=c.release_brier.mean(),
        release_mass_mean=c.release_mass.mean(),
        nll=g.nll.mean() if g.nll.notna().all() else None,
        top1=int(g.top1.sum()),
        named_correct=int(g.named_top1.sum()),
        change_days=int(g.changed.sum()),
        named_change_hits=int(g.named_change_hit.sum()),
        other_won_on_preview=int(c.other_won.sum()),
        covered=int(release.winner_prob.gt(0).sum()),
        top3_on_releases=int(release.release_rank.le(3).sum()),
        best_new_song_first=int(c.best_release_rank.eq(1).sum()),
        best_new_song_weeks=int(c.listed_charted.sum()),
        named_release_wins=int(release.top1.sum()),
    )


def run(h):
    out = ROOT / f"h{h}"
    out.mkdir(exist_ok=True, parents=True)
    raw = normalize_chart(pd.read_csv("data/user-archive/mongo-us-complete.csv"))
    shortlist = pd.concat(
        [pd.read_csv(ROOT / f"albums-{y}.csv") for y in (2024, 2025)], ignore_index=True
    )
    tracks = pd.concat(
        [pd.read_csv(ROOT / p) for p in ("tracks-2024.csv", "album-tracks.csv")], ignore_index=True
    )
    views = pd.read_csv(ROOT / "pageviews.csv.gz", parse_dates=["date"])
    history = LaunchHistory(raw, views)
    training = history.training(h)
    models = fit_models(training)
    training.to_csv(out / "debut-training.csv.gz", index=False)
    print("training", len(training), training.top5.sum(), flush=True)
    c = catalog(raw, h, shortlist, tracks, out)
    features = add_launch_features(c, history, h, models)
    labels = attach_outcomes(features, chart_for_matching(raw))
    labels.to_csv(out / "candidates.csv.gz", index=False)
    offsets, cal = fit_offsets(labels, history.friday_rate(h))
    print("calibration", cal, flush=True)
    days = {k: v for k, v in labels.groupby("target")}
    rows = []
    report = {
        "horizon": h,
        "calibration": cal,
        "debut_groups": len(training),
        "top5_groups": int(training.top5.sum()),
        "coefficients": {
            name: dict(zip(cols, model[-1].coef_[0])) for name, (cols, model) in models.items()
        },
    }
    for split in ("val", "test"):
        table = split_base(h, split)
        sub = labels[labels.target.isin(table.target)]
        predictions = []
        for k, b in table.groupby("target"):
            day = days.get(k, labels.iloc[0:0]).copy()
            for forecast, record in daily(b, day, offsets, split):
                if split == "test":
                    predictions.append(forecast)
                rows.append(record)
        if split == "test":
            all_pred = pd.concat(predictions, ignore_index=True)
            old = pd.read_csv(PRE / f"h{h}" / "artist-probabilities.csv.gz", parse_dates=["target"])
            comp = old.merge(
                all_pred[all_pred.model.eq("singles")],
                on=["target", "candidate_id"],
                validate="one_to_one",
                suffixes=("_old", "_new"),
            )
            if len(comp) != len(old) or not np.allclose(
                comp.probability_old, comp.probability_new, atol=1e-12, rtol=0
            ):
                raise ValueError("Failed frozen singles replication")
            all_pred.to_csv(
                out / "forecasts.csv.gz",
                compression={"method": "gzip", "compresslevel": 2},
                index=False,
            )
        frame = pd.DataFrame(rows)
        result = {m: summarize(g) for m, g in frame[frame.split.eq(split)].groupby("model")}
        report[split] = dict(
            models=result,
            album_candidates=int(sub.kind.eq("album_track").sum()),
            albums=int(sub.album_id.nunique()),
            singles=int(sub.kind.eq("single").sum()),
            with_attention=int(sub.attention_covered.sum()),
            attention_groups=int(sub.loc[sub.attention_covered, "group_id"].nunique()),
        )
        print(split, result["dynamic_log"], flush=True)
    frame.to_csv(out / "daily.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item())
    )
    print("verified", h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon", choices=[1, 2], type=int, required=True)
    run(p.parse_args().horizon)
