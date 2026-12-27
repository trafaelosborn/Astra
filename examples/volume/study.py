"""Fit the stream forecasts, simulate competition, and score a frozen benchmark.

Run from repository root as python -m examples.volume.study with src on PYTHONPATH.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from astra import debut, race, retention
from astra.data import normalize_chart
from astra.launch import allocate
from examples.album_study.study import FORECAST, ROOT, split_base
from examples.volume.evaluate import chart_days, chart_summary

DEST = Path("data/volume")
DATES = ["origin", "target"]
LABELS = ["winner", "matched_id", "matched_rank", "top20", "ambiguous"]
OLD = Path("data/competition/music-2017-21")
OLD_DATES = ("2019-12-31", "2020-06-30", "2020-12-31", "2021-12-31")


def save(obj, path):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def prior(base, day, offsets):
    """Apply the dated catalog to the frozen control using the earlier album allocation."""
    old, new = allocate(day.drop(columns=LABELS), base.drop(columns="y"), "dynamic_log", offsets)
    eligible = base.loc[base.is_other.eq(1), "y"].item() == 1 and day.winner.sum() == 1
    b = base[FORECAST].copy()
    c = day.assign(
        is_release=1, is_leader=0, is_other=0, y=day.winner.astype(int) if eligible else 0
    )
    if eligible:
        b.loc[b.is_other.eq(1), "y"] = 0
    return pd.concat([b, c[FORECAST]], ignore_index=True).assign(probability=np.r_[old, new])


def control(h, split, historical):
    if not historical:
        return split_base(h, split)
    frame = pd.read_csv(OLD / f"{split}-release-adjusted-probabilities.csv.gz", parse_dates=DATES)
    return frame.rename(columns={"track_id": "candidate_id"}).assign(
        is_release=0, title="", artist="", known_at=pd.NaT
    )


def inputs(raw, h, out, historical, cached):
    if not cached:
        retention.run(raw, h, out, *([OLD_DATES] if historical else []))
    existing = pd.read_csv(out / "existing.csv.gz", parse_dates=DATES)
    if historical:
        return (
            existing,
            pd.DataFrame(columns=["target", "candidate_id"]),
            pd.DataFrame(columns=["target"]),
            {},
            None,
            {},
        )
    folder = ROOT / f"h{h}"
    c = pd.read_csv(folder / "candidates.csv.gz", parse_dates=DATES)
    c["known_at"] = pd.to_datetime(c.known_at, format="mixed", utc=True)
    offsets = json.loads((folder / "summary.json").read_text())["calibration"]["offsets"]
    if cached:
        groups = pd.read_csv(out / "release-inputs.csv.gz", parse_dates=DATES)
        err = pd.read_csv(out / "peak-residuals.csv")
        errors = {m: err[m].to_numpy() for m in debut.MODES}
        spread = json.loads((out / "debut-fit.json").read_text())["within_album_log_sigma"]
    else:
        groups, errors, spread, report = debut.fit(raw, c, h, out)
        save(report, out / "debut-fit.json")
    return existing, c, groups, errors, spread, offsets


def run(cohort, cached=False):
    h = 2 if cohort == "h2" else 1
    historical = cohort == "historical"
    dest = DEST / cohort
    dest.mkdir(parents=True, exist_ok=True)
    path = (
        "data/research/us-2017-2021-top100.csv"
        if historical
        else "data/user-archive/mongo-us-complete.csv"
    )
    raw = normalize_chart(pd.read_csv(path))
    existing, c, groups, errors, spread, offsets = inputs(raw, h, dest, historical, cached)
    songs = dict(iter(existing.groupby("target")))
    days = dict(iter(c.groupby("target")))
    launches = dict(iter(groups.groupby("target")))
    test = control(h, "test", historical)
    cutoff = test.origin.min()
    report = dict(
        cohort=cohort, draws=race.DRAWS, seed=race.SEED, selection_through=str(cutoff.date())
    )
    weight = None
    for split, table in (("val", control(h, "val", historical)), ("test", test)):
        tracks, peaks, losses, outputs = [], [], [], []
        for target, base in table.groupby("target"):
            if split == "val" and target > cutoff:
                continue
            day = days.get(target, c.iloc[:0])
            g = launches.get(target, groups.iloc[:0])
            b = base[FORECAST + ["probability"]].copy() if historical else prior(base, day, offsets)
            view = day if historical else day.drop(columns=LABELS)
            f, tr, gr = race.simulate(b.drop(columns="y"), songs[target], view, g, errors, spread)
            tracks.extend(tr)
            peaks.extend(gr)
            if historical:
                f = {m: f[m] for m in ("dynamic_log", "persistence", "volume")}
            if split == "val":
                losses.append(race.blend_loss(b.y.to_numpy(), f))
            else:
                f["hybrid"] = weight * f["volume"] + (1 - weight) * f["dynamic_log"]
                outputs.extend(b.assign(model=m, probability=p) for m, p in f.items())
        if split == "val":
            loss = np.mean(losses, axis=0)
            weight = race.GRID[np.argmin(loss)]
            report.update(
                val_days=len(losses),
                validation_brier=dict(zip(race.GRID, loss)),
                volume_weight=weight,
            )
            print(cohort, report, flush=True)
        else:
            forecasts = pd.concat(outputs, ignore_index=True)
            forecasts.to_csv(
                dest / "forecasts.csv.gz",
                index=False,
                compression={"method": "gzip", "compresslevel": 3},
            )
            daily = chart_days(forecasts)
            for label, excluded in (
                ("chart", []),
                ("without_both_wallen", ["2025-04-18", "2025-05-16"]),
            ):
                if historical and excluded:
                    continue
                frame = daily[~daily.target.isin(pd.to_datetime(excluded))]
                report[label] = {m: chart_summary(sub) for m, sub in frame.groupby("model")}
            if historical:
                daily.to_csv(dest / "daily.csv", index=False)
            print(cohort, {m: r["named_correct"] for m, r in report["chart"].items()}, flush=True)
        if not historical:
            pd.DataFrame(tracks).to_csv(dest / f"{split}-tracks.csv.gz", index=False)
            pd.DataFrame(peaks).to_csv(dest / f"{split}-groups.csv.gz", index=False)
    save(report, dest / "race-summary.json")
    if not historical:
        diagnostics(cohort)


def diagnostics(cohort):
    from examples.volume.diagnostics import score

    raw = normalize_chart(pd.read_csv("data/user-archive/mongo-us-complete.csv"))
    c = pd.read_csv(ROOT / cohort / "candidates.csv.gz", parse_dates=DATES)
    c["known_at"] = pd.to_datetime(c.known_at, format="mixed", utc=True)
    dest = DEST / cohort
    stats = {}
    for split in ("val", "test"):
        tracks, peaks = [
            pd.read_csv(dest / f"{split}-{name}.csv.gz", parse_dates=["target"])
            for name in ("tracks", "groups")
        ]
        tr, gr, stats[split] = score(raw, c, tracks, peaks)
        tr.to_csv(dest / f"{split}-observed-tracks.csv.gz", index=False)
        gr.to_csv(dest / f"{split}-observed-groups.csv.gz", index=False)
    save(stats, dest / "debut-summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=["h1", "h2", "historical"], required=True)
    p.add_argument("--cached", action="store_true", help="Use previously fitted stream estimates")
    args = p.parse_args()
    run(args.cohort, args.cached)
