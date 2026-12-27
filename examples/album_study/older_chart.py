"""Post-hoc H4 sensitivity, exclusively newly announced contracts before UTC midnight."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import ONE, archive, first_usable, identity, match, rule_ok
from scipy.special import expit
from shortlist import shortlist
from study import PRE, ROOT, catalog

from astra.data import normalize_chart
from astra.launch import (
    LaunchHistory,
    add_launch_features,
    chart_for_matching,
    fit_models,
    fit_offsets,
    group_scores,
)
from astra.paper import fee_for_trade
from astra.prerelease import attach_outcomes, strict_catalog

H = 4
OUT = ROOT / "h4-releases"
MODES = ("dynamic_raw", "dynamic_log", "dynamic_flat")


def estimate():
    raw = normalize_chart(pd.read_csv("data/user-archive/mongo-us-complete.csv"))
    strict = strict_catalog(
        pd.read_csv(PRE / "weekly-releases.csv"), pd.read_csv(PRE / "source-timestamps.csv")
    )
    albums = shortlist(raw, strict, horizon=H)
    albums.to_csv(OUT / "shortlist.csv", index=False)
    tracks = pd.concat([pd.read_csv(ROOT / p) for p in ("tracks-2024.csv", "album-tracks.csv")])
    # Only use full lists available from the original archive, and only where
    # independently shortlisted using the four-day-old chart.
    keys = (
        albums[["target", "artist", "title"]]
        .assign(target=lambda a: a.target.dt.strftime("%Y-%m-%d"))
        .rename(columns={"target": "release_date", "artist": "album_artist", "title": "album"})
    )
    tracks = tracks.merge(keys, on=list(keys), validate="many_to_one")
    history = LaunchHistory(raw, pd.DataFrame(columns=["date", "artist_key", "views"]))
    training = history.training(H)
    cand = catalog(raw, H, albums, tracks, OUT)
    features = add_launch_features(cand, history, H, fit_models(training))
    label = attach_outcomes(features, chart_for_matching(raw))
    offsets, cal = fit_offsets(label, history.friday_rate(H))
    result = []
    for target, d in features[features.target.dt.year.eq(2025)].groupby("target"):
        scores = d[
            ["target", "origin", "candidate_id", "kind", "title", "artist", "known_at"]
        ].copy()
        for m in MODES:
            scale, w = group_scores(d, m)
            scores[m] = expit(scale + offsets[m]) * w
            if not 0 < scores[m].sum() < 1:
                raise ValueError("Invalid release mass")
        result.append(scores)
    forecast = pd.concat(result, ignore_index=True)
    forecast = forecast.merge(
        label[["target", "candidate_id", "winner"]],
        on=["target", "candidate_id"],
        validate="one_to_one",
    )
    forecast.to_csv(OUT / "released-forecasts.csv", index=False)
    return forecast, cal


def replay(forecast, fetch):
    evidence = pd.read_csv(
        "data/user-archive/verified-chart-timing.csv", parse_dates=["date"]
    ).set_index("date")
    markets = json.loads(Path("data/research/KXSPOTIFYD-historical.json").read_text())
    rows = []
    timings = []
    for target, g in forecast.groupby("target"):
        origin = target - pd.Timedelta(days=H)
        cutoff = target.tz_localize("UTC")
        known = g.known_at.max()
        if not g.origin.eq(origin).all() or known >= cutoff:
            raise ValueError("Invalid catalog origin")
        verified = (
            pd.Timestamp(evidence.loc[origin, "chart_available_at"])
            if origin in evidence.index
            else pd.NaT
        )
        start = max(verified, known).ceil("min") + ONE if pd.notna(verified) else pd.NaT
        timings.append(
            dict(
                target=target,
                origin=origin,
                verified=verified,
                known=known,
                start=start,
                eligible=bool(start < cutoff),
            )
        )
        candidates = [(r, identity(r)) for r in g.itertuples()]
        for m in markets:
            if m["event_ticker"] != "KXSPOTIFYD-" + target.strftime("%y%b%d").upper():
                continue
            matches = match(candidates, m)
            if not matches:
                continue
            row = dict(
                target=target,
                origin=origin,
                start=start,
                ticker=m["ticker"],
                title=m["yes_sub_title"],
                open_at=m["open_time"],
            )
            rows.append(row)
            if pd.isna(start) or start >= cutoff:
                row["status"] = "insufficient timing evidence"
                continue
            if len(matches) != 1 or not rule_ok(m, target):
                row["status"] = "ambiguous or incompatible"
                continue
            listed = max(pd.Timestamp(m["open_time"]), pd.Timestamp(m["created_time"]))
            end = min(cutoff, pd.Timestamp(m["close_time"]))
            first = max(start, listed.ceil("min") + ONE)
            if first >= end:
                row["status"] = "outside window"
                continue
            data = archive(m, OUT / "candles" / (m["ticker"] + ".json"), first - ONE, end, 1, fetch)
            if data is None:
                raise ValueError("Missing cache. Run with --fetch")
            result = first_usable(data, first, end)
            if not result:
                row["status"] = "no eligible closing ask"
                continue
            c = matches[0]
            ts, bid, ask = result
            if m["result"] not in {"yes", "no"} or c.winner != int(m["result"] == "yes"):
                raise ValueError("Settlement mismatch")
            row.update(
                status="matched", quote=ts, bid=bid, ask=ask, mid=(bid + ask) / 2, y=c.winner
            )
            fee = float(fee_for_trade(1, ask))
            for model in MODES:
                p = getattr(c, model)
                row[model] = p
                row[model + "_buy"] = bool(p - ask - fee >= 0.02 and ask + fee <= 1)
                row[model + "_net"] = c.winner - ask - fee if row[model + "_buy"] else 0
    pd.DataFrame(timings).to_csv(OUT / "timing.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "audit.csv", index=False)
    return df[df.status.eq("matched")]


def score(q):
    if q.empty:
        return {"quotes": 0}
    return dict(
        quotes=len(q),
        positive_bids=int(q.bid.gt(0).sum()),
        dates=q.target.nunique(),
        yes=int(q.y.sum()),
        midpoint_brier=float(np.mean((q.mid - q.y) ** 2)),
        models={
            m: dict(
                brier=float(np.mean((q[m] - q.y) ** 2)),
                buys=int(q[m + "_buy"].sum()),
                net=float(q[m + "_net"].sum()),
            )
            for m in MODES
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    f, cal = estimate()
    q = replay(f, args.fetch)
    result = {
        "note": "Post-hoc H4 forecast for new releases only. Skips missing chart timing. Same single-contract fee assumptions, indicative candle closes only.",
        "calibration": cal,
        "all": score(q),
        "positive_bid": score(q[q.bid.gt(0)]) if len(q) else {"quotes": 0},
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result, flush=True)
