"""One iteration of the frozen US daily paper monitor. Always read-only at the exchange."""

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from . import chart_feed, forward_prior, frozen
from . import paper_live as paper
from . import quote_feed as feed
from .data import normalize_chart
from .prerelease import chart_index, match_title, release_id, release_keys


def now():
    return datetime.now(UTC)


def write_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(state, tmp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def capture(state, chart, metadata):
    day = metadata["date"]
    if date.fromisoformat(day) >= paper.instant(metadata["captured_at"]).date():
        raise ValueError("Chart is not a completed UTC day")
    if len(chart) != 200 or not chart.date.eq(pd.Timestamp(day)).all():
        raise ValueError("Expected one full US chart")
    data = chart.sort_values("rank")[["track_name", "artist_names", "rank", "streams"]].to_dict(
        "records"
    )
    old = state["charts"].get(day)
    if old and old["rows"] != data:
        raise ValueError("Chart changed after first capture")
    if not old:
        state["charts"][day] = dict(metadata, rows=data)
    return day


def score_charts(state):
    for target, forecast in state["forecasts"].items():
        if target in state["scores"] or target not in state["charts"]:
            continue
        chart = state["charts"][target]
        if paper.instant(chart["captured_at"]) <= paper.instant(forecast["issued_at"]):
            raise ValueError("Invalid scoring chronology")
        first = chart["rows"][0]
        identity = normalize_chart(pd.DataFrame([dict(first, date=target)])).track_id.item()
        rows = forecast["candidates"]
        actual = [r for r in rows if r["candidate_id"] == identity]
        if not actual:
            rid = release_id(first["artist_names"], first["track_name"])
            actual = [r for r in rows if r["is_release"] and r["candidate_id"] == rid]
        named = actual[0]["candidate_id"] if len(actual) == 1 else None
        outcome = next(r["candidate_id"] for r in rows if r["is_other"]) if named is None else named
        results = {}
        for col in ("volume", "hybrid", "persistence", "dynamic_log"):
            pick = min(
                rows, key=lambda r: (-r[col], -r["is_leader"], r["is_other"], r["candidate_id"])
            )
            results[col] = dict(
                title=pick["title"],
                named_hit=pick["candidate_id"] == named,
                brier=sum((r[col] - int(r["candidate_id"] == outcome)) ** 2 for r in rows),
            )
        state["scores"][target] = dict(winner=first, models=results, matched=named is not None)


def forecast_day(state, target, folder):
    """Lock a single table before observing prices. No backdated decisions or release edits."""
    origin = date.fromisoformat(target) - timedelta(days=1)
    stamp = state["charts"][origin.isoformat()]["captured_at"]
    if paper.instant(stamp).date().isoformat() != target or target in state["charts"]:
        raise ValueError("Chart receipt is outside the H1 forecast window")
    prefix = pd.read_csv(folder / "history.csv.gz", parse_dates=["date"])
    new = normalize_chart(
        pd.DataFrame(
            [
                dict(r, date=day)
                for day, s in state["charts"].items()
                if day < target
                for r in s["rows"]
            ]
        )
    )
    raw = normalize_chart(pd.concat([prefix, new], ignore_index=True))
    if raw.date.max() != pd.Timestamp(origin):
        raise ValueError("Wrong chart horizon")
    releases = state["releases"].get(target, [])
    if any(paper.instant(r["captured_at"]).date() >= date.fromisoformat(target) for r in releases):
        raise ValueError("Backfilled announcements cannot be used")
    recent = raw[raw.date.ge(pd.Timestamp(origin) - pd.Timedelta(days=30))]
    index = chart_index(recent.drop_duplicates("track_id"))
    releases = [
        r
        for r in releases
        if not match_title(index, r["title"], set(release_keys(r["artist"], r["title"])))
    ]
    c = pd.DataFrame(releases) if releases else None
    prior = forward_prior.predict(raw, folder)
    f, _, _ = frozen.simulate(raw, c, prior, folder)
    cols = [
        "candidate_id",
        "title",
        "artist",
        "is_release",
        "is_other",
        "is_leader",
        "volume",
        "dynamic_log",
        "persistence",
        "hybrid",
    ]
    ids = f[cols].to_dict("records")
    n = int(raw.loc[raw.date.ge(pd.Timestamp(origin) - pd.Timedelta(days=30)), "date"].nunique())
    published = now()
    if published.date().isoformat() != target:
        raise ValueError("Forecast is too late")
    return dict(
        target=target,
        origin=origin.isoformat(),
        chart_at=stamp,
        issued_at=published.isoformat(),
        observed_days_of_31=n,
        releases=len(releases),
        candidates=ids,
    )


def observe(state, markets, check):
    target = check["target"]
    f = state["forecasts"].get(target)
    check["listed"] = len(markets)
    if not markets:
        return "no_open_target_contracts"
    if not f:
        return "waiting_for_origin_chart"
    candidates = {}
    for m in markets:
        try:
            c = paper.match(m, f)
            candidates[m["ticker"]] = c["candidate_id"]
        except (ValueError, KeyError, TypeError) as e:
            check["skips"].append([m["ticker"], str(e)])
    counts = Counter(candidates.values())
    params = feed.fees(feed.event_ticker(target))
    for m in sorted(markets, key=lambda x: x["ticker"]):
        ticker = m["ticker"]
        if ticker in state["decisions"] or ticker not in candidates:
            continue
        if counts[candidates[ticker]] > 1:
            check["skips"].append([ticker, "multiple_markets_for_track"])
            continue
        try:
            q = feed.book(ticker)
            action = paper.decide(state, m, f, q, params, now())
            check["actions"].append([ticker, action])
        except (ValueError, KeyError, feed.FeedError, ArithmeticError) as err:
            check["skips"].append([ticker, str(err)])
    return "checked"


def poll(state, folder):
    start = now()
    target = start.date().isoformat()
    check = dict(
        started_at=start.isoformat(),
        target=target,
        series=feed.SERIES,
        listed=None,
        actions=[],
        skips=[],
        errors=[],
    )
    paper.settle(state, start, check["errors"])
    try:
        chart, meta = chart_feed.fetch()
        check["observed_chart"] = capture(state, chart, meta)
        score_charts(state)
    except (OSError, ValueError, RuntimeError) as e:
        check["errors"].append(["chart", str(e)])
    try:
        from . import preview_feed

        records = preview_feed.fetch()
        incoming = {}
        for row in records:
            stamp = now()
            if row["target"] > stamp.date().isoformat():
                incoming.setdefault(row["target"], []).append(
                    dict(row, captured_at=stamp.isoformat())
                )
        for t, items in incoming.items():
            state["releases"].setdefault(t, items)
        check["preview_rows"] = len(records)
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        check["errors"].append(["preview", str(e)])
    yesterday = (start.date() - timedelta(days=1)).isoformat()
    if target not in state["forecasts"] and yesterday in state["charts"]:
        try:
            state["forecasts"][target] = forecast_day(state, target, folder)
        except (ValueError, RuntimeError, OSError, KeyError) as e:
            check["errors"].append(["forecast", str(e)])
    try:
        markets = feed.list_open()
        check["open_series"] = len(markets)
        same = [m for m in markets if m["event_ticker"] == feed.event_ticker(target)]
        check["status"] = observe(state, same, check)
    except (feed.FeedError, ValueError, KeyError) as e:
        check["errors"].append(["market", str(e)])
        check["status"] = "market_unavailable"
    check["finished_at"] = now().isoformat()
    check["forecast_ready"] = target in state["forecasts"]
    state["checks"].append(check)
    state["summary"] = paper.summary(state)
    return dict(check=check, summary=state["summary"])


def verify(folder):
    manifest = (folder / "manifest.json").read_bytes()
    files = json.loads(manifest)["sha256"]
    for name in (
        "history.csv.gz",
        "volume.ubj",
        "volume.json",
        "hazard.ubj",
        "challenger.ubj",
        "prior.json",
    ):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError(f"Artifact changed: {name}")
    return hashlib.sha256(manifest).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--frozen", type=Path, default=Path("data/forward/frozen"))
    p.add_argument(
        "--initialize", action="store_true", help="Create a new book once, refuse resets"
    )
    a = p.parse_args()
    fingerprint = verify(a.frozen)
    if a.initialize:
        if a.state.exists():
            raise ValueError("State already exists")
        state = dict(paper.new_state(), manifest=fingerprint)
    else:
        state = json.loads(a.state.read_text(encoding="utf-8"))
    if (
        state["policy"] != paper.POLICY
        or state["version"] != paper.VERSION
        or state["manifest"] != fingerprint
    ):
        raise ValueError("Policy or model changed")
    lock = a.state.with_name(a.state.name + ".lock")
    a.state.parent.mkdir(parents=True, exist_ok=True)
    lock.touch(exist_ok=False)
    try:
        if not a.initialize and state != json.loads(a.state.read_text(encoding="utf-8")):
            raise ValueError("State changed before lock")
        if a.initialize and a.state.exists():
            raise ValueError("Already initialized")
        result = poll(state, a.frozen)
        write_state(a.state, state)
        print(json.dumps(result, indent=2, allow_nan=False))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
