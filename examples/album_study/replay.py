"""Paper-only album comparison on archived US daily chart contracts.

Default is offline. --fetch may fill missing candle files using the public
historical endpoint. The later H2 window is a separate sensitivity analysis.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from astra.kalshi import _get, _ticker
from astra.paper import JOIN, run_paper_replay, validate_forecasts, validate_quotes
from astra.prerelease import artist_keys, norm, release_keys, title_key

ROOT = Path("data/album-study")
PRE = Path("data/prerelease")
ARCH = Path("data/user-archive")
ONE = pd.Timedelta(minutes=1)
DAY = pd.Timedelta(days=1)
WIW = "KXSPOTIFYD-25MAY16-WIW"


def song_key(title):
    return title_key(re.sub(r"\s*[(\[]\s*with\s+[^)\]]+[)\]]\s*$", "", str(title), flags=re.I))


def identity(row):
    if row.candidate_id.startswith("name:"):
        title, artist = json.loads(row.candidate_id[5:])
    else:
        title, artist = row.title, row.artist
    if pd.isna(title) or pd.isna(artist):
        return "", set(), ""
    return song_key(title), set(release_keys(artist, title)), norm(artist)


def match(candidates, market):
    title = song_key(market["yes_sub_title"])
    artists = set(artist_keys(market["subtitle"].removeprefix("::").strip()))
    # A bare lead credit can also appear on another track as a featured artist.
    # Prefer a unique complete credit and title. Do not break ties using the result.
    credit = norm(market["subtitle"].removeprefix("::").strip())
    exact = [r for r, (t, _, full) in candidates if t == title and full == credit]
    return exact or [r for r, (t, a, _) in candidates if t == title and a & artists]


def rule_ok(market, target):
    s = market["rules_primary"].casefold()
    date = re.search(r"chart dated ([a-z]+ \d{1,2}, \d{4})", s)
    return bool(
        "#1 on the daily top songs usa chart" in s
        and date
        and pd.Timestamp(date.group(1)) == target
        and market["market_type"] == "binary"
    )


def window(target, chart_at, known, h, late=False):
    """Return time of first admissible close, exclusive cutoff and minutes per bar."""
    midnight = target.tz_localize("UTC")
    if h == 1:
        return chart_at.ceil("h"), midnight + DAY, 60
    start = max(chart_at, known).ceil("min") + ONE
    if late:
        # First full minute in the new interval, independently of strict H2.
        return max(start, midnight + ONE), midnight + pd.Timedelta(hours=4), 1
    return start, midnight, 1


def candles(data, start, end):
    """Do not infer a usable ask from a bid, last trade, settlement or empty book."""
    for c in sorted(data["candlesticks"], key=lambda row: row["end_period_ts"]):
        at = pd.Timestamp(c["end_period_ts"], unit="s", tz="UTC")
        if not start <= at < end:
            continue
        b = c.get("yes_bid", {}).get("close")
        a = c.get("yes_ask", {}).get("close")
        if b is None or a is None:
            continue
        yield at, float(b), float(a)


def first_usable(data, start, end):
    return next(((t, b, a) for t, b, a in candles(data, start, end) if 0 <= b < a < 1), None)


def archive(market, path, begin, end, period, fetch):
    ticker = _ticker(market["ticker"])
    if not path.exists():
        if not fetch:
            return None
        params = {
            "start_ts": int(begin.timestamp()),
            "end_ts": int(end.timestamp()) - 1,
            "period_interval": period,
        }
        data = _get(f"/historical/markets/{ticker}/candlesticks", params)
        if data["ticker"] != ticker:
            raise ValueError("Returned ticker differs")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps({"market": market, "params": params, "data": data}))
    obj = json.loads(path.read_text())
    if obj["data"]["ticker"] != ticker or obj["market"]["ticker"] != ticker:
        raise ValueError(f"Wrong archived ticker for {ticker}")
    if "params" in obj:
        p = obj["params"]
        if (
            p["period_interval"] != period
            or p["start_ts"] > int(begin.timestamp())
            or p["end_ts"] < int(end.timestamp()) - 1
        ):
            raise ValueError(f"Wrong archived period or window for {ticker}")
    return obj["data"]


def find_file(out, h, late, ticker, start, period):
    if late:
        return out / "candles" / f"{ticker}.json"
    ts = int(start.timestamp())
    files = [
        PRE / f"h{h}-market" / "candles" / f"{ticker}-{ts}-{period}.json",
        ARCH / "verified-market-candles" / f"{ticker}-{ts}.json",
    ]
    return next((p for p in files if p.exists()), out / "candles" / files[0].name)


def quote(m, candidate, chart, result, origin, target):
    at, bid, ask = result
    if m["result"] not in ("yes", "no") or int(m["result"] == "yes") != int(candidate.y):
        raise ValueError(f"Settlement disagrees with chart for {m['ticker']}")
    return dict(
        ticker=m["ticker"],
        candidate_id=candidate.candidate_id,
        origin=origin,
        target_start=target,
        target_end=target,
        contract_start=target,
        contract_end=target,
        scope="track_next_day",
        chart_market="spotify-us-daily",
        data_kind="observed",
        quote_at=at,
        chart_available_at=chart,
        market_open_at=m["open_time"],
        market_close_at=m["close_time"],
        outcome_known_at=target.tz_localize("UTC") + DAY,
        settled_at=m["settlement_ts"],
        mapping_verified=True,
        prior_condition_clear=True,
        quote_source="candle_close",
        yes_bid=bid,
        yes_ask=ask,
        ask_size=None,
        fee_multiplier=1,
        fee_quantum=0.01,
        settlement_yes=int(m["result"] == "yes"),
    )


def inputs(h):
    frame = pd.read_csv(
        ROOT / f"h{h}" / "forecasts.csv.gz", parse_dates=["target", "origin"], low_memory=False
    )
    frame["known_at"] = pd.to_datetime(frame.known_at, format="mixed", utc=True, errors="raise")
    if not frame.target.eq(frame.origin + h * DAY).all():
        raise ValueError("Forecast horizon mismatch")
    releases = frame[frame.is_release.eq(1)]
    if (
        releases.known_at.isna().any()
        or not releases.known_at.lt(releases.target.dt.tz_localize("UTC")).all()
    ):
        raise ValueError("Release evidence missing or late")
    grouped = frame.groupby(["target", "candidate_id"])
    if (
        not grouped.model.nunique().eq(frame.model.nunique()).all()
        or (grouped[["y", "is_release", "known_at"]].nunique(dropna=False) > 1).any().any()
    ):
        raise ValueError("Variants need identical candidates, availability and labels")
    f = frame[["model", "origin", "target", "candidate_id", "y", "probability"]].rename(
        columns={"target": "target_end", "y": "observed_yes"}
    )
    f["target_start"] = f.target_end
    f["scope"] = "track_next_day"
    f["chart_market"] = "spotify-us-daily"
    f["data_kind"] = "observed"
    return frame[frame.model.eq(frame.model.iloc[0])], validate_forecasts(f)


def collect(h, late, selected, out, fetch):
    old = pd.read_csv(PRE / f"h{h}-market" / "quotes.csv").set_index("ticker")
    frozen = set() if late else set(old.index)
    timing = pd.read_csv(ARCH / "verified-chart-timing.csv", parse_dates=["date"]).set_index("date")
    markets = json.loads(Path("data/research/KXSPOTIFYD-historical.json").read_text())
    targets = set(selected.loc[selected.is_release.eq(1), "target"])
    if h == 1:
        targets.update(pd.to_datetime(pd.read_csv(ARCH / "test-eligible-market-pairs.csv").target))
    quotes, audit, dates = [], [], []
    for target in sorted(targets):
        origin = target - h * DAY
        chart = (
            pd.Timestamp(timing.loc[origin, "chart_available_at"])
            if origin in timing.index
            else None
        )
        day = selected[selected.target.eq(target) & selected.is_other.eq(0)]
        releases = day[day.is_release.eq(1)]
        known = releases.known_at.max()
        candidates = [(r, identity(r)) for r in day.itertuples()]
        event = "KXSPOTIFYD-" + target.strftime("%y%b%d").upper()
        listed = [m for m in markets if m["event_ticker"] == event]
        if chart is not None:
            start, end, period = window(target, chart, known, h, late)
        else:
            start = end = period = None
        dates.append(
            dict(
                target=target,
                origin=origin,
                chart_available=chart,
                known_at=known,
                start=start,
                end=end,
                listings=len(listed),
                eligible=bool(chart is not None and start < end),
            )
        )
        for m in listed:
            ticker = m["ticker"]
            matches = match(candidates, m)
            row = dict(
                target=target,
                ticker=ticker,
                title=m["yes_sub_title"],
                artist=m["subtitle"],
                chart_at=chart,
                catalog_at=known,
                start=start,
                end=end,
                open_at=m["open_time"],
                created_at=m["created_time"],
                frozen=ticker in frozen,
                matches=len(matches),
                candidate_id=matches[0].candidate_id if len(matches) == 1 else "",
            )
            audit.append(row)
            if chart is None or start >= end:
                row["status"] = "missing or late chart evidence"
                continue
            opened = max(pd.Timestamp(m["open_time"]), pd.Timestamp(m["created_time"]))
            stop = min(end, pd.Timestamp(m["close_time"]))
            first = max(start, opened.ceil("min") + ONE) if late else start
            if opened > first or first >= stop:
                row["status"] = "market unavailable at decision"
                continue
            if not rule_ok(m, target):
                row["status"] = "incompatible contract"
                continue
            if len(matches) != 1:
                row["status"] = "unmatched or ambiguous identity"
                continue
            c = matches[0]
            if not late and ticker not in frozen and not c.is_release:
                row["status"] = "outside original chart benchmark"
                continue
            if pd.notna(known) and known > first:
                raise ValueError("Late catalog")
            path = find_file(out, h, late, ticker, start, period)
            begin = target.tz_localize("UTC") if late else start - pd.Timedelta(minutes=period)
            data = archive(m, path, begin, stop, period, fetch)
            row["file"] = str(path)
            if data is None:
                row["status"] = "no cached candles"
                continue
            result = first_usable(data, first, stop)
            row["recorded_closes"] = len(list(candles(data, first, stop)))
            if result is None:
                row["status"] = "no eligible YES ask and spread"
                continue
            q = quote(m, c, chart, result, origin, target)
            if ticker in frozen:
                prior = old.loc[ticker]
                if not (
                    prior.candidate_id == c.candidate_id
                    and pd.Timestamp(prior.quote_at) == q["quote_at"]
                    and prior.yes_bid == q["yes_bid"]
                    and prior.yes_ask == q["yes_ask"]
                    and pd.Timestamp(prior.chart_available_at) == chart
                ):
                    raise ValueError(f"Frozen candle failed independent replication for {ticker}")
            quotes.append(q)
            row.update(status="matched", bid=q["yes_bid"], ask=q["yes_ask"], quote_at=q["quote_at"])
    pd.DataFrame(audit).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(dates).to_csv(out / "timing.csv", index=False)
    missing = frozen - {q["ticker"] for q in quotes}
    if missing:
        raise ValueError(f"Unreplicated benchmark rows: {sorted(missing)}")
    return pd.DataFrame(quotes), len(frozen)


def compare(f, quotes, h, out):
    if quotes.empty:
        return {"contracts": 0, "dates": 0}
    # Restrict to complete forecast distributions on eligible dates for all variants.
    f = f[f.target_end.isin(quotes.target_end)]
    q = validate_quotes(quotes, allow_indicative=True, forecast_horizon=h)
    joined = q.merge(f, on=JOIN, validate="one_to_many")
    if (
        len(joined) != len(q) * f.model.nunique()
        or not joined.observed_yes.eq(joined.settlement_yes).all()
    ):
        raise ValueError("Incomplete or inconsistent model support")
    joined["mid"] = (joined.yes_bid + joined.yes_ask) / 2
    joined["brier"] = (joined.probability - joined.settlement_yes) ** 2
    joined["market_brier"] = (joined.mid - joined.settlement_yes) ** 2
    joined["ask_size"] = np.nan
    joined.to_csv(out / "matched.csv", index=False)
    quotes.to_csv(out / "quotes.csv", index=False)
    ledger, replay = run_paper_replay(f, quotes, allow_indicative=True, forecast_horizon=h)
    ledger.to_csv(out / "ledger.csv", index=False)
    metrics = {
        name: dict(
            brier=float(x.brier.mean()), date_brier=float(x.groupby("origin").brier.mean().mean())
        )
        for name, x in joined.groupby("model")
    }
    first = joined.drop_duplicates("ticker")
    return dict(
        contracts=len(q),
        dates=q.target_end.nunique(),
        yes=int(q.settlement_yes.sum()),
        zero_bids=int(q.yes_bid.eq(0).sum()),
        market_mid_brier=float(first.market_brier.mean()),
        market_date_brier=float(first.groupby("origin").market_brier.mean().mean()),
        metrics=metrics,
        paper_replay=replay,
    )


def case_audit(out, fetch):
    # Diagnostic only. This post-hoc case is never pooled into the earlier decision sets.
    midnight = pd.Timestamp("2025-05-16", tz="UTC")
    cutoff = midnight + pd.Timedelta(hours=4)
    m = next(
        m
        for m in json.loads(Path("data/research/KXSPOTIFYD-historical.json").read_text())
        if m["ticker"] == WIW
    )
    rows = []
    for suffix, start, stop in [("", midnight, cutoff), ("-after-cutoff", cutoff, midnight + DAY)]:
        path = out / "candles" / f"{WIW}{suffix}.json"
        data = archive(m, path, start, stop, 1, fetch)
        if data is None:
            continue
        for at, bid, ask in candles(data, max(start, pd.Timestamp(m["open_time"])), stop):
            rows.append(
                dict(
                    ticker=WIW,
                    opened=m["open_time"],
                    quote_at=at,
                    bid=bid,
                    ask=ask,
                    within_sensitivity=at < cutoff,
                    usable=0 <= bid < ask < 1,
                )
            )
            if 0 <= bid < ask < 1:
                break
        if rows and rows[-1]["usable"]:
            break
    pd.DataFrame(rows).to_csv(out / "wiw-diagnostic.csv", index=False)


def run(h, late=False, fetch=False):
    out = ROOT / ("h2-late" if late else f"h{h}-market")
    out.mkdir(parents=True, exist_ok=True)
    selected, f = inputs(h)
    quotes, n = collect(h, late, selected, out, fetch)
    summary = {
        "horizon": h,
        "window": "00:00 to 04:00 UTC sensitivity"
        if late
        else "frozen plus eligible newly named releases",
        "frozen_contracts": n,
        "additional_contracts": len(quotes) - n,
        "warning": "Paper-only first eligible candle closes. Unknown depth. Fee assumptions. Zero bids in the full benchmark can distort midpoints. The sensitivity excludes them without shifting entry times.",
    }
    summary.update(compare(f, quotes, h, out))
    positive = out / "positive-bid"
    positive.mkdir(exist_ok=True)
    if not quotes.empty:
        summary["positive_bid"] = compare(f, quotes[quotes.yes_bid.gt(0)], h, positive)
    if late:
        case_audit(out, fetch)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(out, summary["contracts"], "contracts", summary["dates"], "dates", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--horizon", type=int, choices=[1, 2], required=True)
    cli.add_argument(
        "--fetch", action="store_true", help="Fill missing historical candle files, read only"
    )
    args = cli.parse_args()
    run(args.horizon, fetch=args.fetch)
    if args.horizon == 2:
        run(2, late=True, fetch=args.fetch)
