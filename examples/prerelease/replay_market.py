"""Historical quote collection and paper-only release-catalog comparison."""

import argparse
import concurrent.futures
import json
from pathlib import Path

import pandas as pd

from astra.kalshi import _get
from astra.paper import run_paper_replay
from astra.prerelease import artist_keys, release_keys, title_key

ROOT = Path("data/prerelease")
ARCHIVE = Path("data/user-archive")
JOIN = [
    "scope",
    "chart_market",
    "data_kind",
    "origin",
    "target_start",
    "target_end",
    "candidate_id",
]


def format_forecast(df, model):
    f = (
        df[["origin", "target", "candidate_id", "y", "probability"]]
        .rename(columns={"target": "target_end", "y": "observed_yes"})
        .copy()
    )
    f["target_start"] = f.target_end
    f["scope"] = "track_next_day"
    f["chart_market"] = "spotify-us-daily"
    f["data_kind"] = "observed"
    f["model"] = model
    return f


def load_forecasts(horizon):
    d = ROOT / f"h{horizon}"
    report = json.loads((d / "summary.json").read_text())
    m = report["selected"]
    selected = pd.read_csv(
        d / f"{m}-probabilities.csv.gz", parse_dates=["origin", "target", "known_at"]
    )
    uniform = pd.read_csv(
        d / "uniform-probabilities.csv.gz", parse_dates=["origin", "target", "known_at"]
    )
    selected["known_at"] = pd.to_datetime(selected.known_at, utc=True, errors="coerce")
    uniform["known_at"] = pd.to_datetime(uniform.known_at, utc=True, errors="coerce")
    return selected, uniform, m


def quote_tasks(horizon, selected, chart, markets):
    # The set of eligible dates is fixed by independent chart availability, not outcome.
    pairs = pd.read_csv(ARCHIVE / "test-eligible-market-pairs.csv") if horizon == 1 else None
    timing = pd.read_csv(ARCHIVE / "verified-chart-timing.csv")
    timing["date"] = pd.to_datetime(timing.date)
    tasks = []
    audit = []
    strict = selected[selected.is_release.eq(1)]
    dates = set(strict.target)
    if horizon == 1:
        for r in pairs.itertuples():
            target = pd.Timestamp(r.target)
            if target not in dates:
                continue
            origin = pd.Timestamp(r.origin)
            decision = pd.Timestamp(r.quote_at)
            release_day = strict[strict.target.eq(target)]
            for z in markets[markets.target.eq(target)].to_dict("records"):
                choices = release_day[
                    release_day.title.map(title_key).eq(title_key(z["yes_sub_title"]))
                ]
                credit = str(z.get("subtitle", "")).removeprefix("::").strip()
                choices = choices[
                    choices.apply(
                        lambda x: bool(
                            set(artist_keys(credit)) & set(release_keys(x.artist, x.title))
                        ),
                        axis=1,
                    )
                ]
                if len(choices) != 1:
                    continue
                c = choices.iloc[0]
                if c.known_at > decision:
                    continue
                tasks.append(
                    (z, c.to_dict(), r.available, decision, pd.Timestamp(r.quote_cutoff), 60)
                )
    else:
        for target in sorted(dates):
            origin = target - pd.Timedelta(days=2)
            d = timing[timing.date.eq(origin)]
            if d.empty:
                continue
            chart_at = pd.Timestamp(d.chart_available_at.min())
            release_day = strict[strict.target.eq(target)]
            if release_day.empty:
                continue
            known = release_day.known_at.max()
            midnight = pd.Timestamp(target, tz="UTC")
            decision = max(chart_at, known).ceil("min") + pd.Timedelta(minutes=1)
            if decision >= midnight:
                continue
            f = selected[selected.target.eq(target) & selected.is_other.eq(0)].copy()
            # Only metadata observed at origin, not target chart.
            ids = (
                chart[chart.date.le(origin)]
                .sort_values("date")
                .drop_duplicates("track_id", keep="last")
            )
            meta = ids.set_index("track_id")[["track_name", "artist_names"]]
            for z in markets[markets.target.eq(target)].to_dict("records"):
                credit = str(z.get("subtitle", "")).removeprefix("::").strip()
                keys = set(artist_keys(credit))
                n = title_key(z["yes_sub_title"])
                matches = []
                for c in f.to_dict("records"):
                    if c["is_release"]:
                        t, a = c["title"], c["artist"]
                    elif c["candidate_id"] in meta.index:
                        item = meta.loc[c["candidate_id"]]
                        t, a = item.track_name, item.artist_names
                    else:
                        continue
                    if title_key(t) == n and keys.intersection(release_keys(a, t)):
                        matches.append(c)
                if len(matches) == 1:
                    tasks.append((z, matches[0], chart_at.isoformat(), decision, midnight, 1))
            audit.append(
                {
                    "target": str(target.date()),
                    "origin": str(origin.date()),
                    "chart_available": chart_at.isoformat(),
                    "catalog_known": known.isoformat(),
                    "decision": decision.isoformat(),
                    "before_midnight": True,
                }
            )
    return tasks, audit


def retrieve(task, directory):
    market, c, chart_at, start, end, period = task
    ticker = market["ticker"]
    rec = {
        "ticker": ticker,
        "target": str(pd.Timestamp(c["target"]).date()),
        "title": market["yes_sub_title"],
        "candidate_id": c["candidate_id"],
        "is_release": int(c["is_release"]),
        "start": start.isoformat(),
    }
    open_at = pd.Timestamp(market["open_time"])
    close_at = pd.Timestamp(market["close_time"])
    created = pd.Timestamp(market["created_time"])
    if not (created <= start and open_at <= start < close_at):
        rec["status"] = "not listed/open at decision"
        return rec, None
    # Only exact daily #1 rule and a settled binary outcome. Realized settlement is not a selection feature.
    rule = market["rules_primary"].casefold()
    if "#1" not in rule or "daily top songs usa chart" not in rule or "chart dated" not in rule:
        rec["status"] = "rule mismatch"
        return rec, None
    end = min(end, close_at)
    ts = int(start.timestamp())
    end_ts = int(end.timestamp()) - 1
    path = directory / f"{ticker}-{ts}-{period}.json"
    try:
        if path.exists():
            data = json.loads(path.read_text())["data"]
        else:
            data = _get(
                f"/historical/markets/{ticker}/candlesticks",
                {"start_ts": ts - period * 60, "end_ts": end_ts, "period_interval": period},
            )
            path.write_text(
                json.dumps({"market": market, "decision": rec, "data": data}, default=str)
            )
        if data.get("ticker") != ticker:
            raise ValueError("ticker mismatch")
        candles = [
            v
            for v in data["candlesticks"]
            if ts <= v["end_period_ts"] <= end_ts
            and v.get("yes_bid", {}).get("close") is not None
            and v.get("yes_ask", {}).get("close") is not None
            and 0 <= float(v["yes_bid"]["close"]) <= float(v["yes_ask"]["close"]) < 1
            and float(v["yes_ask"]["close"]) > 0
        ]
        if not candles:
            rec["status"] = "no eligible two-sided closing quote"
            return rec, None
        quote = min(candles, key=lambda v: v["end_period_ts"])
        at = pd.Timestamp(quote["end_period_ts"], unit="s", tz="UTC")
        final = market["result"]
        if final not in ("yes", "no"):
            rec["status"] = "not binary settled"
            return rec, None
        y = int(final == "yes")
        if y != int(c["y"]):
            rec["status"] = "settlement mismatch"
            return rec, None
        target = pd.Timestamp(c["target"]).date().isoformat()
        origin = pd.Timestamp(c["origin"]).date().isoformat()
        b = float(quote["yes_bid"]["close"])
        a = float(quote["yes_ask"]["close"])
        cutoff = pd.Timestamp(target, tz="UTC") + pd.Timedelta(days=1)
        settled = pd.Timestamp(market["settlement_ts"])
        if settled < max(cutoff, close_at):
            rec["status"] = "settlement timing mismatch"
            return rec, None
        rec.update(
            status="matched indicative quote",
            bid=b,
            ask=a,
            quote_at=at.isoformat(),
            settlement_yes=y,
        )
        q = {
            "ticker": ticker,
            "candidate_id": c["candidate_id"],
            "origin": origin,
            "target_start": target,
            "target_end": target,
            "scope": "track_next_day",
            "chart_market": "spotify-us-daily",
            "data_kind": "observed",
            "quote_at": at.isoformat(),
            "chart_available_at": chart_at,
            "market_open_at": open_at.isoformat(),
            "market_close_at": close_at.isoformat(),
            "outcome_known_at": cutoff.isoformat(),
            "settled_at": settled.isoformat(),
            "contract_start": target,
            "contract_end": target,
            "mapping_verified": True,
            "prior_condition_clear": True,
            "quote_source": "candle_close",
            "yes_bid": b,
            "yes_ask": a,
            "ask_size": None,
            "fee_multiplier": 1,
            "fee_quantum": 0.01,
            "settlement_yes": y,
        }
        return rec, q
    except Exception as e:
        rec["status"] = f"{type(e).__name__}: {str(e)[:200]}"
        return rec, None


def main(horizon):
    out = ROOT / f"h{horizon}-market"
    out.mkdir(exist_ok=True)
    directory = out / "candles"
    directory.mkdir(exist_ok=True)
    selected, uniform, method = load_forecasts(horizon)
    chart = pd.read_csv(ARCHIVE / "mongo-us-complete.csv", parse_dates=["date"])
    markets = pd.DataFrame(json.loads(Path("data/research/KXSPOTIFYD-historical.json").read_text()))
    markets["target"] = pd.to_datetime(
        markets.event_ticker.str.split("-").str[1], format="%y%b%d", errors="coerce"
    )
    tasks, timing = quote_tasks(horizon, selected, chart, markets)
    print("horizon", horizon, "new quote tasks", len(tasks), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda x: retrieve(x, directory), tasks))
    audit = pd.DataFrame([a for a, q in results])
    audit.to_csv(out / "mapping-audit.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "advance-timing.csv", index=False)
    q = pd.DataFrame([q for a, q in results if q is not None])
    n_new = len(q)
    if horizon == 1:
        old = pd.read_csv(ARCHIVE / "verified-market-quotes.csv")
        q = pd.concat([old, q], ignore_index=True) if n_new else old
    if q.empty:
        (out / "summary.json").write_text(json.dumps({"tasks": len(tasks), "matches": 0}, indent=2))
        return
    q.to_csv(out / "quotes.csv", index=False)
    fs = [
        format_forecast(selected, "prerelease:" + method),
        format_forecast(uniform, "prerelease:uniform"),
    ]
    # No-intelligence baseline keeps the identical label universe and puts named release mass back into OTHER.
    baseline = selected.copy()
    rel = baseline.is_release.eq(1)
    mass = baseline[rel].groupby("origin").probability.sum()
    oi = baseline.is_other.eq(1)
    baseline.loc[oi, "probability"] += baseline.loc[oi, "origin"].map(mass).fillna(0)
    baseline.loc[rel, "probability"] = 0
    fs.append(format_forecast(baseline, "no_release_information"))
    f = pd.concat(fs, ignore_index=True)
    q["origin"] = pd.to_datetime(q.origin)
    q["target_start"] = pd.to_datetime(q.target_start)
    q["target_end"] = pd.to_datetime(q.target_end)
    joined = q.merge(f, on=JOIN, validate="one_to_many")
    assert len(joined) == len(q) * len(fs) and joined.settlement_yes.eq(joined.observed_yes).all()
    joined["mid"] = (joined.yes_bid + joined.yes_ask) / 2
    joined["brier"] = (joined.probability - joined.settlement_yes) ** 2
    joined["market_brier"] = (joined.mid - joined.settlement_yes) ** 2
    joined.to_csv(out / "matched.csv", index=False)
    # Paper validator is horizon-aware but still requires exact daily settlement window and availability.
    ledger, replay = run_paper_replay(f, q, allow_indicative=True, forecast_horizon=horizon)
    ledger.to_csv(out / "ledger.csv", index=False)
    metrics = {
        m: {
            "brier": float(d.brier.mean()),
            "date_brier": float(d.groupby("origin").brier.mean().mean()),
        }
        for m, d in joined.groupby("model")
    }
    unique = joined[joined.model.eq(fs[0].model.iloc[0])]
    report = {
        "horizon": horizon,
        "tasks": len(tasks),
        "new_matches": n_new,
        "matched_contracts": len(q),
        "dates": int(q.target_end.nunique()),
        "yes": int(q.settlement_yes.sum()),
        "market_mid_brier": float(unique.market_brier.mean()),
        "market_date_brier": float(unique.groupby("origin").market_brier.mean().mean()),
        "metrics": metrics,
        "paper_replay": replay,
        "warning": "Retrospective, indicative candles without depth; fees assumed; no orders.",
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon", type=int, choices=[1, 2], required=True)
    main(p.parse_args().horizon)
