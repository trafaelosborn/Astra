"""Paired chart accuracy and offline YES replay against the archived album benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from astra.paper import JOIN, run_paper_replay, validate_forecasts, validate_quotes
from astra.probability import OTHER

PRIOR = "dynamic_log"
PERSIST = "persistence"
FROZEN = Path("data/album-study")
ROOT = Path("data/volume")
SEED = 8720
DRAWS = 10000
KEYS = ["origin", "target", "candidate_id"]
FLAGS = ["is_release", "is_other", "is_leader", "y"]
DAY = pd.Timedelta(days=1)


def utc(series):
    if not series.dropna().astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        raise ValueError("Explicit timezone required")
    return pd.to_datetime(series, format="mixed", utc=True, errors="raise")


def check_inputs(f, previous, h):
    """Verify equal dates, candidates, labels, chronology and unchanged prior probabilities."""
    if not {PRIOR, PERSIST}.issubset(set(f.model)):
        raise ValueError("Missing paired controls")
    if f[KEYS + ["model"]].isna().any().any() or f.duplicated(KEYS + ["model"]).any():
        raise ValueError("Missing or duplicate identity")
    if not f.target.eq(f.origin + h * DAY).all() or not f[FLAGS].isin([0, 1]).all().all():
        raise ValueError("Invalid horizon or flags")
    if not (f.candidate_id.eq(OTHER) == f.is_other.eq(1)).all():
        raise ValueError("Inconsistent OTHER")
    if not f.probability.between(0, 1).all():
        raise ValueError("Invalid probability")
    if (
        not f.loc[f.model.eq(PERSIST), "probability"]
        .eq(f.loc[f.model.eq(PERSIST), "is_leader"])
        .all()
    ):
        raise ValueError("Expected deterministic incumbent persistence")
    for data in (f, previous):
        data["known_at"] = utc(data.known_at)
    releases = f[f.is_release.eq(1)]
    if (
        releases.known_at.isna().any()
        or not releases.known_at.lt(releases.target.dt.tz_localize("UTC")).all()
    ):
        raise ValueError("Missing or late announcement")
    ref = previous.set_index(KEYS).sort_index()
    for name, g in f.groupby("model"):
        snap = g.set_index(KEYS).sort_index()
        pd.testing.assert_frame_equal(
            snap[FLAGS + ["known_at"]], ref[FLAGS + ["known_at"]], check_dtype=False
        )
        if name == PRIOR:
            np.testing.assert_allclose(snap.probability, ref.probability, rtol=0, atol=1e-12)
    sums = f.groupby(["model", "target"])[["is_other", "is_leader", "y", "probability"]].sum()
    if not np.allclose(sums, 1, rtol=0, atol=1e-8):
        raise ValueError("Invalid daily support or mass")
    return f


def chart_days(f):
    """Break exact ties in favor of the incumbent, then named tracks, then stable IDs."""
    keys = ["model", "target"]
    score = f.assign(
        squared=(f.probability - f.y) ** 2,
        change_p=f.probability * (1 - f.is_leader),
        release_p=f.probability * f.is_release,
    )
    daily = (
        score.groupby(keys)[["squared", "change_p", "release_p", "is_release"]]
        .sum()
        .rename(columns={"squared": "brier", "is_release": "listed"})
    )
    pick = (
        f.sort_values(
            ["probability", "is_leader", "is_other", "candidate_id"],
            ascending=[False, False, True, True],
        )
        .drop_duplicates(keys)
        .set_index(keys)
    )
    truth = f[f.y.eq(1)].set_index(keys)
    daily["incumbent"] = f[f.is_leader.eq(1)].set_index(keys).candidate_id
    daily["truth"] = truth.candidate_id
    daily["pick"] = pick.candidate_id
    daily["truth_probability"] = truth.probability
    daily["pick_probability"] = pick.probability
    daily["changed"] = daily.truth.ne(daily.incumbent)
    daily["called_change"] = daily.pick.ne(daily.incumbent)
    daily["release_winner"] = truth.is_release.eq(1)
    daily["other_winner"] = daily.truth.eq(OTHER)
    daily["category_hit"] = daily.pick.eq(daily.truth)
    daily["named_hit"] = daily.category_hit & ~daily.other_winner
    daily["false_alarm"] = daily.called_change & ~daily.changed
    daily["failure"] = np.select(
        [
            daily.named_hit,
            daily.false_alarm,
            daily.other_winner,
            daily.pick.eq(OTHER),
            ~daily.called_change,
        ],
        [
            "correct",
            "unnecessary_switch",
            "winner_outside_catalog",
            "unnamed_pick",
            "missed_change",
        ],
        default="wrong_challenger",
    )
    daily["change_brier"] = (daily.change_p - daily.changed.astype(float)) ** 2
    persist = daily.xs(PERSIST, level="model")
    prior = daily.xs(PRIOR, level="model")
    dates = daily.index.get_level_values("target")
    daily["gain_vs_persistence"] = daily.named_hit.astype(int) - persist.named_hit.reindex(
        dates
    ).to_numpy(int)
    daily["brier_improvement"] = prior.brier.reindex(dates).to_numpy() - daily.brier
    return daily.reset_index()


def bootstrap(d):
    # Resample intact paired seven-day calendar blocks anchored at the first test date.
    seq = (d.target - d.target.min()).dt.days // 7
    grouped = d.groupby(seq)
    sums = grouped[["gain_vs_persistence", "brier_improvement"]].sum().to_numpy()
    weights = grouped.size().to_numpy()
    if len(weights) < 2:
        return dict(blocks=len(weights), accuracy_diff_ci95=None, brier_improvement_ci95=None)
    i = np.random.default_rng(SEED).integers(len(weights), size=(DRAWS, len(weights)))
    draws = sums[i].sum(axis=1) / weights[i].sum(axis=1)[:, None]
    acc, brier = np.quantile(draws, [0.025, 0.975], axis=0).T
    return dict(
        blocks=len(weights), accuracy_diff_ci95=acc.tolist(), brier_improvement_ci95=brier.tolist()
    )


def chart_summary(d):
    hits = d.named_hit
    changes = d.changed
    gains = int(d.gain_vs_persistence.eq(1).sum())
    losses = int(d.gain_vs_persistence.eq(-1).sum())
    p = binomtest(gains, gains + losses, p=0.5).pvalue if gains + losses else 1.0
    return dict(
        days=len(d),
        changes=int(changes.sum()),
        named_correct=int(hits.sum()),
        accuracy=float(hits.mean()),
        category_correct=int(d.category_hit.sum()),
        other_correct=int((d.category_hit & d.other_winner).sum()),
        named_changed_hits=int((hits & changes).sum()),
        false_alarms=int(d.false_alarm.sum()),
        calls=int(d.called_change.sum()),
        true_change_calls=int((d.called_change & changes).sum()),
        outside_catalog=int(d.other_winner.sum()),
        release_winners=int(d.release_winner.sum()),
        release_hits=int((d.release_winner & hits).sum()),
        brier=float(d.brier.mean()),
        change_brier=float(d.change_brier.mean()),
        brier_improvement_vs_prior=float(d.brier_improvement.mean()),
        gains_vs_persistence=gains,
        losses_vs_persistence=losses,
        accuracy_diff=float(d.gain_vs_persistence.mean()),
        exact_p=float(p),
        failures=d.failure.value_counts().to_dict(),
        **bootstrap(d),
    )


def verify_times(q, f, h, late):
    latest = f[f.is_release.eq(1)].groupby("target").known_at.max()
    known = q.target_end.map(latest)
    midnight = q.target_end.dt.tz_localize("UTC")
    if (known > q.quote_at).any() or not q.yes_bid.lt(q.yes_ask).all():
        raise ValueError("Unverified release timing or spread")
    if h == 1:
        ok = q.quote_at.ge(midnight) & q.quote_at.lt(midnight + DAY)
    elif late:
        ok = q.quote_at.ge(midnight) & q.quote_at.lt(midnight + pd.Timedelta(hours=4))
    else:
        ok = q.quote_at.lt(midnight)
    if not ok.all():
        raise ValueError("Quote outside replay window")
    return known


def check_sources(q, folder, f, h, late):
    if q.ticker.duplicated().any():
        raise ValueError("Duplicate contract")
    known = verify_times(q, f, h, late)
    timing = pd.read_csv(
        "data/user-archive/verified-chart-timing.csv", parse_dates=["date"]
    ).set_index("date")
    actual = q.origin.map(utc(timing.chart_available_at))
    if not actual.eq(q.chart_available_at).all():
        raise ValueError("Chart availability mismatch")
    audit = pd.read_csv(folder / "audit.csv").query("status == 'matched'").set_index("ticker")
    if set(audit.index) != set(q.ticker) or audit.index.duplicated().any():
        raise ValueError("Contract set mismatch")
    audit = audit.loc[q.ticker].reset_index()
    if not (
        audit.candidate_id.eq(q.candidate_id)
        & pd.to_datetime(audit.target).eq(q.target_end)
        & utc(audit.chart_at).eq(q.chart_available_at)
        & audit.matches.eq(1)
        & utc(audit.quote_at).eq(q.quote_at)
        & utc(audit.created_at).le(q.quote_at)
        & utc(audit.open_at).eq(q.market_open_at)
        & utc(audit.start).le(q.quote_at)
        & utc(audit.end).gt(q.quote_at)
        & audit.bid.eq(q.yes_bid)
        & audit.ask.eq(q.yes_ask)
    ).all():
        raise ValueError("Archived quote evidence mismatch")
    pd.testing.assert_series_equal(utc(audit.catalog_at), known, check_names=False)


def compare_prior(folder, h, summary, q, matched, ledger, positive):
    sub = folder / "positive-bid" if positive else folder
    expected = json.loads((folder / "summary.json").read_text())
    if positive:
        expected = expected["positive_bid"]
    before = pd.read_csv(sub / "matched.csv").query("model == @PRIOR")
    earlier = validate_quotes(before, allow_indicative=True, forecast_horizon=h)
    pd.testing.assert_frame_equal(q, earlier, check_dtype=False)
    prior = matched[matched.model.eq(PRIOR)].sort_values("ticker")
    np.testing.assert_allclose(
        prior.probability, before.sort_values("ticker").probability, atol=1e-12, rtol=0
    )
    if len(q) != expected["contracts"] or q.origin.nunique() != expected["dates"]:
        raise ValueError("Benchmark contract count changed")
    baseline = next(x for x in expected["paper_replay"]["models"] if x["model"] == PRIOR)
    replay = next(x for x in summary["models"] if x["model"] == PRIOR)
    for key in (
        "trades",
        "wins",
        "spend",
        "net_profit",
        "model_brier_first_quote",
        "market_mid_brier_first_quote",
    ):
        np.testing.assert_allclose(replay[key], baseline[key], rtol=0, atol=1e-12)
    old = pd.read_csv(sub / "ledger.csv").query("model == @PRIOR")
    new = ledger[ledger.model.eq(PRIOR)]
    if sorted(old.ticker) != sorted(new.ticker):
        raise ValueError("Prior trade set changed")
    for col in ("contracts", "ask", "total_cost", "fee", "net_profit"):
        np.testing.assert_allclose(
            old.sort_values("ticker")[col].astype(float),
            new.sort_values("ticker")[col].astype(float),
            atol=1e-12,
            rtol=0,
        )


def slice_scores(m):
    if m.empty:
        return {"contracts": 0, "dates": 0, "trades": 0, "net_profit": 0.0}
    means = m.groupby("target_end")[["brier", "market_brier", "prior_brier"]].mean()
    trades = m[m.bought]
    return dict(
        contracts=len(m),
        dates=len(means),
        yes=int(m.settlement_yes.sum()),
        zero_bids=int(m.yes_bid.eq(0).sum()),
        brier=float(m.brier.mean()),
        date_brier=float(means.brier.mean()),
        market_brier=float(m.market_brier.mean()),
        market_date_brier=float(means.market_brier.mean()),
        improvement_vs_prior=float((means.prior_brier - means.brier).mean()),
        improvement_vs_market=float((means.market_brier - means.brier).mean()),
        trades=len(trades),
        wins=int(trades.settlement_yes.sum()),
        spend=round(float(trades.total_cost.sum()), 2),
        net_profit=round(float(trades.net_profit.sum()), 2),
    )


def market(f, h, late, positive, out):
    folder = FROZEN / ("h2-late" if late else f"h{h}-market")
    q = validate_quotes(
        pd.read_csv(folder / "quotes.csv"), allow_indicative=True, forecast_horizon=h
    )
    check_sources(q, folder, f, h, late)
    if positive:
        q = q[q.yes_bid.gt(0)].reset_index(drop=True)
    subset = f[f.target.isin(q.target_end)].copy()
    subset["target_start"] = subset["target_end"] = subset.target
    subset["observed_yes"] = subset.y
    subset["scope"] = "track_next_day"
    subset["chart_market"] = "spotify-us-daily"
    subset["data_kind"] = "observed"
    predictions = validate_forecasts(subset)
    ledger, replay = run_paper_replay(predictions, q, allow_indicative=True, forecast_horizon=h)
    matched = q.merge(subset, on=JOIN, validate="one_to_many")
    if len(matched) != len(q) * f.model.nunique() or not matched.y.eq(matched.settlement_yes).all():
        raise ValueError("Incomplete contract matches or conflicting outcomes")
    compare_prior(folder, h, replay, q, matched, ledger, positive)
    matched["ask_size"] = np.nan
    matched["mid"] = (matched.yes_bid + matched.yes_ask) / 2
    matched["brier"] = (matched.probability - matched.y) ** 2
    matched["market_brier"] = (matched.mid - matched.y) ** 2
    matched["prior_brier"] = matched.ticker.map(
        matched[matched.model.eq(PRIOR)].set_index("ticker").brier
    )
    matched["low_price"] = matched.yes_ask.le(0.10)
    matched["catalog_at"] = verify_times(matched, f, h, late)
    for key in ("fee", "total_cost", "net_profit"):
        ledger[key] = ledger[key].astype(float)
    matched = matched.merge(
        ledger[["ticker", "model", "total_cost", "fee", "net_profit"]],
        on=["ticker", "model"],
        how="left",
        validate="one_to_one",
    )
    matched["bought"] = matched.total_cost.notna()
    matched["decision"] = np.select(
        [~matched.bought & matched.y.eq(1), ~matched.bought, matched.y.eq(1)],
        ["passed_winner", "passed_loser", "bought_winner"],
        default="bought_loser",
    )
    groups = {}
    for name, m in matched.groupby("model"):
        groups[name] = {
            k: slice_scores(s)
            for k, s in {
                "all": m,
                "announced": m[m.is_release.eq(1)],
                "established": m[m.is_release.eq(0)],
                "at_most_10c": m[m.low_price],
                "over_10c": m[~m.low_price],
            }.items()
        }
    out.mkdir(exist_ok=True, parents=True)
    matched.to_csv(out / "matched.csv", index=False)
    ledger.to_csv(out / "ledger.csv", index=False)
    q.assign(ask_size=np.nan).to_csv(out / "quotes.csv", index=False)
    return dict(
        contracts=len(q),
        dates=q.target_end.nunique(),
        positive_bid_only=positive,
        replicated_previous=True,
        models=groups,
        paper_replay=replay,
    )


def run(h):
    dest = ROOT / f"h{h}"
    out = dest / "evaluation"
    out.mkdir(exist_ok=True, parents=True)
    options = dict(parse_dates=["origin", "target"], low_memory=False)
    source = pd.read_csv(FROZEN / f"h{h}" / "forecasts.csv.gz", **options)
    previous = source[source.model.eq(PRIOR)].copy()
    del source
    f = check_inputs(pd.read_csv(dest / "forecasts.csv.gz", **options), previous, h)
    daily = chart_days(f)
    daily.to_csv(out / "daily.csv", index=False)
    summary = dict(
        horizon=h,
        chart={name: chart_summary(s) for name, s in daily.groupby("model")},
        market={},
        uncertainty=dict(
            draws=DRAWS,
            seed=SEED,
            method="Paired nonoverlapping seven-day blocks from first test target, percentile intervals. Exact two-sided paired sign test assumes independent discordant days. Reused outcomes make inference exploratory.",
        ),
        warning="Indicative candle closes only. Fixed historical fees and entry policy, no observed depth. Windows overlap. OTHER earns no named hit.",
    )
    for late in [False, True] if h == 2 else [False]:
        window = "late" if late else "main"
        summary["market"][window] = {}
        for positive in (False, True):
            key = "positive_bid" if positive else "all"
            summary["market"][window][key] = market(f, h, late, positive, out / window / key)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Verified", h, {m: s["named_correct"] for m, s in summary["chart"].items()}, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon", type=int, choices=[1, 2], required=True)
    run(p.parse_args().horizon)
