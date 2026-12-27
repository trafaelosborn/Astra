"""Post hoc diagnostics. Hold policy, blend weight, windows and model parameters fixed."""

import json
from decimal import Decimal

import numpy as np
import pandas as pd

from astra import race
from astra.paper import fee_for_trade, run_paper_replay, validate_forecasts, validate_quotes
from examples.volume.evaluate import chart_days
from examples.volume.study import DEST, LABELS, inputs, save


def stress_trades(ledger, quotes):
    """Keep each one-contract purchase and vary its fill. Do not optimize the entry rule."""
    q = quotes.set_index("ticker", verify_integrity=True)
    traded = ledger[ledger.model.eq("volume")].copy()
    if not traded.contracts.eq(1).all():
        raise ValueError("One-contract price stress only")
    daily = traded.groupby("target_end").net_profit.sum().round(2)
    totals = {}
    for cents in range(4):
        net = Decimal("0")
        for r in traded.itertuples():
            row = q.loc[r.ticker]
            price = Decimal(str(r.ask)) + Decimal(cents) / 100
            fee = fee_for_trade(1, price, row.fee_multiplier, row.fee_quantum)
            net += Decimal(int(r.settlement_yes)) - price - fee
        totals[cents] = float(net)
    np.testing.assert_allclose(totals[0], daily.sum(), atol=1e-8)
    return dict(
        trade_days=len(daily),
        net_by_date=daily.to_dict(),
        extra_cents_net=totals,
        net_excluding_each_traded_date=(daily.sum() - daily).round(2).to_dict(),
    )


def run():
    dest = DEST / "h1"
    report = {}
    for key in ["all", "positive_bid"]:
        folder = dest / "evaluation/main" / key
        report[key] = stress_trades(
            pd.read_csv(folder / "ledger.csv"), pd.read_csv(folder / "quotes.csv")
        )
    frame = pd.read_csv(
        dest / "forecasts.csv.gz", parse_dates=["origin", "target"], low_memory=False
    )
    base = frame[frame.model.eq("dynamic_log")]
    fixed = frame[frame.model.isin(["dynamic_log", "persistence"])]
    before = chart_days(frame).query("model=='volume'").set_index("target")
    weight = json.loads((dest / "race-summary.json").read_text())["volume_weight"]
    # Cached forecasts require no chart outcomes. Only read the retained input covariates.
    existing, c, groups, errors, spread, _ = inputs(None, 1, dest, False, True)
    songs = dict(iter(existing.groupby("target")))
    days = dict(iter(c.drop(columns=LABELS).groupby("target")))
    launches = dict(iter(groups.groupby("target")))
    q = validate_quotes(pd.read_csv(dest / "evaluation/main/all/quotes.csv"), allow_indicative=True)
    report["alternative_seeds"] = {}
    for seed in range(race.SEED + 1, race.SEED + 4):
        results = []
        for target, b in base.groupby("target"):
            f, _, _ = race.simulate(
                b.drop(columns="y"),
                songs[target],
                days.get(target, c.iloc[:0]),
                launches.get(target, groups.iloc[:0]),
                errors,
                spread,
                seed=seed,
            )
            results.append(b.assign(model="volume", probability=f["volume"]))
            results.append(
                b.assign(
                    model="hybrid",
                    probability=weight * f["volume"] + (1 - weight) * f["dynamic_log"],
                )
            )
        alt = pd.concat(results, ignore_index=True)
        daily = chart_days(pd.concat([fixed, alt], ignore_index=True))
        sub = alt[alt.target.isin(q.target_end)].copy()
        sub["target_end"] = sub["target_start"] = sub.target
        sub["observed_yes"] = sub.y
        sub = sub.assign(
            scope="track_next_day", chart_market="spotify-us-daily", data_kind="observed"
        )
        _, replay = run_paper_replay(validate_forecasts(sub), q, allow_indicative=True)
        outcomes = daily.query("model=='volume'").set_index("target")
        report["alternative_seeds"][seed] = dict(
            volume_picks_changed=int((before.pick != outcomes.pick).sum()),
            hits=daily.groupby("model").named_hit.sum().to_dict(),
            paper={
                r["model"]: {k: r[k] for k in ("trades", "wins", "net_profit")}
                for r in replay["models"]
            },
        )
    save(report, dest / "stress.json")
    print(report)


if __name__ == "__main__":
    run()
