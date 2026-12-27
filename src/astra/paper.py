"""Offline, fee-aware YES-contract replay using explicitly mapped historical quotes."""

from decimal import ROUND_CEILING, Decimal, InvalidOperation

import numpy as np
import pandas as pd

from .probability import OTHER

JOIN = [
    "scope",
    "chart_market",
    "data_kind",
    "origin",
    "target_start",
    "target_end",
    "candidate_id",
]
QUOTE_REQUIRED = JOIN + [
    "ticker",
    "quote_at",
    "chart_available_at",
    "market_open_at",
    "market_close_at",
    "outcome_known_at",
    "settled_at",
    "contract_start",
    "contract_end",
    "mapping_verified",
    "prior_condition_clear",
    "quote_source",
    "yes_bid",
    "yes_ask",
    "ask_size",
    "fee_multiplier",
    "fee_quantum",
    "settlement_yes",
]


def _decimal(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Invalid decimal") from error
    if not result.is_finite():
        raise ValueError("Nonfinite decimal")
    return result


def fee_for_trade(contracts, price, multiplier=1, quantum="0.01"):
    """Explicit historical fee assumptions; round up once per simulated batch."""
    p, m, q = map(_decimal, (price, multiplier, quantum))
    if not isinstance(contracts, int) or contracts < 0 or not 0 < p < 1 or m < 0 or q <= 0:
        raise ValueError("Invalid fee parameters")
    fee = Decimal("0.07") * m * contracts * p * (1 - p)
    return (fee / q).to_integral_value(rounding=ROUND_CEILING) * q


def _date_columns(df, columns):
    for col in columns:
        dates = pd.to_datetime(df[col], format="ISO8601", errors="raise", utc=True)
        if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
            raise ValueError(f"{col} must contain daily date boundaries")
        df[col] = dates.dt.tz_localize(None)


def _timestamps(df, columns):
    for col in columns:
        # Refuse ambiguous local times; archive timestamps must specify UTC or an offset.
        if not df[col].astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
            raise ValueError(f"{col} requires an explicit timezone")
        df[col] = pd.to_datetime(df[col], format="ISO8601", errors="raise", utc=True)


def _numeric(df, cols):
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{col} must be finite")


def _truth(series):
    return series.astype(str).str.lower().isin(["1", "true", "yes"])


def validate_quotes(quotes, allow_indicative=False, forecast_horizon=1):
    if forecast_horizon not in (1, 2):
        raise ValueError("Only explicit chart horizons one and two are supported")
    missing = set(QUOTE_REQUIRED) - set(quotes.columns)
    if missing:
        raise ValueError(f"Missing historical quote columns: {sorted(missing)}")
    q = quotes[QUOTE_REQUIRED].copy()
    if q.empty or q.drop(columns="ask_size").isna().any().any():
        raise ValueError("Quotes cannot be empty or missing required fields")
    _date_columns(q, ["origin", "target_start", "target_end", "contract_start", "contract_end"])
    _timestamps(
        q,
        [
            "quote_at",
            "chart_available_at",
            "market_open_at",
            "market_close_at",
            "outcome_known_at",
            "settled_at",
        ],
    )
    _numeric(q, ["yes_bid", "yes_ask", "fee_multiplier", "fee_quantum", "settlement_yes"])
    if not q["scope"].isin(["track_next_day", "artist_any_day"]).all():
        raise ValueError("Unsupported contract scope")
    if not q["data_kind"].isin(["synthetic", "observed", "unverified"]).all():
        raise ValueError("Invalid data provenance")
    if not q["quote_source"].isin(["orderbook", "candle_close", "synthetic"]).all():
        raise ValueError("Unsupported quote source")
    if not (q["quote_source"].eq("synthetic") == q["data_kind"].eq("synthetic")).all():
        raise ValueError("Synthetic quote sources and data provenance must agree")
    if q["quote_source"].eq("candle_close").any() and not allow_indicative:
        raise ValueError("Candles lack visible size; explicitly allow indicative paper fills")
    if not _truth(q["mapping_verified"]).all() or not _truth(q["prior_condition_clear"]).all():
        raise ValueError(
            "Every quote requires reviewed contract identity, rules and clear prior conditions"
        )
    if q["candidate_id"].eq(OTHER).any():
        raise ValueError("OTHER is not an individual tradable contract")
    if not (q["target_start"] == q["origin"] + pd.Timedelta(days=forecast_horizon)).all():
        raise ValueError("Forecast target must match the explicit chart horizon")
    if not (
        (q["contract_start"] <= q["target_start"])
        & (q["target_end"] >= q["target_start"])
        & (q["contract_end"] == q["target_end"])
    ).all():
        raise ValueError("Contract window must exactly match forecast remaining window")
    daily = q["scope"].eq("track_next_day")
    if not (
        (q.loc[daily, "contract_start"] == q.loc[daily, "target_start"])
        & (q.loc[daily, "target_start"] == q.loc[daily, "target_end"])
    ).all():
        raise ValueError("Daily track contract must match one specific day")
    if not (
        (q["chart_available_at"] <= q["quote_at"])
        & (q["market_open_at"] <= q["quote_at"])
        & (q["quote_at"] < q["market_close_at"])
        & (q["quote_at"] < q["outcome_known_at"])
        & (q["market_close_at"] <= q["settled_at"])
        & (q["outcome_known_at"] <= q["settled_at"])
    ).all():
        raise ValueError(
            "Quote must be after chart availability and market open, before known outcome/close"
        )
    earliest_chart_release = pd.to_datetime(q["origin"] + pd.Timedelta(days=1), utc=True)
    if not q["chart_available_at"].ge(earliest_chart_release).all():
        raise ValueError("Origin chart availability cannot precede end of origin chart day")
    if not (
        (q["yes_bid"] >= 0)
        & (q["yes_bid"] <= q["yes_ask"])
        & (q["yes_ask"] > 0)
        & (q["yes_ask"] < 1)
        & (q["fee_multiplier"] >= 0)
        & (q["fee_quantum"] > 0)
        & q["settlement_yes"].isin([0, 1])
    ).all():
        raise ValueError("Invalid quote, fee or binary settlement")
    real_depth = q["quote_source"].ne("candle_close")
    q["ask_size"] = pd.to_numeric(q["ask_size"], errors="coerce")
    depth = q.loc[real_depth, "ask_size"]
    if not (np.isfinite(depth) & (depth >= 1)).all():
        raise ValueError("Orderbook or synthetic quotes need positive displayed depth")
    q.loc[~real_depth, "ask_size"] = (
        1  # one indicative contract only, never assume depth from volume
    )
    target_end = pd.to_datetime(q["target_end"] + pd.Timedelta(days=1), utc=True)
    first_end = pd.to_datetime(q["target_start"] + pd.Timedelta(days=1), utc=True)
    earliest_outcome = first_end.where(q["settlement_yes"].eq(1), target_end)
    if not q["outcome_known_at"].ge(earliest_outcome).all():
        raise ValueError("Outcome cannot be known before the qualifying chart day ends")
    if (
        q[["candidate_id", "ticker", "chart_market"]]
        .astype(str)
        .apply(lambda s: s.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("Empty contract identity")
    if q.duplicated(["ticker", "quote_at"]).any():
        raise ValueError("Duplicate market quote timestamps")
    invariants = [
        "candidate_id",
        "scope",
        "chart_market",
        "data_kind",
        "contract_start",
        "contract_end",
        "settlement_yes",
        "settled_at",
    ]
    if (q.groupby("ticker")[invariants].nunique() > 1).any().any():
        raise ValueError("Conflicting contract identity or settlement across quotes")
    return q.sort_values(["quote_at", "ticker"]).reset_index(drop=True)


def validate_forecasts(forecasts):
    required = set(JOIN + ["model", "probability", "observed_yes"])
    if not required.issubset(forecasts.columns):
        raise ValueError(f"Missing forecast columns: {sorted(required - set(forecasts.columns))}")
    f = forecasts[list(required)].copy()
    _date_columns(f, ["origin", "target_start", "target_end"])
    _numeric(f, ["probability", "observed_yes"])
    if not f.probability.between(0, 1).all() or not f.observed_yes.isin([0, 1]).all():
        raise ValueError("Invalid probability or realized label")
    if f.duplicated(JOIN + ["model"]).any():
        raise ValueError("Duplicate model forecast for contract target")
    daily = f[f["scope"].eq("track_next_day")]
    for _, day in daily.groupby(["model", "chart_market", "data_kind", "origin", "target_end"]):
        if (
            day.candidate_id.eq(OTHER).sum() != 1
            or not np.isclose(day.probability.sum(), 1, atol=1e-8)
            or day.observed_yes.sum() != 1
        ):
            raise ValueError(
                "Track forecasts must include one OTHER, a complete probability distribution and one winner"
            )
    return f


def _settle(cash, pending, through):
    settled = [trade for trade in pending if trade["settled_at"] <= through]
    settled.sort(key=lambda item: (item["settled_at"], item["ticker"]))
    for trade in settled:
        cash += trade["payout"]
    return cash, [trade for trade in pending if trade["settled_at"] > through], settled


def run_paper_replay(
    forecasts,
    quotes,
    initial_cash=100,
    max_cost=1,
    max_open_cost=10,
    min_edge=0.02,
    allow_indicative=False,
    forecast_horizon=1,
):
    """Apply a fixed policy independently to each model. Never place actual orders."""
    cash_start, stake, exposure_cap, edge = map(
        _decimal, (initial_cash, max_cost, max_open_cost, min_edge)
    )
    if not 0 < stake <= exposure_cap <= cash_start or not 0 <= edge < 1:
        raise ValueError(
            "Require 0 < per-trade budget <= exposure cap <= starting cash; valid edge"
        )
    f = validate_forecasts(forecasts)
    q = validate_quotes(quotes, allow_indicative, forecast_horizon)
    joined = q.merge(f, on=JOIN, how="left", validate="many_to_many")
    matched = joined[joined["model"].notna()].copy()
    if matched.empty:
        raise ValueError(
            "No exact quote / out-of-sample forecast matches; do not infer artist IDs or horizons"
        )
    if not matched.observed_yes.eq(matched.settlement_yes).all():
        raise ValueError(
            "Chart outcome conflicts with exchange settlement; review market rules and identity"
        )
    matched["market_mid"] = (matched.yes_bid + matched.yes_ask) / 2
    all_trades, reports = [], []
    for model, rows in matched.groupby("model"):
        cash, pending, trades, bought = cash_start, [], [], set()
        realized, peak, max_drawdown, max_exposure = Decimal(0), cash_start, Decimal(0), Decimal(0)
        skipped = {
            "already_entered": 0,
            "insufficient_budget_or_depth": 0,
            "edge_below_threshold": 0,
        }

        def record_settled(settled):
            nonlocal realized, peak, max_drawdown
            for trade in settled:
                realized += trade["payout"] - trade["total_cost"]
                equity = cash_start + realized
                peak = max(peak, equity)
                max_drawdown = max(max_drawdown, peak - equity)

        for row in rows.sort_values(["quote_at", "ticker"]).itertuples(index=False):
            cash, pending, settled = _settle(cash, pending, row.quote_at)
            record_settled(settled)
            if row.ticker in bought:
                skipped["already_entered"] += 1
                continue
            price, prob, multiplier, quantum = map(
                _decimal, (row.yes_ask, row.probability, row.fee_multiplier, row.fee_quantum)
            )
            open_cost = sum((trade["total_cost"] for trade in pending), Decimal(0))
            budget = min(stake, cash, exposure_cap - open_cost)
            count = min(int(budget / price), int(row.ask_size))
            while count > 0:
                fee = fee_for_trade(count, price, multiplier, quantum)
                cost = count * price + fee
                if cost <= budget:
                    break
                count -= 1
            if count <= 0:
                skipped["insufficient_budget_or_depth"] += 1
                continue
            if prob - cost / count < edge:
                skipped["edge_below_threshold"] += 1
                continue
            # Future settlement is recorded in the ledger, but cash is credited only at settlement.
            payout = Decimal(count) * int(row.settlement_yes)
            trade = {
                "model": model,
                "ticker": row.ticker,
                "candidate_id": row.candidate_id,
                "origin": row.origin,
                "target_end": row.target_end,
                "scope": row.scope,
                "chart_market": row.chart_market,
                "data_kind": row.data_kind,
                "quote_source": row.quote_source,
                "quote_at": row.quote_at,
                "settled_at": row.settled_at,
                "probability": prob,
                "ask": price,
                "contracts": count,
                "fee": fee,
                "total_cost": cost,
                "expected_profit": prob * count - cost,
                "settlement_yes": int(row.settlement_yes),
                "payout": payout,
                "net_profit": payout - cost,
            }
            cash -= cost
            pending.append(trade)
            trades.append(trade)
            bought.add(row.ticker)
            max_exposure = max(max_exposure, open_cost + cost)
        cash, pending, settled = _settle(cash, pending, pd.Timestamp.max.tz_localize("UTC"))
        record_settled(settled)
        spent = sum((trade["total_cost"] for trade in trades), Decimal(0))
        total_pnl = cash - cash_start
        # Score first matching quote per ticker, even when strategy declines.
        first = rows.sort_values("quote_at").drop_duplicates("ticker")
        y, p, mid = first.settlement_yes, first.probability, first.market_mid
        low_price = [trade for trade in trades if trade["ask"] <= Decimal("0.10")]
        reports.append(
            {
                "model": model,
                "matched_quotes": len(rows),
                "matched_markets": len(first),
                "trades": len(trades),
                "wins": sum(t["settlement_yes"] for t in trades),
                "spend": float(spent),
                "net_profit": float(total_pnl),
                "ending_cash": float(cash),
                "roi_on_spend": float(total_pnl / spent) if spent else None,
                "max_open_cost": float(max_exposure),
                "realized_equity_max_drawdown": float(max_drawdown),
                "model_brier_first_quote": float(np.mean((y - p) ** 2)),
                "market_mid_brier_first_quote": float(np.mean((y - mid) ** 2)),
                "low_price_trades": len(low_price),
                "low_price_wins": sum(t["settlement_yes"] for t in low_price),
                "low_price_net_profit": float(
                    sum((t["net_profit"] for t in low_price), Decimal(0))
                ),
                "skipped": skipped,
            }
        )
        all_trades.extend(trades)
    unmatched = joined[joined.model.isna()][["ticker", "quote_at"]].drop_duplicates()
    summary = {
        "mode": "offline_paper_only",
        "data_kind": sorted(q.data_kind.unique().tolist()),
        "quote_sources": sorted(q.quote_source.unique().tolist()),
        "indicative_fills": bool(q.quote_source.eq("candle_close").any()),
        "initial_cash": float(cash_start),
        "max_cost_per_market": float(stake),
        "max_open_cost": float(exposure_cap),
        "min_edge": float(edge),
        "unmatched_quotes": len(unmatched),
        "models": reports,
    }
    ledger = pd.DataFrame(all_trades)
    if ledger.empty:
        ledger = pd.DataFrame(
            columns=[
                "model",
                "ticker",
                "candidate_id",
                "quote_at",
                "settled_at",
                "contracts",
                "net_profit",
            ]
        )
    return ledger, summary
