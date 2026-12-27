"""Paper-only H1 book. The only exchange calls live in quote_feed (public GET)."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from . import quote_feed as feed
from .launch import credits
from .paper import fee_for_trade
from .prerelease import title_key

D = Decimal
VERSION = "astra-us-volume-h1-1"
POLICY = dict(
    initial_cash="100.00",
    open_limit="10.00",
    minimum_edge="0.02",
    slip="0.01",
    count=1,
    positive_bid=True,
    series="KXSPOTIFYD",
    signal="volume",
    horizon=1,
    primary_fee_precision="0.0001",
    quote_rule="first eligible two-sided observed book per ticker",
)
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def new_state():
    return dict(
        version=VERSION,
        policy=POLICY.copy(),
        decisions={},
        forecasts={},
        charts={},
        releases={},
        checks=[],
        scores={},
        diagnostics={},
    )


def instant(value):
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return when.astimezone(UTC)


def contract_name(m, target):
    d = date.fromisoformat(target)
    event = feed.event_ticker(target)
    name = m["yes_sub_title"].strip()
    stamp = f"{MONTHS[d.month - 1]} {d.day}, {d.year}"
    text = " ".join(m["rules_primary"].split())
    expected = f"If {name} is #1 on the Daily Top Songs USA chart on the chart dated {stamp}, then the market resolves to Yes."
    if (
        m.get("event_ticker") != event
        or not m["ticker"].startswith(event + "-")
        or m.get("status") != "active"
        or m.get("market_type") != "binary"
        or m.get("result")
        or not name
        or not title_key(name)
        or title_key(name) in ("other", "anyother", "anyothersong", "noneoftheabove")
        or text.casefold() != expected.casefold()
    ):
        raise ValueError("unrecognized_contract")
    strike = m.get("custom_strike", {}).get("Song/Artist/Album", name)
    if title_key(strike) != title_key(name):
        raise ValueError("conflicting_title")
    return title_key(name)


def match(m, forecast):
    name = contract_name(m, forecast["target"])
    hits = [
        r for r in forecast["candidates"] if not r["is_other"] and title_key(r["title"]) == name
    ]
    if len(hits) != 1:
        raise ValueError("ambiguous_or_unmatched_title")
    artist = (m.get("subtitle") or "").strip()
    if (
        not artist.startswith("::")
        or credits(artist[2:].strip())[0] != credits(hits[0]["artist"])[0]
    ):
        raise ValueError("artist_unverified")
    return hits[0]


def amounts(state):
    net, opened = D(0), D(0)
    for item in state["decisions"].values():
        if item["action"] != "paper_yes":
            continue
        cost = D(item["cost"])
        if "settlement" in item:
            net += D(item["settlement"]["settlement_yes"]) - cost
        else:
            opened += cost
    return net, opened


def decide(state, m, forecast, book, fees, now):
    """Record the first valid quote including passes. Repeats cannot change a decision."""
    ticker = m["ticker"]
    if ticker in state["decisions"]:
        return "duplicate"
    if state["version"] != VERSION or state["policy"] != POLICY:
        raise ValueError("policy_mismatch")
    c = match(m, forecast)
    target = forecast["target"]
    t = instant(book["quote_at"])
    if (
        ticker != book["ticker"]
        or book["quote_source"] != "orderbook"
        or t.date().isoformat() != target
        or now.date() != t.date()
        or not instant(m["open_time"]) <= t < instant(m["close_time"])
        or not instant(forecast["chart_at"])
        <= instant(forecast["issued_at"])
        <= instant(book["requested_at"])
        <= t
        or not 0 <= (now - t).total_seconds() <= 10
        or not 0 <= book["age_seconds"] <= 10
        or not -2 <= (t - instant(book["server_at"])).total_seconds() <= 10
        or not 0 <= (t - instant(fees["fee_at"])).total_seconds() <= 300
        or fees["event_ticker"] != m["event_ticker"]
        or fees["fee_type"] not in ("quadratic", "quadratic_with_maker_fees")
        or D(str(fees["fee_quantum"])) != D(POLICY["primary_fee_precision"])
        or instant(forecast["chart_at"]).date().isoformat() != target
        or (date.fromisoformat(forecast["origin"]) + timedelta(days=1)).isoformat() != target
    ):
        raise ValueError("unverified_time_or_series")
    b, a, p = map(lambda v: D(str(v)), [book["yes_bid"], book["yes_ask"], c["volume"]])
    if not (0 < b < a < 1 and book["ask_size"] >= 1 and book["bid_size"] > 0 and 0 <= p <= 1):
        raise ValueError("unusable_book")
    if any(
        r["candidate_id"] == c["candidate_id"] and r["target"] == target
        for r in state["decisions"].values()
    ):
        raise ValueError("duplicate_exposure")
    costs = {}
    for slip in (D(0), D(POLICY["slip"]), D("0.02")):
        fill = a + slip
        if fill < 1:
            fee = fee_for_trade(1, fill, fees["fee_multiplier"], fees["fee_quantum"])
            costs[int(slip * 100)] = dict(fill=str(fill), fee=str(fee), cost=str(fill + fee))
    row = dict(
        target=target,
        candidate_id=c["candidate_id"],
        title=c["title"],
        artist=c["artist"],
        probability=str(p),
        mid=str((a + b) / 2),
        is_release=c["is_release"],
        book=book,
        fees=fees,
        rule=m["rules_primary"],
        market_close=m["close_time"],
        sensitivity=costs,
        action="pass_price",
    )
    if 1 in costs:
        row.update(**costs[1])
        cost = D(row["cost"])
        net, opened = amounts(state)
        row.update(edge=str(p - cost))
        if p - cost < D(POLICY["minimum_edge"]):
            row["action"] = "pass_edge"
        elif cost + opened > min(D(POLICY["initial_cash"]) + net, D(POLICY["open_limit"])):
            row["action"] = "pass_budget"
        else:
            row["action"] = "paper_yes"
    state["decisions"][ticker] = row
    return row["action"]


def settle(state, now, errors):
    for ticker, r in state["decisions"].items():
        if "settlement" in r or now < instant(r["market_close"]):
            continue
        try:
            result = feed.settlement(ticker)
            if result is None:
                continue
            if result["ticker"] != ticker or instant(result["settled_at"]) <= instant(
                r["book"]["quote_at"]
            ):
                raise ValueError("inconsistent_settlement")
            r["settlement"] = result
        except (feed.FeedError, ValueError, KeyError) as err:
            errors.append([ticker, str(err)])


def summary(state):
    net, opened = amounts(state)
    records = list(state["decisions"].values())
    entered = [r for r in records if r["action"] == "paper_yes"]
    final = [r for r in records if "settlement" in r]
    closed = [r for r in entered if "settlement" in r]

    def brier(k):
        return (
            float(
                sum((D(r[k]) - r["settlement"]["settlement_yes"]) ** 2 for r in final) / len(final)
            )
            if final
            else None
        )

    def alternative(cents):
        total = D(0)
        for r in closed:
            options = r["sensitivity"]
            option = options.get(str(cents), options.get(cents))
            if option is None:
                return None
            total += r["settlement"]["settlement_yes"] - D(option["cost"])
        return str(total)

    return dict(
        forecasts=len(state["forecasts"]),
        observed_books=len(records),
        settled_books=len(final),
        orders_sent=0,
        paper_entries=len(entered),
        open=len(entered) - len(closed),
        settled=len(closed),
        wins=sum(r["settlement"]["settlement_yes"] for r in closed),
        paid_fees=str(sum((D(r["fee"]) for r in entered), D(0))),
        slippage=str(len(entered) * D(POLICY["slip"])),
        open_cost=str(opened),
        realized_net=str(net),
        cash=str(D(POLICY["initial_cash"]) + net - opened),
        net_at_0c=alternative(0),
        net_at_2c=alternative(2),
        model_brier=brier("probability"),
        midpoint_brier=brier("mid"),
    )
