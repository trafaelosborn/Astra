import json
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from astra import paper_live as paper
from astra import watch

NOW = datetime(2026, 12, 26, 21, tzinfo=UTC)
EVENT = "KXSPOTIFYD-26DEC26"
TICKER = EVENT + "-A"
STAMP = NOW.isoformat()
CAND = dict(
    candidate_id="track", title="Song", artist="Example", volume=0.20, is_release=0, is_other=0
)
F = dict(
    target="2026-12-26",
    origin="2026-12-25",
    chart_at="2026-12-26T19:00:00Z",
    issued_at="2026-12-26T19:05:00Z",
    candidates=[CAND],
)
M = dict(
    ticker=TICKER,
    event_ticker=EVENT,
    market_type="binary",
    status="active",
    result="",
    yes_sub_title="Song",
    subtitle=":: Example",
    open_time="2026-12-25T21:00:00Z",
    close_time="2026-12-27T04:59:00Z",
    rules_primary="If Song is #1 on the Daily Top Songs USA chart on the chart dated Dec 26, 2026, then the market resolves to Yes.",
)
Q = dict(
    ticker=TICKER,
    quote_at=STAMP,
    quote_source="orderbook",
    requested_at=STAMP,
    server_at=STAMP,
    age_seconds=0,
    yes_bid=0.09,
    yes_ask=0.10,
    bid_size=3,
    ask_size=1,
)
FEES = dict(
    event_ticker=EVENT, fee_type="quadratic", fee_multiplier=1, fee_quantum=0.0001, fee_at=STAMP
)


class PaperLive(unittest.TestCase):
    def setUp(self):
        self.state = paper.new_state()

    def decide(self, m=M, f=F, book=Q, fees=FEES, when=NOW):
        return paper.decide(self.state, m, f, book, fees, when)

    def test_one_shot_and_reconciliation(self):
        self.assertEqual(self.decide(), "paper_yes")
        self.state = json.loads(json.dumps(self.state))
        self.assertEqual(self.decide(), "duplicate")
        self.assertEqual(paper.summary(self.state)["cash"], "99.8831")
        with patch(
            "astra.quote_feed.settlement",
            return_value=dict(ticker=TICKER, settlement_yes=1, settled_at="2026-12-27T05:00:00Z"),
        ) as read:
            for _ in range(2):
                paper.settle(self.state, NOW + timedelta(days=1), [])
            self.assertEqual(read.call_count, 1)
        totals = paper.summary(self.state)
        self.assertEqual(totals["wins"], 1)
        self.assertEqual(totals["realized_net"], "0.8831")
        self.assertEqual(totals["net_at_0c"], "0.8937")
        self.assertEqual(totals["net_at_2c"], "0.8726")
        self.assertEqual(totals["cash"], "100.8831")
        self.assertEqual(totals["open"], 0)
        self.assertEqual(totals["orders_sent"], 0)

    def test_cherry_picking_later_price_forbidden(self):
        self.assertEqual(self.decide(book=dict(Q, yes_ask=0.17)), "pass_edge")
        self.assertEqual(self.decide(), "duplicate")
        self.assertEqual(paper.summary(self.state)["paper_entries"], 0)

    def test_reject_unverified_data(self):
        for change in (
            dict(yes_bid=0),
            dict(bid_size=0),
            dict(ask_size=0.99),
            dict(age_seconds=30),
            dict(quote_source="candle_close"),
            dict(ticker="X"),
            dict(yes_ask=0.08),
        ):
            with self.assertRaises(ValueError):
                self.decide(book=dict(Q, **change))
        for change in (
            dict(rules_primary="Something else"),
            dict(status="closed"),
            dict(subtitle=":: Other"),
            dict(result="yes"),
        ):
            with self.assertRaises(ValueError):
                self.decide(m=dict(M, **change))
        with self.assertRaises(ValueError):
            self.decide(f=dict(F, candidates=[CAND, CAND]))
        with self.assertRaises(ValueError):
            self.decide(f=dict(F, issued_at="2026-12-26T21:01:00Z"))
        with self.assertRaises(ValueError):
            self.decide(when=NOW + timedelta(seconds=11))
        with self.assertRaises(ValueError):
            self.decide(fees=dict(FEES, fee_type="unknown"))
        self.assertFalse(self.state["decisions"])

    def test_insufficient_budget(self):
        with patch("astra.paper_live.amounts", return_value=(paper.D(0), paper.D("9.90"))):
            self.assertEqual(self.decide(), "pass_budget")

    def test_no_market_or_missing_chart_no_fetch(self):
        check = dict(target=F["target"])
        with patch("astra.quote_feed.book") as get:
            self.assertEqual(watch.observe(self.state, [], check), "no_open_target_contracts")
            self.assertEqual(watch.observe(self.state, [M], check), "waiting_for_origin_chart")
            get.assert_not_called()

    def test_paper_lifecycle(self):
        check = dict(target=F["target"], actions=[], skips=[])
        self.state["forecasts"][F["target"]] = F
        with (
            patch("astra.quote_feed.book", return_value=Q) as get,
            patch("astra.quote_feed.fees", return_value=FEES),
            patch("astra.watch.now", return_value=NOW),
        ):
            for _ in range(2):
                watch.observe(self.state, [M], check)
            get.assert_called_once_with(TICKER)
            self.assertEqual(check["actions"], [[TICKER, "paper_yes"]])
