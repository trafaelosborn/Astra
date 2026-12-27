"""Offline fixtures exercise public Kalshi GETs without network or user credentials."""

import json
import unittest
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

from astra import quote_feed as feed

NOW = datetime(2026, 12, 26, 20, tzinfo=UTC)
EVENT = "KXSPOTIFYD-26DEC26"
TICKER = EVENT + "-XYZ"
MARKET = dict(event_ticker=EVENT, ticker=TICKER, market_type="binary", status="active")
BOOK = dict(yes_dollars=[["0.0300", "12.50"]], no_dollars=[["0.9580", "1.25"]])
SERIES = dict(ticker="KXSPOTIFYD", fee_type="quadratic", fee_multiplier=1)


def response(body, at=NOW, age=0):
    r = MagicMock()
    r.__enter__.return_value = r
    r.status = 200
    r.headers = {"Date": format_datetime(at, usegmt=True), "Age": str(age)}
    r.read.return_value = json.dumps(body).encode()
    return r


@patch("astra.quote_feed._now", return_value=NOW)
@patch("astra.quote_feed._OPEN")
class QuoteFeedTests(unittest.TestCase):
    def test_open_discovery_follows_cursors_without_other_dates(self, get, clock):
        other = dict(MARKET, event_ticker="KXSPOTIFYD-26DEC27", ticker="KXSPOTIFYD-26DEC27-XX")
        get.side_effect = [
            response(dict(markets=[other, dict(MARKET, status="closed")], cursor="a+/=")),
            response(dict(markets=[MARKET], cursor="")),
        ]
        self.assertEqual(feed.discover(NOW.date()), [MARKET])
        request = get.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertTrue(request.full_url.startswith(feed.BASE_URL + "/markets?"))
        self.assertIsNone(request.data)
        self.assertEqual(
            set(k.lower() for k in request.headers), {"accept", "cache-control", "user-agent"}
        )
        query = parse_qs(urlparse(request.full_url).query)
        self.assertEqual(query["cursor"], ["a+/="])
        self.assertEqual(query["series_ticker"], ["KXSPOTIFYD"])
        self.assertEqual(query["status"], ["open"])

    def test_no_phantom_markets_on_broken_pagination(self, get, clock):
        get.return_value = response(dict(markets=[MARKET], cursor="same"))
        with self.assertRaises(feed.FeedError):
            feed.list_open()
        get.return_value = response(dict(markets=[dict(MARKET, event_ticker="KXOTHER")], cursor=""))
        with self.assertRaises(feed.FeedError):
            feed.list_open()
        get.return_value = response(dict(markets=[], cursor=""))
        self.assertEqual(feed.discover("2026-12-26"), [])

    def test_best_no_bid_becomes_yes_ask_with_real_fractional_size(self, get, clock):
        levels = dict(BOOK, no_dollars=[["0.9000", "123.00"], ["0.9580", "0.25"]])
        get.return_value = response(dict(orderbook_fp=levels))
        book = feed.book(TICKER)
        self.assertEqual((book["yes_bid"], book["bid_size"]), (0.03, 12.5))
        self.assertEqual((book["yes_ask"], book["ask_size"]), (0.042, 0.25))
        self.assertEqual(book["quote_at"], NOW.isoformat())
        self.assertTrue(get.call_args.args[0].full_url.endswith(f"/{TICKER}/orderbook?depth=1"))

    def test_no_orderbook_fallback_to_legacy_price_or_missing_depth(self, get, clock):
        for levels in (
            [],
            None,
            [["0.97", "1"]],
            [["0.98", "3"]],
            [["0.80", "0"]],
            [["0.80", "NaN"]],
            [["0.00123", "1"]],
            [[92, 1]],
            [["0.95", "1"]] * 2,
        ):
            with self.subTest(levels=levels):
                get.return_value = response(
                    dict(orderbook_fp=dict(BOOK, no_dollars=levels), yes_ask_dollars="0.04")
                )
                with self.assertRaises(feed.FeedError):
                    feed.book(TICKER)

    def test_clock_cache_and_network_fail_closed(self, get, clock):
        for seconds, age in [(0, 11), (-11, 0), (3, 0)]:
            get.return_value = response(
                dict(orderbook_fp=BOOK), at=NOW + timedelta(seconds=seconds), age=age
            )
            with self.assertRaises(feed.FeedError):
                feed.book(TICKER)
        get.return_value = response(dict(orderbook_fp=BOOK))
        del get.return_value.headers["Date"]
        with self.assertRaises(feed.FeedError):
            feed.book(TICKER)
        get.side_effect = HTTPError("test", 429, "throttled", {}, None)
        with self.assertRaisesRegex(feed.FeedError, "429"):
            feed.list_open()

    def test_fee_override_and_unsupported_type(self, get, clock):
        event = dict(series_ticker="KXSPOTIFYD", event_ticker=EVENT, fee_multiplier_override=1.5)
        get.side_effect = [
            response(dict(series=SERIES)),
            response(dict(event=event)),
            response(dict(series=dict(SERIES, fee_type="flat"))),
        ]
        fee = feed.fees(EVENT)
        self.assertEqual(fee["fee_multiplier"], 1.5)
        self.assertEqual(fee["fee_quantum"], 0.0001)
        with self.assertRaises(feed.FeedError):
            feed.fees()

    def test_archived_settlement_requires_consistent_final_outcome(self, get, clock):
        m = dict(
            MARKET,
            status="finalized",
            settlement_ts="2026-12-26T18:00:00Z",
            close_time="2026-12-26T02:00:00Z",
            result="yes",
            settlement_value_dollars="1.0000",
        )
        get.return_value = response(dict(market=dict(m, status="determined")))
        self.assertIsNone(feed.settlement(TICKER))
        for invalid in [
            dict(ticker="OTHER"),
            dict(result="no"),
            dict(result="scalar"),
            dict(settlement_ts="2026-12-27T00:00:00Z"),
            dict(settlement_ts=None),
        ]:
            get.return_value = response(dict(market=dict(m, **invalid)))
            with self.assertRaises(feed.FeedError):
                feed.settlement(TICKER)
        get.side_effect = [HTTPError("test", 404, "gone", {}, None), response(dict(market=m))]
        self.assertEqual(feed.settlement(TICKER)["settlement_yes"], 1)
        self.assertTrue(get.call_args.args[0].full_url.endswith("/historical/markets/" + TICKER))

    def test_unrelated_market_and_unsafe_paths_make_no_requests(self, get, clock):
        for ticker in ["KXSPOTIFYD2-26DEC26-XYZ", TICKER + "/../portfolio", TICKER + "?x=1"]:
            with self.assertRaises(feed.FeedError):
                feed.book(ticker)
            with self.assertRaises(feed.FeedError):
                feed.settlement(ticker)
        get.assert_not_called()
