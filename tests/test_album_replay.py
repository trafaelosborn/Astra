"""Offline controls for announcement/market alignment."""

import unittest
from types import SimpleNamespace

import pandas as pd

from examples.album_study.replay import first_usable, identity, match, rule_ok, window


class AlbumReplayTests(unittest.TestCase):
    def test_windows_never_backdate_evidence(self):
        target = pd.Timestamp("2025-05-16")
        chart = pd.Timestamp("2025-05-15 22:20:00Z")
        latest = pd.Timestamp("2025-05-15 23:29:03Z")
        start, cutoff, step = window(target, chart, latest, 2)
        self.assertEqual(start, pd.Timestamp("2025-05-15 23:31:00Z"))
        self.assertEqual(cutoff, pd.Timestamp("2025-05-16 00:00:00Z"))
        self.assertEqual(step, 1)
        begin, end, _ = window(target, chart, latest, 2, True)
        self.assertEqual(begin, pd.Timestamp("2025-05-16 00:01:00Z"))
        self.assertEqual(end, pd.Timestamp("2025-05-16 04:00:00Z"))
        after = pd.Timestamp("2025-05-16 04:04:00Z")
        self.assertGreater(window(target, after, latest, 2, True)[0], end)

    def test_title_credit_and_rule_date(self):
        row = SimpleNamespace(candidate_id="release:abc", title="Signal", artist="Lead, Guest")
        market = {
            "yes_sub_title": "Signal (with Guest)",
            "subtitle": ":: Lead",
            "market_type": "binary",
            "rules_primary": "If Signal is #1 on the Daily Top Songs USA chart on the chart dated May 16, 2025, then the market resolves to Yes.",
        }
        self.assertEqual(match([(row, identity(row))], market), [row])
        self.assertTrue(rule_ok(market, pd.Timestamp("2025-05-16")))
        self.assertFalse(rule_ok(market, pd.Timestamp("2025-05-15")))
        market["subtitle"] = ":: Different"
        self.assertFalse(match([(row, identity(row))], market))
        solo = SimpleNamespace(candidate_id="release:def", title="Signal", artist="Guest")
        market["subtitle"] = ":: Guest"
        self.assertEqual(match([(r, identity(r)) for r in (row, solo)], market), [solo])

    def test_unavailable_or_late_ask_is_never_used(self):
        start = pd.Timestamp("2025-05-16 00:20:00Z")
        end = pd.Timestamp("2025-05-16 04:00:00Z")

        def candle(at, bid, ask):
            return {
                "end_period_ts": int(at.timestamp()),
                "yes_bid": {"close": bid},
                "yes_ask": {"close": ask},
            }

        data = {
            "candlesticks": [
                candle(start - pd.Timedelta(minutes=1), 0.1, 0.2),
                candle(start, 0.2, 1),
                candle(start, 0.7, 0.6),
                candle(start, 0.5, 0.5),
                candle(end, 0.6, 0.7),
            ]
        }
        self.assertIsNone(first_usable(data, start, end))
        data["candlesticks"].extend(
            [candle(start + pd.Timedelta(minutes=2), 0.6, 0.7), candle(start, 0, 0.8)]
        )
        self.assertEqual(first_usable(data, start, end), (start, 0, 0.8))
