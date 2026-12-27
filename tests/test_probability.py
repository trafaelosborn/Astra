import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from astra.kalshi import candle_quote_rows, fetch_candles
from astra.paper import fee_for_trade, run_paper_replay, validate_quotes
from astra.probability import (
    OTHER,
    VARIANTS,
    calibrate,
    candidate_table,
    fit_probability,
    forecast_probabilities,
    load_probability,
    paired_contrasts,
    run_ablation,
    save_probability,
    signal_features,
)
from tests.helpers import chart

CUTS = ("2025-01-08", "2025-01-12", "2025-01-16", "2025-01-20")


def credits(frame):
    return (
        frame[["track_id", "artist_names"]]
        .drop_duplicates()
        .rename(columns={"artist_names": "artist_id"})
    )


class ProbabilityTests(unittest.TestCase):
    def test_original_hype_cap_math_and_prefix_causality(self):
        data = chart(20, 8)
        cutoff = pd.Timestamp("2025-01-12")
        prefix = signal_features(data[data.date <= cutoff])
        full = signal_features(data)
        np.testing.assert_allclose(
            full.weighted_velocity,
            np.sign(full.linear_velocity)
            * 50
            * np.log1p(np.abs(full.linear_velocity))
            / np.log1p(50),
        )
        assert_frame_equal(prefix, full[full.date <= cutoff].reset_index(drop=True))
        self.assertNotIn("linear_velocity", VARIANTS["full_wave"])
        self.assertEqual(
            set(VARIANTS["full_wave"]) - set(VARIANTS["full_wave_linear"]), {"weighted_velocity"}
        )

    def test_new_winner_other_and_missing_day(self):
        data = chart(5, 3)
        replaced = (data.date == "2025-01-02") & data["rank"].eq(1)
        data.loc[replaced, ["track_id", "track_name"]] = ["new", "new"]
        data = data[data.date != "2025-01-04"]
        table = candidate_table(data)
        first = table[table.origin == "2025-01-01"]
        self.assertEqual(first.loc[first.observed_yes.eq(1), "candidate_id"].item(), OTHER)
        self.assertNotIn(pd.Timestamp("2025-01-03"), set(table.origin))
        self.assertTrue(table.groupby("origin").observed_yes.sum().eq(1).all())

    def test_artist_multi_credit_and_horizon_labels(self):
        data = chart(8, 3)
        mapping = credits(data)
        first = data[data.date == "2025-01-02"].query("rank == 1").track_id.item()
        mapping = pd.concat(
            [mapping, pd.DataFrame({"track_id": [first], "artist_id": ["featured"]})],
            ignore_index=True,
        )
        table = candidate_table(data, "artist_any_day", (1, 3), mapping)
        rows = table[(table.origin == "2025-01-01") & (table.horizon_days == 3)]
        self.assertEqual(rows.loc[rows.candidate_id.eq("featured"), "observed_yes"].item(), 1)
        self.assertGreater(rows.observed_yes.sum(), 1)
        self.assertEqual(rows.target_end.iloc[0], pd.Timestamp("2025-01-04"))
        with self.assertRaisesRegex(ValueError, "Missing explicit"):
            candidate_table(data, "artist_any_day", (1,), mapping[mapping.track_id != first])
        missing = data[data.date != "2025-01-03"]
        windows = candidate_table(missing, "artist_any_day", (3,), mapping)
        self.assertNotIn(pd.Timestamp("2025-01-01"), set(windows.origin))

    def test_ablation_selection_invariant_to_test_data(self):
        data = chart(20, 5)
        best, predictions, scores, report = run_ablation(
            data, "demo", *CUTS, families=("linear",), data_kind="synthetic"
        )
        altered = data.copy()
        changed = altered.date > CUTS[2]
        altered.loc[changed, "rank"] = 6 - altered.loc[changed, "rank"]
        altered.loc[changed, "streams"] *= 2
        _, _, _, second = run_ablation(
            altered, "demo", *CUTS, families=("linear",), data_kind="synthetic"
        )
        self.assertEqual(report["selected"], second["selected"])
        self.assertEqual(
            [i["validation"] for i in report["candidates"]],
            [i["validation"] for i in second["candidates"]],
        )
        self.assertTrue(predictions.target_start.gt(pd.Timestamp(CUTS[2])).all())
        np.testing.assert_allclose(predictions.groupby(["model", "origin"]).probability.sum(), 1)
        self.assertEqual(set(predictions.data_kind), {"synthetic"})
        self.assertTrue(report["paired_test_contrasts"])
        self.assertTrue(all(x["interval_95"] is None for x in report["paired_test_contrasts"]))
        self.assertEqual(len(scores), 4 * 10)
        with tempfile.TemporaryDirectory() as d:
            save_probability(best, d)
            loaded = load_probability(d)
            assert_frame_equal(
                forecast_probabilities(data, best), forecast_probabilities(data, loaded)
            )
            with self.assertRaisesRegex(ValueError, "precedes selection"):
                forecast_probabilities(data, loaded, "2025-01-15")
            revised = data.copy()
            revised.loc[revised.date == CUTS[2], "streams"] += 1
            with self.assertRaisesRegex(ValueError, "unchanged selection"):
                forecast_probabilities(revised, loaded)

    def test_artist_scope_split_and_credits_fingerprint(self):
        data = chart(25, 5)
        mapping = credits(data)
        best, preds, _, report = run_ablation(
            data,
            "demo",
            "2025-01-08",
            "2025-01-13",
            "2025-01-18",
            "2025-01-25",
            scope="artist_any_day",
            horizons=(1, 3),
            credits=mapping,
            families=("linear",),
        )
        self.assertTrue(preds.origin.ge(pd.Timestamp("2025-01-18")).all())
        self.assertEqual(set(preds.horizon_days), {1, 3})
        self.assertIn("unrepresented_artist_wins", report["candidates"][0]["test"])
        self.assertTrue(preds.probability.between(0, 1).all())
        changed = mapping.copy()
        changed.loc[0, "artist_id"] = "changed credit"
        with self.assertRaisesRegex(ValueError, "credits changed"):
            forecast_probabilities(data, best, credits=changed)
        self.assertEqual(
            set(forecast_probabilities(data, best, credits=mapping).horizon_days), {1, 3}
        )

    def test_xgb_roundtrip_and_calibration(self):
        data = chart(16, 4)
        rows = candidate_table(data)
        train, cal = rows[rows.target_end <= "2025-01-08"], rows[rows.origin >= "2025-01-08"]
        model = calibrate(fit_probability(train, "full_wave", "xgb", "track_next_day"), cal)
        with tempfile.TemporaryDirectory() as directory:
            save_probability(model, directory)
            np.testing.assert_allclose(
                model.probabilities(cal), load_probability(directory).probabilities(cal)
            )
        self.assertGreater(model.calibration["slope"], 0)

    def test_block_bootstrap_only_with_enough_contiguous_days(self):
        days = pd.date_range("2025-01-01", periods=40)
        rows = pd.concat(
            [
                pd.DataFrame({"origin": days, "model": "linear:full_wave", "log_loss": 0.8}),
                pd.DataFrame({"origin": days, "model": "baseline:persistence", "log_loss": 1.0}),
            ]
        )
        record = paired_contrasts(rows, (1,))[0]
        self.assertAlmostEqual(record["mean_log_loss_improvement"], 0.2)
        np.testing.assert_allclose(record["interval_95"], [0.2, 0.2])


def quote_fixture():
    q = {
        "scope": "track_next_day",
        "chart_market": "demo",
        "data_kind": "synthetic",
        "origin": "2025-01-01",
        "target_start": "2025-01-02",
        "target_end": "2025-01-02",
        "candidate_id": "track",
        "ticker": "FAKE",
        "quote_at": "2025-01-02T12:00:00Z",
        "chart_available_at": "2025-01-02T10:00:00Z",
        "market_open_at": "2025-01-01T10:00:00Z",
        "market_close_at": "2025-01-03T00:00:00Z",
        "outcome_known_at": "2025-01-03T10:00:00Z",
        "settled_at": "2025-01-03T11:00:00Z",
        "contract_start": "2025-01-02",
        "contract_end": "2025-01-02",
        "mapping_verified": True,
        "prior_condition_clear": True,
        "quote_source": "synthetic",
        "yes_bid": 0.03,
        "yes_ask": 0.04,
        "ask_size": 100,
        "fee_multiplier": 1,
        "fee_quantum": 0.01,
        "settlement_yes": 1,
    }
    f = {
        key: q[key]
        for key in (
            "scope",
            "chart_market",
            "data_kind",
            "origin",
            "target_start",
            "target_end",
            "candidate_id",
        )
    }
    return q, dict(f, model="linear:full_wave", probability=0.17, observed_yes=1)


def full_forecasts(*rows):
    other = dict(
        rows[0],
        candidate_id=OTHER,
        probability=1 - sum(row["probability"] for row in rows),
        observed_yes=1 - sum(row["observed_yes"] for row in rows),
    )
    return pd.DataFrame([*rows, other])


class PaperTests(unittest.TestCase):
    def test_four_cent_trade_fee_and_replay(self):
        quote, forecast = quote_fixture()
        ledger, report = run_paper_replay(full_forecasts(forecast), pd.DataFrame([quote]))
        self.assertEqual(ledger.contracts.item(), 23)
        self.assertAlmostEqual(float(ledger.total_cost.item()), 0.99)
        self.assertAlmostEqual(report["models"][0]["net_profit"], 22.01)
        self.assertEqual(str(fee_for_trade(23, "0.04")), "0.07")

    def test_cash_not_credited_until_settlement_and_no_double_entry(self):
        quote, forecast = quote_fixture()
        second = dict(
            quote, ticker="OTHER_FAKE", candidate_id="another", quote_at="2025-01-02T13:00:00Z"
        )
        another = dict(forecast, candidate_id="another", observed_yes=0)
        second["settlement_yes"] = 0
        repeat = dict(quote, quote_at="2025-01-02T14:00:00Z")
        ledger, summary = run_paper_replay(
            full_forecasts(forecast, another),
            pd.DataFrame([quote, second, repeat]),
            initial_cash=1,
            max_cost=1,
            max_open_cost=1,
        )
        self.assertEqual(len(ledger), 1)
        self.assertEqual(summary["models"][0]["skipped"]["insufficient_budget_or_depth"], 1)
        self.assertEqual(summary["models"][0]["skipped"]["already_entered"], 1)

    def test_outcome_mismatch_post_outcome_quote_wrong_window_refused(self):
        quote, forecast = quote_fixture()
        with self.assertRaisesRegex(ValueError, "conflicts with exchange"):
            run_paper_replay(full_forecasts(dict(forecast, observed_yes=0)), pd.DataFrame([quote]))
        for change in [
            {"quote_at": "2025-01-03T10:01:00Z"},
            {"chart_available_at": "2025-01-02T13:00:00Z"},
            {"contract_end": "2025-01-03"},
            {"chart_available_at": "2025-01-01T13:00:00Z"},
            {"mapping_verified": False},
            {"prior_condition_clear": False},
            {"scope": "artist_any_day", "target_end": "2025-01-04"},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_quotes(pd.DataFrame([dict(quote, **change)]))

    def test_candle_quote_requires_explicit_indicative_and_only_one_contract(self):
        quote, forecast = quote_fixture()
        quote.update(data_kind="observed", quote_source="candle_close", ask_size=None)
        forecast["data_kind"] = "observed"
        with self.assertRaisesRegex(ValueError, "indicative"):
            run_paper_replay(full_forecasts(forecast), pd.DataFrame([quote]))
        ledger, report = run_paper_replay(
            full_forecasts(forecast), pd.DataFrame([quote]), allow_indicative=True
        )
        self.assertEqual(ledger.contracts.item(), 1)
        self.assertTrue(report["indicative_fills"])

    def test_no_exact_market_identity_match_is_refused(self):
        quote, forecast = quote_fixture()
        forecast["chart_market"] = "different"
        with self.assertRaisesRegex(ValueError, "No exact"):
            run_paper_replay(full_forecasts(forecast), pd.DataFrame([quote]))


class KalshiReadOnlyTests(unittest.TestCase):
    @patch("astra.kalshi._get")
    def test_public_archive_candle_conversion(self, get):
        get.side_effect = [
            {"market": {"ticker": "KXTEST", "result": "yes"}},
            {
                "ticker": "KXTEST",
                "candlesticks": [
                    {
                        "end_period_ts": 1735776000,
                        "yes_bid": {"close": "0.03"},
                        "yes_ask": {"close": "0.04"},
                    }
                ],
            },
        ]
        archive = fetch_candles("KXTEST", "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z")
        rows = candle_quote_rows(archive)
        self.assertEqual(rows.yes_ask.item(), "0.04")
        self.assertIsNone(rows.ask_size.item())
        self.assertEqual(rows.quote_source.item(), "candle_close")
        self.assertTrue(get.call_args_list[0].args[0].startswith("/historical/markets/"))
