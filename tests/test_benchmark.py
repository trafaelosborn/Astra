import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from astra.benchmark import run_benchmark
from astra.config import Config, FeatureConfig, ModelConfig
from astra.evaluation import backtest, predict_next_day
from astra.features import MARKET_FEATURE_COLUMNS, build_features, censored_next_day_targets
from astra.models import load_model, save_model, train_model
from astra.ranking import assign_ranks
from tests.helpers import chart, quick_config


def market_config(**overrides):
    return Config(
        FeatureConfig(profile="market"),
        ModelConfig(n_estimators=5, max_depth=2, threads=1, **overrides),
    )


class MarketFeatureTests(unittest.TestCase):
    def test_market_features_are_causal_and_order_independent(self):
        data = chart()
        config = FeatureConfig(profile="market")
        cutoff = pd.Timestamp("2025-01-07")
        prefix = build_features(data[data.date <= cutoff], config)
        changed = data.copy()
        changed.loc[changed.date > cutoff, "streams"] *= 10000
        full = build_features(changed.sample(frac=1, random_state=7), config)
        assert_frame_equal(prefix, full[full.date <= cutoff].reset_index(drop=True))

    def test_market_gaps_and_streak_reset(self):
        data = chart(5, 3)
        gap = (data.track_name == "Song 0") & (data.date == "2025-01-02")
        day = data.loc[gap, "date"].iloc[0]
        # Swap out a track without creating an invalid daily chart.
        data.loc[gap, ["track_id", "track_name"]] = ["replacement", "Replacement"]
        result = build_features(data, FeatureConfig(profile="market"))
        returned = result[
            (result.track_name == "Song 0") & (result.date == day + pd.Timedelta(days=1))
        ].iloc[0]
        self.assertEqual(returned.streak, 1)
        self.assertEqual(returned.rank_delta_1, 0)
        self.assertEqual(returned.share_delta_3, 0)
        self.assertEqual(returned.observed_tenure, 2)
        first = result[result.date == result.date.min()].sort_values("rank")
        expected = np.log1p(first.streams.to_numpy())
        np.testing.assert_allclose(
            first.log_gap_above, [0, expected[0] - expected[1], expected[1] - expected[2]]
        )

    def test_zero_streams_and_tiny_charts(self):
        data = chart(3, 1)
        data["streams"] = 0
        result = build_features(data, FeatureConfig(profile="market"))
        self.assertTrue(np.isfinite(result[MARKET_FEATURE_COLUMNS].to_numpy()).all())


class CensoringTests(unittest.TestCase):
    def test_departure_is_censored_and_missing_day_not_labeled(self):
        data = chart(5, 3)
        replacing = (data.date == "2025-01-02") & (data.track_name == "Song 0")
        data.loc[replacing, ["track_id", "track_name"]] = ["replacement", "Replacement"]
        data = data[data.date != "2025-01-04"]
        result = censored_next_day_targets(build_features(data, FeatureConfig(profile="market")))
        departed = result[(result.track_name == "Song 0") & (result.date == "2025-01-01")].iloc[0]
        self.assertTrue(departed.departed)
        self.assertEqual(departed.next_rank, 4)
        self.assertEqual(departed.delta_rank, 3)
        self.assertFalse(result.date.isin(pd.to_datetime(["2025-01-03", "2025-01-05"])).any())
        self.assertTrue((result.target_date - result.date).eq(pd.Timedelta(days=1)).all())

    def test_censored_target_retains_large_changes(self):
        data = chart(2, 20)
        result = censored_next_day_targets(data)
        self.assertEqual(result.delta_rank.min(), -19)

    def test_ordered_assignment_respects_score_order_and_ties(self):
        self.assertEqual(assign_ranks([-4, 1, 2], 2, "ordered", [3, 1, 2]), {1: 0, 2: 1})
        self.assertEqual(assign_ranks([1, 1, 1], 2, "ordered", [3, 1, 2]), {1: 1, 2: 2})


class ModernModelTests(unittest.TestCase):
    def test_modern_model_and_baselines_roundtrip(self):
        data = chart()
        for mode in ("xgb", "persistence", "momentum"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                config = market_config(mode=mode, target="censored", assignment="ordered")
                model = train_model(data, "2025-01-07", config)
                if mode == "xgb":
                    self.assertEqual(model.metadata["training_rows"], 30)
                    self.assertEqual(model.metadata["last_training_target"], "2025-01-07")
                else:
                    self.assertIsNone(model.xgb)
                    self.assertEqual(model.metadata["training_rows"], 0)
                save_model(model, directory)
                restored = load_model(directory)
                assert_frame_equal(predict_next_day(data, model), predict_next_day(data, restored))
                if mode == "persistence":
                    self.assertEqual(
                        predict_next_day(data, restored).current_rank.tolist(), [1, 2, 3, 4, 5]
                    )

    def test_legacy_v1_manifest_loads(self):
        data = chart()
        model = train_model(data, "2025-01-07", quick_config())
        with tempfile.TemporaryDirectory() as directory:
            save_model(model, directory)
            path = Path(directory) / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["metadata"]["format_version"] = 1
            for key in ("target", "assignment", "prediction_weight"):
                del manifest["config"]["model"][key]
            del manifest["config"]["features"]["profile"]
            path.write_text(json.dumps(manifest))
            assert_frame_equal(
                predict_next_day(data, model), predict_next_day(data, load_model(directory))
            )

    def test_training_counts_departures_inside_cutoff(self):
        data = chart()
        mask = (data.date == "2025-01-05") & (data.track_name == "Song 0")
        data.loc[mask, ["track_id", "track_name"]] = ["replacement", "Replacement"]
        bundle = train_model(data, "2025-01-07", market_config(target="censored"))
        self.assertEqual(bundle.metadata["training_departures"], 2)
        self.assertEqual(bundle.metadata["training_rows"], 30)

    def test_modern_model_future_invariance(self):
        data = chart()
        config = market_config(target="censored", assignment="ordered")
        model = train_model(data, "2025-01-07", config)
        changed = data.copy()
        changed.loc[changed.date > "2025-01-07", "streams"] *= 500
        other = train_model(changed, "2025-01-07", config)
        features = build_features(data, config.features)
        np.testing.assert_allclose(model.predict_delta(features), other.predict_delta(features))


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_selection_cannot_see_test_dates_and_checks_history(self):
        data = chart(12)
        persist = market_config(mode="persistence", assignment="ordered")
        model_config = market_config(target="censored", assignment="ordered")
        candidates = [("persistence", persist), ("market_xgb", model_config)]
        with patch("astra.benchmark.benchmark_candidates", return_value=candidates):
            model, rows, report = run_benchmark(data, "2025-01-05", "2025-01-08", "2025-01-12")
            changed = data.copy()
            mask = changed.date > "2025-01-08"
            changed.loc[mask, "rank"] = 6 - changed.loc[mask, "rank"]
            changed.loc[mask, "streams"] *= 100
            _, _, second = run_benchmark(changed, "2025-01-05", "2025-01-08", "2025-01-12")
        self.assertEqual(report["validation_candidates"], second["validation_candidates"])
        self.assertEqual(report["selected_candidate"], second["selected_candidate"])
        self.assertEqual(
            rows.date_t.tolist(), ["2025-01-08", "2025-01-09", "2025-01-10", "2025-01-11"]
        )
        self.assertIn("legacy_censored_mae_at_k", rows)
        self.assertEqual(model.metadata["selection_through"], "2025-01-08")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            backtest(data, model, "2025-01-07")
        revised = data.copy()
        revised.loc[revised.date == "2025-01-07", "streams"] *= 2
        with self.assertRaisesRegex(ValueError, "configuration-selection history"):
            predict_next_day(revised, model)

    def test_invalid_or_unobserved_cutoff_rejected(self):
        data = chart()
        with self.assertRaisesRegex(ValueError, "Require train-through"):
            run_benchmark(data, "2025-01-05", "2025-01-05", "2025-01-10")
        with self.assertRaisesRegex(ValueError, "observations"):
            run_benchmark(data, "2025-01-05", "2025-01-08", "2025-01-13")

    def test_ties_prefer_persistence(self):
        data = chart(10, 1)
        config = market_config(mode="persistence", assignment="ordered")
        with patch(
            "astra.benchmark.benchmark_candidates",
            return_value=[("persistence", config), ("equivalent", replace(config))],
        ):
            _, _, report = run_benchmark(data, "2025-01-04", "2025-01-07", "2025-01-10")
        self.assertEqual(report["selected_candidate"], "persistence")
