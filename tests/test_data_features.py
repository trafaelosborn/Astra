import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from astra.config import Config, FeatureConfig, ModelConfig
from astra.data import normalize_chart, read_chart_csv, records_to_chart
from astra.features import FEATURE_COLUMNS, build_features, next_day_targets
from tests.helpers import chart


class DataTests(unittest.TestCase):
    def test_exact_duplicate_is_idempotent(self):
        data = chart()
        assert_frame_equal(normalize_chart(pd.concat([data, data])), data)

    def test_conflicting_observation_rejected(self):
        data = chart()
        conflict = data.iloc[:1].copy()
        conflict["streams"] += 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            normalize_chart(pd.concat([data, conflict]))

    def test_same_title_different_artist_has_distinct_identity(self):
        data = chart(2, 2).drop(columns="track_id")
        data["track_name"] = "Same title"
        self.assertEqual(normalize_chart(data)["track_id"].nunique(), 2)

    def test_invalid_input_rejected(self):
        for column, value in (
            ("streams", -1),
            ("streams", np.inf),
            ("rank", 1.5),
            ("date", "not-a-date"),
            ("artist_names", None),
            ("track_id", ""),
        ):
            with self.subTest(column=column, value=value):
                data = chart().astype({column: "object"})
                data.loc[0, column] = value
                with self.assertRaises((ValueError, TypeError)):
                    normalize_chart(data)

    def test_incomplete_chart_rejected(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            normalize_chart(chart().query("rank != 2"))

    def test_dated_daily_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "regional-us-daily-2025-01-01.csv"
            chart(1).drop(columns="date").to_csv(path, index=False)
            self.assertEqual(read_chart_csv(path)["date"].iloc[0], pd.Timestamp("2025-01-01"))

    def test_legacy_mongo_schema(self):
        records = [
            {
                "track_name": "A",
                "artist_names": ["Artist", "Guest"],
                "peak_rank": 1,
                "history": [
                    {"date": "2025-01-01", "rank": 1, "streams": 50},
                    {"date": "2025-01-02", "rank": 1, "streams": 60},
                ],
            }
        ]
        result = records_to_chart(records)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["artist_names"].iloc[0], "Artist, Guest")
        bounded = records_to_chart(records, since="2025-01-02", until="2025-01-02")
        self.assertEqual(len(bounded), 1)

    def test_config_rejects_invalid_values_and_unknown_keys(self):
        for kwargs in (
            {"fft_window_size": 0},
            {"hype_cap": float("nan")},
            {"fft_window": "mystery"},
        ):
            with self.assertRaises(ValueError):
                FeatureConfig(**kwargs)
        with self.assertRaises(ValueError):
            ModelConfig(ensemble_ratio=2)
        with self.assertRaises(ValueError):
            Config.from_dict({"unused": 1})


class FeatureTests(unittest.TestCase):
    def test_appending_future_cannot_change_past_features(self):
        data = chart()
        cutoff = pd.Timestamp("2025-01-07")
        prefix = build_features(data[data.date <= cutoff])
        data.loc[data.date > cutoff, "streams"] *= 10000
        full = build_features(data)
        assert_frame_equal(prefix, full[full.date <= cutoff].reset_index(drop=True))

    def test_features_ignore_input_order(self):
        data = chart()
        assert_frame_equal(
            build_features(data), build_features(data.sample(frac=1, random_state=9))
        )

    def test_peak_and_tenure_derived_from_observed_history(self):
        data = chart()
        data["peak_rank"], data["days_on_chart"] = -100, 9999
        result = build_features(data)
        first = result.groupby("track_id").head(1)
        np.testing.assert_array_equal(first["peak_rank"], first["rank"])
        self.assertTrue(first["days_on_chart"].eq(1).all())
        self.assertTrue(np.isfinite(result[FEATURE_COLUMNS]).all().all())

    def test_no_label_bridges_missing_calendar_day(self):
        data = chart()
        data = data[data.date != pd.Timestamp("2025-01-06")]
        targets = next_day_targets(build_features(data))
        self.assertFalse(targets["date"].eq(pd.Timestamp("2025-01-05")).any())
        self.assertTrue((targets.target_date - targets.date).eq(pd.Timedelta(days=1)).all())

    def test_rolling_rank_matches_hand_calculation(self):
        data = build_features(chart(3, 3))
        track = data[data.track_name == "Song 0"]
        np.testing.assert_allclose(track["rank_moving_avg"], [1, 1.5, 2])
