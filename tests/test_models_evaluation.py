import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from astra.evaluation import backtest, predict_next_day, score_day
from astra.features import FEATURE_COLUMNS, build_features, next_day_targets
from astra.models import load_model, save_model, train_model
from astra.ranking import assign_ranks
from astra.tuning import tune_configs
from tests.helpers import chart, quick_config


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = chart()
        cls.config = quick_config()
        cls.model = train_model(cls.data, "2025-01-07", cls.config)

    def test_scalers_and_labels_use_only_training_prefix(self):
        training = next_day_targets(
            build_features(self.data[self.data.date <= "2025-01-07"], self.config.features)
        )
        np.testing.assert_allclose(self.model.x_scaler.data_max_, training[FEATURE_COLUMNS].max())
        self.assertEqual(self.model.metadata["last_training_target"], "2025-01-07")
        self.assertEqual(self.model.metadata["last_training_origin"], "2025-01-06")

    def test_future_values_cannot_change_fitted_model(self):
        changed = self.data.copy()
        changed.loc[changed.date > "2025-01-07", "streams"] *= 1000
        second = train_model(changed, "2025-01-07", self.config)
        features = build_features(self.data, self.config.features)
        np.testing.assert_allclose(
            self.model.predict_delta(features), second.predict_delta(features)
        )
        self.assertEqual(
            self.model.metadata["training_data_sha256"], second.metadata["training_data_sha256"]
        )

    def test_artifact_roundtrip_preserves_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            save_model(self.model, path)
            restored = load_model(path)
            features = build_features(self.data, self.config.features)
            np.testing.assert_allclose(
                self.model.predict_delta(features), restored.predict_delta(features)
            )
            with self.assertRaises(FileExistsError):
                save_model(self.model, path)

    def test_overlapping_backtest_and_prediction_refused(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            backtest(self.data, self.model, "2025-01-06")
        with self.assertRaisesRegex(ValueError, "precedes"):
            predict_next_day(self.data, self.model, as_of="2025-01-06")

    def test_backtest_has_exact_requested_origins(self):
        rows, summary = backtest(self.data, self.model, "2025-01-07", "2025-01-10")
        self.assertEqual(len(rows), 4)
        self.assertEqual(summary["days_evaluated"], 4)
        self.assertEqual(rows.iloc[-1].target_date, "2025-01-11")

    def test_missing_dates_reported_not_bridged(self):
        data = self.data[self.data.date != "2025-01-09"]
        _, summary = backtest(data, self.model, "2025-01-07", "2025-01-10")
        self.assertEqual(summary["skipped_origins"], ["2025-01-08", "2025-01-09"])

    def test_forecast_has_no_calibrated_confidence_claim(self):
        result = predict_next_day(self.data, self.model)
        self.assertNotIn("confidence", result)
        self.assertEqual(result.forecast_date.unique().tolist(), ["2025-01-13"])
        self.assertEqual(result.track_id.nunique(), len(result))

    def test_truncated_or_revised_training_history_rejected(self):
        with self.assertRaisesRegex(ValueError, "unchanged training history"):
            predict_next_day(self.data[self.data.date > "2025-01-05"], self.model)
        changed = self.data.copy()
        changed.loc[0, "streams"] += 1
        with self.assertRaisesRegex(ValueError, "unchanged training history"):
            backtest(changed, self.model, "2025-01-07")

    def test_tuning_rebuilds_and_guards_selection_period(self):
        alternate = replace(self.config, features=replace(self.config.features, fft_window_size=2))
        model, history = tune_configs(
            self.data, [self.config, alternate], "2025-01-05", "2025-01-08"
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["days_evaluated"], 3)
        self.assertNotEqual(history[0]["config"], history[1]["config"])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            backtest(self.data, model, "2025-01-07")
        rows, _ = backtest(self.data, model, "2025-01-08", "2025-01-10")
        self.assertEqual(len(rows), 3)

    @unittest.skipUnless(
        os.getenv("ASTRA_TEST_NEURAL") == "1",
        "Enable ASTRA_TEST_NEURAL=1 for TensorFlow integration",
    )
    def test_single_layer_lstm_trains_and_roundtrips(self):
        config = quick_config(
            mode="ensemble", lstm_layers=1, lstm_units=4, lstm_epochs=1, lstm_batch_size=16
        )
        model = train_model(self.data, "2025-01-07", config)
        features = build_features(self.data, config.features)
        predictions = model.predict_delta(features)
        self.assertEqual(predictions.shape, (len(features),))
        self.assertTrue(np.isfinite(predictions).all())
        with tempfile.TemporaryDirectory() as directory:
            save_model(model, directory)
            np.testing.assert_allclose(
                predictions, load_model(directory).predict_delta(features), atol=1e-6
            )


class RankingTests(unittest.TestCase):
    def test_assignment_is_unique_and_bounded(self):
        self.assertEqual(assign_ranks([2, 1, 3], 3), {2: 0, 1: 1, 3: 2})
        assignment = assign_ranks([1, 2], 5)
        self.assertEqual(set(assignment), {1, 2})
        self.assertEqual(len(set(assignment.values())), 2)
        self.assertEqual(assign_ranks([], 5), {})

    def test_invalid_rank_inputs_rejected(self):
        for values, k in (([np.nan], 5), ([1], 0), ([[1]], 1)):
            with self.assertRaises(ValueError):
                assign_ranks(values, k)

    def test_perfect_prediction(self):
        today = chart(1, 3)
        scores = score_day(today, today, today["rank"].to_numpy(), 3)
        self.assertEqual(scores["exact_at_k"], 1)
        self.assertEqual(scores["overlap_at_k"], 1)
        self.assertEqual(scores["censored_mae_at_k"], 0)

    def test_new_entries_count_as_misses_and_exits_are_penalized(self):
        today = chart(1, 3)
        tomorrow = today.copy()
        tomorrow.loc[tomorrow["rank"] == 1, "track_id"] = "new-entry"
        scores = score_day(today, tomorrow, today["rank"].to_numpy(), 3)
        self.assertEqual(scores["top1_hit"], 0)
        self.assertAlmostEqual(scores["overlap_at_k"], 2 / 3)
        self.assertEqual(scores["new_entries_at_k"], 1)
        self.assertEqual(scores["predicted_exits_at_k"], 1)
        self.assertEqual(scores["censored_mae_at_k"], 1)  # (4 - 1) / 3, not zero

    def test_short_candidate_list_does_not_shrink_scoring_denominator(self):
        tomorrow = chart(1, 3)
        today = tomorrow[tomorrow["rank"] == 1]
        scores = score_day(today, tomorrow, [1], 3)
        self.assertAlmostEqual(scores["exact_at_k"], 1 / 3)


class ImportAndCliTests(unittest.TestCase):
    def test_import_has_no_prompt_or_heavy_optional_imports(self):
        code = (
            "import astra, astra.cli, sys; "
            "assert not any(m in sys.modules for m in ['tensorflow','pymongo','PyQt5','docx'])"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_cli_end_to_end(self):
        import io
        import json
        from contextlib import redirect_stdout

        from astra.cli import main

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory)
            chart().to_csv(path / "data.csv", index=False)
            (path / "config.json").write_text(json.dumps(quick_config().to_dict()))
            common = ["--data", str(path / "data.csv")]
            self.assertEqual(
                main(
                    [
                        "train",
                        *common,
                        "--train-through",
                        "2025-01-07",
                        "--config",
                        str(path / "config.json"),
                        "--output",
                        str(path / "model"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "predict",
                        *common,
                        "--model",
                        str(path / "model"),
                        "--output",
                        str(path / "forecast.csv"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "backtest",
                        *common,
                        "--model",
                        str(path / "model"),
                        "--start",
                        "2025-01-07",
                        "--output",
                        str(path / "evaluation.csv"),
                    ]
                ),
                0,
            )
            self.assertTrue((path / "evaluation.summary.json").exists())
            self.assertEqual(len(pd.read_csv(path / "forecast.csv")), 5)
