import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from astra.retention import (
    OUTPUT,
    apply_calibration,
    calibrate,
    features,
    metrics,
    run,
    with_labels,
)
from tests.helpers import chart
from tests.test_transition import fixture


class RetentionTests(unittest.TestCase):
    def test_features_do_not_require_an_outcome_or_future_metadata(self):
        raw = chart(days=16, tracks=7)
        day = pd.Timestamp("2025-01-12")
        prefix = raw[raw.date.le(day)]
        for horizon in (1, 2):
            full = features(raw, horizon)
            past = features(prefix, horizon)
            pd.testing.assert_frame_equal(past, full[full.origin.le(day)])
            self.assertEqual(past.target.max(), day + pd.Timedelta(days=horizon))
            t = past.loc[past.origin.eq(day)].iloc[0]
            series = raw[raw.track_id.eq(t.candidate_id)].set_index("date").streams
            self.assertAlmostEqual(
                t.weekly_7,
                np.log(
                    series[t.target - pd.Timedelta(days=7)] / series[day - pd.Timedelta(days=7)]
                ),
            )

    def test_exits_differ_from_missing_charts(self):
        r = fixture()
        x = with_labels(features(r, 1), r)
        exit_day = pd.Timestamp("2025-01-04")
        gone = x[x.target.eq(exit_day) & x.candidate_id.eq("C")]
        self.assertTrue(gone.actual.isna().all())
        self.assertEqual(metrics(gone), {"eligible": 1, "observed": 0})
        self.assertAlmostEqual(
            gone.growth.item(), np.log(gone.chart_floor.item() / gone.current_streams.item())
        )
        r = r[r.date.ne(exit_day)]
        x = with_labels(features(r, 1), r)
        self.assertTrue(x.loc[x.target.eq(exit_day), "growth"].isna().all())
        self.assertTrue(x.loc[x.origin.eq("2025-01-05"), "change_1"].isna().all())

    def test_calibration_rejects_overlaps_and_estimates_shared_shock(self):
        f = pd.DataFrame(
            {
                "target": pd.date_range("2024-01-01", periods=14).repeat(7),
                "rank": np.tile(np.arange(1, 8), 14),
                "mu": 13.0,
                "sigma": 0.2,
                "actual": np.exp(13 + np.repeat(np.linspace(-0.08, 0.08, 14), 7)),
            }
        )
        cal = calibrate(f)
        out = apply_calibration(f, cal)
        self.assertTrue((out.sigma > out.shared).all())
        self.assertTrue((out.shared > 0).all())
        for d in ("2023-12-31", "2024-07-01"):
            f.loc[0, "target"] = pd.Timestamp(d)
            with self.assertRaises(ValueError):
                calibrate(f)

    def test_two_day_calibration_frozen_before_first_validation_origin(self):
        raw = chart(days=47, tracks=7)
        dates = ("2025-01-25", "2025-02-04", "2025-02-10", "2025-02-16")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                run(raw, 2, p, cutoffs=dates[::-1])
            forecasts = run(raw, 2, p, cutoffs=dates)
            report = json.loads((p / "existing-summary.json").read_text())
            self.assertEqual(list(forecasts), OUTPUT)
            self.assertEqual(report["first_cal_target"], "2025-01-27")
            self.assertEqual(report["last_cal_target"], "2025-02-03")
            first = forecasts.origin.min()
            self.assertEqual(first, pd.Timestamp("2025-02-03"))
            truncated = run(raw[raw.date.le(first)], 2, p, cutoffs=dates)
            pd.testing.assert_frame_equal(truncated, forecasts[forecasts.origin.eq(first)])
