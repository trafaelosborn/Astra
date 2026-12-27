import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from astra import forward_prior
from astra.evolution import candidate_features
from astra.release_risk import label_days
from astra.transition import CHALLENGER, DAY, augment_context
from tests.test_transition import fixture


class ForwardPriorTests(unittest.TestCase):
    def test_last_origin_matches_historical_features_without_labels(self):
        raw = fixture()
        batch, days = augment_context(candidate_features(raw), raw)
        for origin in days.origin:
            prefix = raw[raw.date.le(origin)]
            rows, day = augment_context(candidate_features(prefix, forward=True), prefix)
            self.assertTrue(rows[["y", "winner"]].isna().all().all())
            self.assertTrue(day[["change", "unknown"]].isna().all().all())
            cols = ["track_id", "origin", "target", *CHALLENGER]
            pd.testing.assert_frame_equal(
                rows[cols], batch.loc[batch.origin.eq(origin), cols].reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(
                day[DAY], days.loc[days.origin.eq(origin), DAY].reset_index(drop=True)
            )

    def test_native_roundtrip_unknown_mass_and_integrity(self):
        # Both train and calibration need a named challenger win.
        earlier = fixture()
        earlier["date"] = earlier.date - pd.Timestamp("2025-01-01") + pd.Timestamp("2023-12-26")
        later = fixture()
        later["date"] = later.date - pd.Timestamp("2025-01-01") + pd.Timestamp("2024-01-01")
        raw = pd.concat([earlier, later], ignore_index=True)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            pool, days = augment_context(candidate_features(raw), raw)
            info = forward_prior._fit(pool, days, label_days(raw), folder)
            info["fit_chart_sha256"] = forward_prior.FIT_SHA256
            data = json.dumps(info).encode()
            manifest = folder / "prior.json"
            manifest.write_bytes(data)
            with patch.object(forward_prior, "PRIOR_SHA256", hashlib.sha256(data).hexdigest()):
                for date, stratum in (("2025-01-02", "friday"), ("2025-01-04", "other")):
                    prefix = fixture().loc[lambda r: r.date.le(date)]
                    out = forward_prior.predict(prefix, folder)
                    self.assertEqual(out.columns.tolist(), [*forward_prior.OUTPUT, "probability"])
                    self.assertTrue(out.target.eq(pd.Timestamp(date) + pd.Timedelta(days=1)).all())
                    self.assertAlmostEqual(out.probability.sum(), 1)
                    self.assertTrue(np.isfinite(out.probability).all())
                    h = 1 - out.loc[out.is_leader.eq(1), "probability"].item()
                    u = out.loc[out.is_other.eq(1), "probability"].item() / h
                    self.assertAlmostEqual(u, info["conditional_unseen"][stratum])
                (folder / "hazard.ubj").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "hazard checksum"):
                    forward_prior.predict(prefix, folder)
                manifest.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "manifest checksum"):
                    forward_prior.predict(prefix, folder)

    def test_rejects_in_sample_scoring_and_wrong_training_archive(self):
        raw = fixture()
        raw["date"] = raw.date - pd.Timedelta(days=365)
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "selection"):
                forward_prior.predict(raw, temp)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                forward_prior.freeze(raw, temp)
            self.assertEqual(list(Path(temp).iterdir()), [])
