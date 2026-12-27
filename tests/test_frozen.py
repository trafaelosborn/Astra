import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from astra import forward_prior, frozen
from astra.data import read_chart_csv

ROOT = Path(__file__).resolve().parents[1] / "data"
BUNDLE = ROOT / "forward/frozen"
CHART = ROOT / "user-archive/mongo-us-complete.csv"
CATALOG = ROOT / "album-study/h1/candidates.csv.gz"
ARCHIVE = ROOT / "volume/h1/forecasts.csv.gz"


class FrozenTests(unittest.TestCase):
    def test_unknown_artifacts_fail_before_native_load(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(frozen.XGBRegressor, "load_model") as loader,
        ):
            (Path(tmp) / "volume.ubj").write_bytes(b"x")
            (Path(tmp) / "volume.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                frozen._load(tmp)
            loader.assert_not_called()

    def test_announcement_boundary_and_restricted_fields(self):
        origin = pd.Timestamp("2025-01-02")
        catalog = pd.DataFrame(
            [
                dict(
                    candidate_id="a",
                    title="A",
                    artist="Artist",
                    kind="single",
                    position=1,
                    matched_rank=1,
                    score_log=200,
                    known_at="2025-01-02T23:59Z",
                )
            ]
        )
        day = frozen._catalog(catalog, origin)
        self.assertFalse(set(day) & {"matched_rank", "score_log"})
        for when in ("2025-01-03T00:00Z", "2025-01-02T23:00-04:00", "2025-01-02T20:00"):
            with self.assertRaises(ValueError):
                frozen._catalog(catalog.assign(known_at=when), origin)

    @unittest.skipUnless(
        all(
            p.exists()
            for p in (CHART, CATALOG, BUNDLE / "prior.json", ARCHIVE, BUNDLE / "volume.ubj")
        ),
        "Requires private archive and frozen artifacts",
    )
    def test_heldout_release_day_and_empty_catalog(self):
        raw = read_chart_csv(CHART)
        dates = ["origin", "target"]
        day = pd.read_csv(CATALOG, parse_dates=dates, usecols=dates + frozen.COLUMNS)
        ref = pd.read_csv(
            ARCHIVE,
            parse_dates=["target"],
            usecols=["target", "candidate_id", "model", "probability"],
        )
        with (
            patch.object(frozen.retention, "fit_quantiles", side_effect=AssertionError),
            patch.object(frozen.debut, "fit_peaks", side_effect=AssertionError),
        ):
            for date in ("2025-05-16", "2025-05-17"):
                target = pd.Timestamp(date)
                catalog = day[day.target.eq(target)]
                self.assertEqual(len(catalog), 124 if date.endswith("16") else 0)
                prefix = raw[raw.date.lt(target)]
                result, tracks, _ = frozen.simulate(
                    prefix,
                    catalog if len(catalog) else None,
                    forward_prior.predict(prefix, BUNDLE),
                    BUNDLE,
                )
                self.assertEqual(len(tracks), len(catalog))
                self.assertNotIn("y", result)
                expected = ref[ref.target.eq(target)].pivot(
                    index="candidate_id", columns="model", values="probability"
                )
                self.assertEqual(set(result.candidate_id), set(expected.index))
                aligned = result.set_index("candidate_id").loc[expected.index, expected.columns]
                np.testing.assert_allclose(aligned, expected, rtol=0, atol=1e-12)
