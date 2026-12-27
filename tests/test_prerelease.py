import unittest

import numpy as np
import pandas as pd

from astra.advance import relabel
from astra.evolution import OTHER
from astra.evolution import candidate_features as chart_candidates
from astra.prerelease import (
    attach_outcomes,
    candidate_features,
    expand_distribution,
    release_id,
    strict_catalog,
)
from tests.test_transition import fixture


class PrereleaseTests(unittest.TestCase):
    def catalog(self):
        rows = pd.DataFrame(
            [
                {
                    "release_date": "2025-01-04",
                    "source_url": "before",
                    "artist": "test",
                    "title": "D",
                    "kind": "single",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "late",
                    "artist": "test",
                    "title": "Late",
                    "kind": "single",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "unverified",
                    "artist": "test",
                    "title": "Unknown",
                    "kind": "single",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "before",
                    "artist": "test",
                    "title": "A",
                    "kind": "single",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "before",
                    "artist": "test",
                    "title": "E",
                    "kind": "single",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "before",
                    "artist": "test",
                    "title": "Album",
                    "kind": "album",
                },
            ]
        )
        meta = pd.DataFrame(
            [
                {
                    "release_date": "2025-01-04",
                    "source_url": "before",
                    "datePublished": "2025-01-02T12:00:00Z",
                    "dateModified": "2025-01-03T23:00:00Z",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "late",
                    "datePublished": "2025-01-02T12:00:00Z",
                    "dateModified": "2025-01-03T23:00:00Z",
                    "article_modified_time": "2025-01-04T00:00:00Z",
                },
                {
                    "release_date": "2025-01-04",
                    "source_url": "unverified",
                    "datePublished": "2025-01-02T12:00:00Z",
                },
            ]
        )
        return strict_catalog(rows, meta)

    def test_timestamp_gate_and_prefix_causality(self):
        c = self.catalog()
        self.assertEqual(set(c[c.strict].title), {"A", "D", "E", "Album"})
        raw = fixture()
        actual = candidate_features(c, raw, horizon=2)
        prefix = candidate_features(c, raw[raw.date.le("2025-01-02")], horizon=2)
        pd.testing.assert_frame_equal(actual, prefix)
        self.assertEqual(set(actual.title), {"D", "E"})
        self.assertEqual(
            actual.loc[actual.title.eq("D"), "candidate_id"].item(), release_id("test", "D")
        )
        self.assertEqual(release_id("TEST", "d"), release_id("test", "D"))
        labeled = attach_outcomes(actual, raw)
        self.assertEqual(labeled.loc[labeled.winner.eq(1), "title"].item(), "D")
        self.assertEqual(labeled.loc[labeled.winner.eq(1), "matched_id"].item(), "D")

    def test_relabel_and_expand_conserves_mass(self):
        raw = fixture()
        p = relabel(chart_candidates(raw), raw, 2)
        self.assertTrue(p.groupby("origin").y.sum().eq(1).all())
        base = p[p.target.eq("2025-01-04")].copy()
        self.assertEqual(base.loc[base.y.eq(1), "track_id"].item(), OTHER)
        base["probability"] = 0.6 / (len(base) - 1)
        base.loc[base.is_other.eq(1), "probability"] = 0.4
        c = candidate_features(self.catalog(), raw, horizon=2)
        expanded, audit = expand_distribution(base, c, "uniform", None, 0.5, raw)
        self.assertAlmostEqual(expanded.probability.sum(), 1)
        self.assertAlmostEqual(expanded.loc[expanded.is_other.eq(1), "probability"].item(), 0.2)
        self.assertAlmostEqual(expanded.loc[expanded.is_release.eq(1), "probability"].sum(), 0.2)
        self.assertEqual(
            expanded.loc[expanded.y.eq(1), "candidate_id"].item(), release_id("test", "D")
        )
        self.assertEqual(audit.new_winner_covered.item(), 1)
        np.testing.assert_allclose(
            expanded.loc[expanded.is_release.eq(0) & expanded.is_other.eq(0), "probability"],
            base.loc[base.is_other.eq(0), "probability"],
        )
