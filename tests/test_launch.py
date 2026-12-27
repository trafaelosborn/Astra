import unittest

import numpy as np
import pandas as pd

from astra.launch import (
    LaunchHistory,
    allocate,
    chart_for_matching,
    credits,
    fit_models,
    fit_offsets,
    group_scores,
    make_album_rows,
)
from astra.prerelease import attach_outcomes
from tests.test_transition import fixture


def mock_day():
    return pd.DataFrame(
        [
            dict(
                origin=pd.Timestamp("2025-01-02"),
                target=pd.Timestamp("2025-01-04"),
                known_at=pd.Timestamp("2025-01-03T20:00:00Z"),
                candidate_id=f"new{i}",
                kind="album_track" if i else "single",
                group_id="album" if i else "single",
                score_raw=1.0,
                score_log=1.0,
                score_flat=1.0,
                bonus_log=0.3 * i,
                bonus_raw=0.3 * i,
                bonus_flat=0.3 * i,
                position=i or 1,
                artist_weight=5.0,
                attention=0.0,
                winner=0,
            )
            for i in range(3)
        ]
    )


def mock_base():
    return pd.DataFrame(
        {
            "origin": [pd.Timestamp("2025-01-02")] * 3,
            "target": [pd.Timestamp("2025-01-04")] * 3,
            "probability": [0.6, 0.1, 0.3],
            "is_other": [0, 0, 1],
        }
    )


class LaunchTests(unittest.TestCase):
    def test_album_length_cannot_multiply_group_probability(self):
        day = mock_day()
        for name in ("albums", "debut", "dynamic_log", "attention_log"):
            x, p = group_scores(day, name)
            y, q = group_scores(day.iloc[:2], name)
            self.assertAlmostEqual(x, y)
            self.assertAlmostEqual(p[0], q[0])
            self.assertAlmostEqual(p[1:].sum(), q[1])
            self.assertAlmostEqual(p.sum(), 1.0)

    def test_no_fixed_ceiling_and_no_new_signal_on_missing_day(self):
        day = mock_day()
        base = mock_base()
        p, q = allocate(day, base, "dynamic_log", {"dynamic_log": 1.0})
        self.assertGreater(q.sum(), 0.8)
        self.assertAlmostEqual(p[0] / p[1], 6)
        self.assertAlmostEqual(p[2] / p[1], 2)
        self.assertAlmostEqual(p.sum() + q.sum(), 1)
        fixed, a = allocate(day, base, "singles", {})
        np.testing.assert_allclose(fixed, [0.6, 0.1, 0.2])
        np.testing.assert_allclose(a, [0.1, 0.0, 0.0])
        orig, empty = allocate(day.iloc[:0], base, "dynamic_log", {})
        np.testing.assert_allclose(orig, base.probability)
        self.assertEqual(len(empty), 0)
        with self.assertRaisesRegex(ValueError, "offset"):
            allocate(day, base, "dynamic_log", {})
        with self.assertRaisesRegex(ValueError, "timestamp"):
            allocate(day.assign(known_at=pd.Timestamp("2025-01-04T00:00:00Z")), base, "albums", {})

    def test_unseen_labels_cannot_calibrate(self):
        day = mock_day()
        early = day.assign(target=pd.Timestamp("2024-05-01"))
        offsets, _ = fit_offsets(early, 0.3)
        modified, info = fit_offsets(
            pd.concat([early, day.assign(winner=[1, 0, 0], score_log=1e5)]), 0.3
        )
        self.assertEqual(offsets, modified)
        self.assertEqual(info["covered"], 0)
        with self.assertRaisesRegex(ValueError, "beyond 2023"):
            fit_models(day)

    def test_source_update_credits_and_history(self):
        raw = fixture()
        raw.loc[raw.track_id.eq("A"), "track_name"] = "A (with Guest)"
        raw.loc[raw.track_id.eq("D"), "track_name"] = "D (with Guest)"
        tracks = pd.DataFrame(
            [
                dict(
                    album_artist="test",
                    album="Album",
                    release_date="2025-01-04",
                    title=title,
                    artist="test, Guest",
                    position=pos,
                    precision="exact",
                    published_at="2024-12-01T23:00:00-05:00",
                    updated_at="2025-01-02T23:00:00Z",
                )
                for pos, title in enumerate(["A", "D"], 1)
            ]
        )
        short = pd.DataFrame(
            [
                dict(
                    artist="test",
                    title="Album",
                    target="2025-01-04",
                    known_at="2025-01-03 21:00:00+00:00",
                    candidate_id="lp",
                )
            ]
        )
        singles = pd.DataFrame(columns=["target", "candidate_id"])
        rows = make_album_rows(tracks, short, raw, singles, 2)
        self.assertEqual(rows.reason.tolist(), ["already charted", "included"])
        self.assertEqual(rows.known_at.iloc[0], pd.Timestamp("2025-01-03T21:00:00Z"))
        label = attach_outcomes(rows.iloc[1:], chart_for_matching(raw))
        self.assertEqual(label.winner.item(), 1)
        self.assertEqual(label.matched_id.item(), "D")
        self.assertEqual(
            credits("Tyler, The Creator", "XYZ (feat. Guest)"), ("tylerthecreator", "guest")
        )
        for value in ("2025-01-04T00:00:00Z", "", "2025-01-03", "2025-01-03T22:01:00-05:00"):
            late = tracks.copy()
            late.loc[0, "updated_at"] = value
            x = make_album_rows(late, short, raw, singles, 2)
            self.assertTrue(x.reason.eq("timestamp").all())

    def test_artist_prefix_and_lagged_pageviews(self):
        raw = fixture()
        origin = pd.Timestamp("2025-01-04")
        views = pd.DataFrame(
            dict(artist_key="test", date=pd.date_range(end=origin, periods=40), views=100)
        )
        cutoff = origin - pd.Timedelta(days=2)
        views.loc[views.date.eq(cutoff), "views"] = 10000
        prefix = LaunchHistory(raw[raw.date.le(origin)], views[views.date.le(cutoff)])
        altered = views.copy()
        altered.loc[views.date.gt(cutoff), "views"] = 1000000
        full = LaunchHistory(raw, altered)
        stats = prefix.stats("test", origin, 2)
        self.assertEqual(stats, full.stats("test", origin, 2))
        self.assertTrue(stats["attention_covered"])
        self.assertGreater(stats["attention"], 0)
        other = full.stats("unseen", origin, 2)
        self.assertEqual(other["attention"], 0)
        self.assertEqual(other["n_debut"], 0)
