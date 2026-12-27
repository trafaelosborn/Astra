"""Post-simulation diagnostics use only simulated dates, with censored chart labels."""

import json
import unittest

import numpy as np
import pandas as pd

from examples.volume.diagnostics import GROUP, TRACK, score


def example():
    april, may, june = pd.to_datetime(["2025-04-18", "2025-05-16", "2025-06-06"])
    day = pd.Timedelta(days=1)
    chart = [
        (april - day, "inc", 1, 110),
        (april, "A", 1, 150),
        (april, "inc", 2, 120),
        (april, "B", 3, 90),
        (may - day, "inc", 1, 110),
        (may, "A", 1, 200),  # Returning title is not the album debut peak.
        (may, "C", 2, 100),
        (may, "D", 3, 60),
        (june - day, "inc", 1, 110),
        (june, "other", 1, 180),
    ]
    raw = pd.DataFrame(chart, columns=["date", "track_id", "rank", "streams"])
    catalog = pd.DataFrame(
        [
            (april, "a", "A", 1),
            (april, "b", "B", 3),
            (may, "album", "A", 1),
            (may, "album", "C", 2),
            (may, "album", "D", 3),
            (june, "e", "E", 0),
        ],
        columns=TRACK + ["matched_rank"],
    )
    catalog["album"] = catalog.group_id.where(catalog.group_id.eq("album"))
    catalog["origin"] = catalog.target - day
    catalog["known_at"] = catalog.origin.dt.tz_localize("UTC")
    catalog["title"] = catalog.candidate_id
    catalog["artist"] = "Act"
    catalog["matched_id"] = catalog.candidate_id.where(catalog.matched_rank.gt(0))
    t = catalog[TRACK].assign(p_chart=0.5, p_beat=0.2, p_race=0.1, q10=70, q50=100, q90=130)
    g = t.drop_duplicates(GROUP).drop(columns="candidate_id")
    return raw, catalog, t, g.rename(columns={"p_chart": "entry"}).assign(constant=80)


class VolumeDiagnosticsTests(unittest.TestCase):
    def test_album_peak_excludes_returning_title(self):
        t, g, report = score(*example())
        json.dumps(report, allow_nan=False)
        album = g[g.group_id.eq("album")].iloc[0]
        self.assertEqual(album.title, "album")
        self.assertEqual(album.charted_tracks, 3)
        self.assertEqual(album.first_tracks, 2)
        self.assertEqual(album.peak_streams, 100)
        self.assertEqual(album.peak_title, "C")
        self.assertEqual(album.winner, 1)
        self.assertEqual(album.beat, 1)
        self.assertEqual(report["all"]["tracks"]["volume_scored"], 4)
        self.assertTrue(t.loc[~t.first_on_date, "absolute_error"].isna().all())
        self.assertEqual(report["all"]["groups"]["volume_scored"], 3)
        self.assertAlmostEqual(report["all"]["groups"]["mae"], 20)
        self.assertAlmostEqual(report["all"]["groups"]["date_mae"], 15)
        self.assertAlmostEqual(report["all"]["groups"]["date_constant_mae"], 30)
        self.assertAlmostEqual(report["all"]["groups"]["coverage80"], 2 / 3)
        self.assertAlmostEqual(report["all"]["groups"]["date_coverage80"], 0.75)
        self.assertAlmostEqual(report["without_may16"]["groups"]["mae"], 30)

    def test_unmatched_streams_and_unobserved_beat_are_missing(self):
        t, g, report = score(*example())
        self.assertTrue(t.loc[~t.charted, "streams"].isna().all())
        self.assertTrue(g.loc[~g.charted, "peak_streams"].isna().all())
        self.assertTrue(g.loc[~g.charted, "beat"].isna().all())
        censored = report["without_both_wallen"]["groups"]
        self.assertEqual(censored["charted"], 0)
        self.assertEqual(censored["entry_brier"], 0.25)
        self.assertIsNone(censored["beat_brier"])
        self.assertIsNone(censored["mae"])
        self.assertIsNone(censored["date_coverage80"])

    def test_simulation_subset_and_missing_track_interval(self):
        raw, catalog, tracks, groups = example()
        t = tracks[tracks.group_id.eq("album")].copy()
        t.loc[t.candidate_id.eq("D"), ["q10", "q50", "q90"]] = np.nan
        t, _, report = score(raw, catalog, t, groups[groups.group_id.eq("album")])
        self.assertEqual(len(t), 3)
        self.assertEqual(report["all"]["tracks"]["first_on_date"], 2)
        self.assertEqual(report["all"]["tracks"]["volume_scored"], 1)
        self.assertEqual(report["without_may16"]["groups"]["rows"], 0)
        json.dumps(report, allow_nan=False)

    def test_mismatched_support_labels_and_intervals_fail(self):
        raw, catalog, tracks, groups = example()
        with self.assertRaisesRegex(ValueError, "catalog"):
            score(raw, catalog, tracks.iloc[1:], groups)
        with self.assertRaisesRegex(ValueError, "quantiles"):
            score(raw, catalog, tracks.assign(q10=200), groups)
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            score(raw, catalog.assign(matched_rank=1), tracks, groups)
