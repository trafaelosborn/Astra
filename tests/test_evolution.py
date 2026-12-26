import unittest

import numpy as np
import pandas as pd

from astra.evolution import (
    OTHER,
    Groups,
    add_transforms,
    baseline_scores,
    candidate_features,
    fit_baseline,
    logarithmic_hype,
)


def chart():
    rows = []
    for day, ranked in enumerate([["A", "B"], ["A", "C"], ["B", "C"], ["D", "A"], ["D", "C"]]):
        for rank, track in enumerate(ranked, 1):
            rows.append(
                {
                    "track_id": track,
                    "track_name": track,
                    "artist_names": "test",
                    "date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=day),
                    "rank": rank,
                    "streams": 100 - rank * 20 + day,
                }
            )
    return pd.DataFrame(rows)


class EvolutionTests(unittest.TestCase):
    def test_archived_equations(self):
        rows = pd.DataFrame({"raw": [-50.0, 50.0, 9.0, 1.0], "age": [0.0, 0.0, 2.0, 0.0]})
        result = add_transforms(rows)
        np.testing.assert_allclose(result.vbrd, [-50, 50, 1, 1])
        np.testing.assert_allclose(result.lhc[:2], [-50, 50])
        np.testing.assert_allclose(result.vbrd_lhc[2:], logarithmic_hype(np.ones(2)))
        assert logarithmic_hype(1) > 1
        assert 50 < logarithmic_hype(100) < 100
        np.testing.assert_allclose(
            result.loc[result.age.eq(0), "raw"], result.loc[result.age.eq(0), "vbrd"]
        )

    def test_as_of_pool_and_other(self):
        rows = candidate_features(chart(), history_days=2)
        jan2 = rows[rows.origin.eq(pd.Timestamp("2025-01-02"))]
        assert set(jan2.track_id) == {"A", "B", "C", OTHER}
        stale = jan2[jan2.track_id.eq("B")].iloc[0]
        assert stale.age == 1 and stale.y == 1 and stale.is_current == 0
        jan3 = rows[rows.origin.eq(pd.Timestamp("2025-01-03"))]
        assert jan3.loc[jan3.track_id.eq(OTHER), "y"].item() == 1
        assert rows.groupby("origin").y.sum().eq(1).all()

    def test_prefix_invariance_and_baseline(self):
        raw = chart()
        cutoff = pd.Timestamp("2025-01-04")
        first = candidate_features(raw[raw.date <= cutoff], history_days=2)
        full = candidate_features(raw, history_days=2)
        pd.testing.assert_frame_equal(first, full[full.target <= cutoff].reset_index(drop=True))
        group = Groups(first)
        scores = baseline_scores(first, group, fit_baseline(first))
        p = np.exp(group.logp(scores))
        np.testing.assert_allclose(np.add.reduceat(p, group.starts), 1)
        assert len(group.metrics(scores)) == group.n
