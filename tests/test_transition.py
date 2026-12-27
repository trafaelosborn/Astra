import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from astra.data import normalize_chart
from astra.evolution import OTHER, Groups, candidate_features
from astra.transition import (
    DAY,
    WINDOW,
    CandidateHistory,
    augment_context,
    daily_sequences,
    factor_probabilities,
    forecast_metrics,
    named_rows,
    policy,
    select_threshold,
)


def fixture():
    rows = []
    for i, ids in enumerate(
        [
            ["A", "B", "C"],
            ["A", "C", "B"],
            ["B", "A", "C"],
            ["D", "B", "A"],
            ["D", "A", "C"],
            ["A", "B", "D"],
        ]
    ):
        for rank, name in enumerate(ids, 1):
            rows.append(
                {
                    "track_id": name,
                    "track_name": name,
                    "artist_names": "test",
                    "date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i),
                    "rank": rank,
                    "streams": 200 - rank * 30 + i,
                }
            )
    return normalize_chart(pd.DataFrame(rows))


class TransitionTests(unittest.TestCase):
    def test_factor_normalization_and_other(self):
        raw = fixture()
        rows, days = augment_context(candidate_features(raw), raw)
        named = named_rows(rows)
        r = np.exp(Groups(named).logp(-named["rank"].to_numpy(float)))
        h = np.full(len(days), 0.4)
        u = np.full(len(days), 0.25)
        p = factor_probabilities(rows, days, h, u, r)
        np.testing.assert_allclose(p[rows.is_leader.eq(1)], 0.6)
        np.testing.assert_allclose(p[rows.is_other.eq(1)], 0.1)
        np.testing.assert_allclose(np.add.reduceat(p, Groups(rows).starts), 1)
        d = forecast_metrics(rows, p)
        self.assertEqual(int(d.changed.sum()), 3)
        self.assertEqual(int(d.other_winner.sum()), 1)
        self.assertEqual(d.top1.sum(), 2)
        self.assertAlmostEqual(policy(d, 1.01)["accuracy"], 0.4)
        self.assertLessEqual(select_threshold(d)["false_alarm_rate"], 0.2)

    def test_causal_history_and_missing_chart_mask(self):
        raw = fixture()
        prefix = raw[raw.date.le(pd.Timestamp("2025-01-04"))].copy()
        a, ad = augment_context(candidate_features(prefix), prefix)
        b, bd = augment_context(candidate_features(raw), raw)
        f = b[b.target.le(pd.Timestamp("2025-01-04"))].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, f)
        pd.testing.assert_frame_equal(
            ad, bd[bd.target.le(pd.Timestamp("2025-01-04"))].reset_index(drop=True)
        )
        pa = CandidateHistory(prefix).get(a)
        pb = CandidateHistory(raw).get(f)
        np.testing.assert_allclose(pa, pb)
        self.assertEqual(pa.shape[1], WINDOW)
        # OTHER is an unknown identity, not a future song sequence.
        np.testing.assert_allclose(pa[a.track_id.eq(OTHER), :, :-1], 0)
        self.assertTrue((pa[:, 0, -1] == 0).all())
        scaler = StandardScaler().fit(ad[DAY])
        np.testing.assert_allclose(daily_sequences(ad, ad, scaler), daily_sequences(bd, ad, scaler))

    def test_history_distinguishes_absence_and_missing_chart(self):
        raw = fixture()
        raw = raw[raw.date.ne(pd.Timestamp("2025-01-02"))]
        rows = pd.DataFrame({"track_id": ["D"], "origin": [pd.Timestamp("2025-01-04")]})
        x = CandidateHistory(raw).get(rows)[0]
        # Jan 1 known chart, D absent; Jan 2 missing; Jan 4 observed.
        self.assertEqual(x[-4, -2], 0)
        self.assertEqual(x[-4, -1], 1)
        self.assertEqual(x[-3, -1], 0)
        self.assertEqual(x[-1, -2], 1)
