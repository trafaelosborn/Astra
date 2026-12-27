import unittest

import numpy as np
import pandas as pd

from astra.competition import (
    PRESSURE,
    RANK_FEATURES,
    alert_threshold,
    enrich,
    fit_residual,
    proxy_rows,
    rank_metrics,
    rank_scores,
)
from astra.evolution import Groups, candidate_features
from astra.transition import augment_context, named_rows
from tests.test_transition import fixture


class CompetitionTests(unittest.TestCase):
    def test_causal_features(self):
        raw = fixture()
        prefix = raw[raw.date.le(pd.Timestamp("2025-01-04"))]
        a, ad = enrich(*augment_context(candidate_features(prefix), prefix), prefix)
        b, bd = enrich(*augment_context(candidate_features(raw), raw), raw)
        pd.testing.assert_frame_equal(
            a[RANK_FEATURES],
            b.loc[b.target.le(pd.Timestamp("2025-01-04")), RANK_FEATURES].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            ad[PRESSURE],
            bd.loc[bd.target.le(pd.Timestamp("2025-01-04")), PRESSURE].reset_index(drop=True),
        )

    def test_proxy_learns_on_persistent_days_and_excludes_incumbent(self):
        raw = fixture()
        rows, days = enrich(*augment_context(candidate_features(raw), raw), raw)
        proxy = proxy_rows(rows, raw)
        self.assertTrue(proxy.groupby("origin").y.sum().eq(1).all())
        self.assertTrue(proxy.is_leader.eq(0).all())
        self.assertTrue(proxy.is_other.eq(0).all())
        persistent = days.loc[days.change.eq(0), "origin"]
        self.assertTrue(proxy.origin.isin(persistent).any())
        self.assertFalse(proxy.columns.isin(["next_rank"]).any())
        fit = fit_residual(proxy, rank_scores, 0.15)
        p = np.exp(Groups(proxy).logp(fit(proxy)))
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(rank_metrics(proxy, p)["days"], proxy.origin.nunique())

    def test_rank_prior_names_current_rank2_even_with_stale_leaders(self):
        rows, _ = augment_context(candidate_features(fixture()), fixture())
        named = named_rows(rows)
        chosen = (
            named.assign(score=rank_scores(named))
            .sort_values(["origin", "score"], ascending=[True, False])
            .groupby("origin")
            .head(1)
        )
        self.assertTrue(chosen["rank"].eq(2).all())
        self.assertTrue(chosen.is_current.eq(1).all())

    def test_hazard_alert_selection_independent_of_ranker(self):
        day = pd.DataFrame({"change": [1, 0, 1, 0, 0]})
        h = np.array([0.8, 0.65, 0.6, 0.2, 0.1])
        v = alert_threshold(day, h, 0)
        self.assertEqual(v["true"], 1)
        self.assertEqual(v["false"], 0)
        self.assertEqual(alert_threshold(day, h, 1 / 3)["true"], 2)
