import unittest

from astra.release_risk import label_days, train_prior
from tests.test_transition import fixture


class ReleaseRiskTests(unittest.TestCase):
    def test_first_observed_is_not_a_stale_return(self):
        days = label_days(fixture())
        self.assertEqual(int(days.change.sum()), 3)
        self.assertEqual(int(days.unknown.sum()), 1)
        self.assertTrue(days.loc[days.unknown, "first_observed"].all())

    def test_train_prior_uses_only_training_labels(self):
        days = label_days(fixture())
        train = days.iloc[:3]
        score = train_prior(train, True)
        before = score(days.iloc[3:])
        other = days.iloc[3:].copy()
        other["unknown"] = ~other.unknown
        self.assertTrue((before == score(other)).all())

    def test_adjustment_preserves_hazard_and_named_order(self):
        import numpy as np

        from astra.evolution import Groups, candidate_features
        from astra.release_risk import replace_unknown
        from astra.transition import augment_context, factor_probabilities, named_rows

        raw = fixture()
        rows, day = augment_context(candidate_features(raw), raw)
        named = named_rows(rows)
        rn = np.exp(Groups(named).logp(-named["rank"].to_numpy(float)))
        h = np.full(len(day), 0.4)
        p = factor_probabilities(rows, day, h, np.full(len(day), 0.2), rn)
        q = replace_unknown(rows, p, np.full(len(day), 0.6))
        np.testing.assert_allclose(q[rows.is_leader.eq(1)], 0.6)
        np.testing.assert_allclose(q[rows.is_other.eq(1)], 0.24)
        mask = rows.is_leader.eq(0) & rows.is_other.eq(0)
        np.testing.assert_allclose(q[mask] / p[mask], 0.5)
