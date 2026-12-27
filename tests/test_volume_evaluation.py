"""Synthetic checks for pairing, timing and strict winner accounting."""

import unittest

import pandas as pd

from examples.volume.evaluate import (
    DAY,
    OTHER,
    PERSIST,
    PRIOR,
    chart_days,
    chart_summary,
    check_inputs,
    slice_scores,
    verify_times,
)


def sample():
    rows = []
    for i, date in enumerate(pd.date_range("2025-01-01", periods=14)):
        winner = {0: 1, 1: 2, 2: 1, 3: 1, 4: 1}.get(i, 0)
        pick = {0: 1, 1: 2, 2: 1, 3: 1, 5: 1}.get(i, 0)
        for model in [PRIOR, PERSIST, "volume"]:
            for j, track in enumerate(["A", "B", OTHER]):
                p = {
                    PRIOR: [0.7, 0.2, 0.1][j],
                    PERSIST: float(j == 0),
                    "volume": 0.8 if j == pick else 0.1,
                }[model]
                rows.append(
                    dict(
                        origin=date,
                        target=date + DAY,
                        candidate_id=track,
                        is_release=int(j == 1),
                        is_other=int(j == 2),
                        is_leader=int(j == 0),
                        y=int(j == winner),
                        known_at=date.tz_localize("UTC") if j == 1 else pd.NaT,
                        model=model,
                        probability=p,
                    )
                )
    f = pd.DataFrame(rows)
    return f, f.loc[f.model.eq(PRIOR)].copy()


class VolumeEvaluationTests(unittest.TestCase):
    def test_named_change_and_false_alarm_accounting(self):
        f, old = sample()
        d = chart_days(check_inputs(f, old, 1))
        volume = d[d.model.eq("volume")]
        s = chart_summary(volume)
        self.assertEqual(s["changes"], 5)
        self.assertEqual(s["release_winners"], 4)
        self.assertEqual(s["release_hits"], 3)
        self.assertEqual(s["named_changed_hits"], 3)
        self.assertEqual(s["true_change_calls"], 4)
        self.assertEqual(s["gains_vs_persistence"], 3)
        self.assertEqual(s["losses_vs_persistence"], 1)
        self.assertEqual(s["false_alarms"], 1)
        self.assertEqual(s["named_correct"], 11)
        self.assertEqual(s["category_correct"], 12)
        self.assertEqual(s["failures"]["winner_outside_catalog"], 1)
        self.assertAlmostEqual(s["exact_p"], 0.625)
        self.assertEqual(s["blocks"], 2)
        self.assertEqual(s["accuracy_diff_ci95"], [0, 2 / 7])
        self.assertEqual(s, chart_summary(volume))
        self.assertEqual(chart_summary(d[d.model.eq(PRIOR)])["brier_improvement_ci95"], [0, 0])

    def test_reject_mismatched_ids_and_changed_prior(self):
        f, old = sample()
        f.loc[f.model.eq("volume") & f.candidate_id.eq("B"), "candidate_id"] = "Z"
        with self.assertRaises(AssertionError):
            check_inputs(f, old, 1)
        f, old = sample()
        f.loc[f.model.eq(PRIOR), "probability"] = 1 / 3
        with self.assertRaises(AssertionError):
            check_inputs(f, old, 1)

    def test_reject_duplicate_or_late_candidate(self):
        f, old = sample()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_inputs(pd.concat([f, f.iloc[:1]]), old, 1)
        f.loc[f.is_release.eq(1), "known_at"] += DAY
        with self.assertRaisesRegex(ValueError, "late announcement"):
            check_inputs(f, old, 1)

    def test_tie_prefers_incumbent(self):
        f, _ = sample()
        f.loc[f.model.eq("volume"), "probability"] = 1 / 3
        d = chart_days(f)
        self.assertTrue(d[d.model.eq("volume")].pick.eq("A").all())

    def test_reject_quotes_before_catalog_or_in_wrong_window(self):
        f, _ = sample()
        target = f.target.min()
        midnight = target.tz_localize("UTC")
        q = pd.DataFrame(
            dict(target_end=[target], quote_at=[midnight], yes_bid=[0], yes_ask=[0.05])
        )
        verify_times(q, f, 2, True)
        with self.assertRaisesRegex(ValueError, "window"):
            verify_times(q, f, 2, False)
        q["quote_at"] = midnight - pd.Timedelta(minutes=10)
        verify_times(q, f, 2, False)
        f.loc[f.is_release.eq(1), "known_at"] = midnight - pd.Timedelta(minutes=5)
        with self.assertRaisesRegex(ValueError, "timing"):
            verify_times(q, f, 2, False)

    def test_equal_date_weights_include_untraded_quotes(self):
        scores = slice_scores(
            pd.DataFrame(
                dict(
                    target_end=[1, 1, 2],
                    brier=[0, 0, 1],
                    market_brier=[0.25, 0.25, 0.25],
                    prior_brier=[1, 1, 1],
                    settlement_yes=[1, 0, 1],
                    yes_bid=[0, 0.1, 0.2],
                    bought=[True, False, False],
                    total_cost=[0.05, None, None],
                    net_profit=[0.95, None, None],
                )
            )
        )
        self.assertAlmostEqual(scores["brier"], 1 / 3)
        self.assertEqual(scores["date_brier"], 0.5)
        self.assertEqual(scores["improvement_vs_market"], -0.25)
        self.assertEqual(scores["zero_bids"], 1)
        self.assertEqual(scores["net_profit"], 0.95)
        self.assertEqual(scores["wins"], 1)
