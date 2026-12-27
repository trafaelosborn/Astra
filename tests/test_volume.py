import unittest

import numpy as np
import pandas as pd

from astra import debut, race
from examples.volume.stress import stress_trades


class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.target = pd.Timestamp("2025-05-16")
        dates = dict(target=self.target, origin=self.target - pd.Timedelta(days=1))
        self.base = pd.DataFrame(
            dict(
                **dates,
                candidate_id=["a", "b", "tail", "x", "y", "other"],
                is_leader=[1, 0, 0, 0, 0, 0],
                is_release=[0, 0, 0, 1, 1, 0],
                probability=[0.6, 0.15, 0.02, 0.08, 0.05, 0.10],
            )
        )
        self.songs = pd.DataFrame(
            dict(
                **dates,
                candidate_id=["a", "b"],
                rank=[1, 2],
                mu=np.log([100.0, 95.0]),
                sigma=[0.1, 0.12],
                shared=[0.03, 0.03],
            )
        )
        self.day = pd.DataFrame(
            dict(
                **dates,
                candidate_id=["x", "y"],
                group_id="g",
                position=[1, 2],
                bonus_raw=[0.15, 0.2],
                bonus_log=[0.15, 0.2],
                known_at=pd.Timestamp("2025-05-15T23:59Z"),
            )
        )
        self.groups = pd.DataFrame(
            [
                dict(
                    **dates,
                    group_id="g",
                    entry_log=0.5,
                    entry_raw=0.5,
                    loc_log=np.log(140.0),
                    loc_raw=np.log(140.0),
                    tracks=2,
                    constant=70,
                    scale=60,
                )
            ]
        )
        self.errors = dict(log=np.zeros(10), raw=np.zeros(10))

    def run_race(self):
        return race.simulate(
            self.base, self.songs, self.day, self.groups, self.errors, 0.25, n=4096
        )

    def test_album_peak_is_conserved(self):
        peak = np.log([1.0, 5.0, 9.0])
        vol, idx = race.album_draws(
            peak, np.array([1, 2]), np.zeros(2), np.array([[0.4, 0, 1], [0, 1, 0]])
        )
        np.testing.assert_array_equal(idx, [0, 1, 0])
        np.testing.assert_allclose(vol.max(axis=0), peak)

    def test_ablations_and_tail(self):
        f, t, g = self.run_race()
        np.testing.assert_array_equal(f["volume"], f["volume_raw"])
        for p in f.values():
            self.assertAlmostEqual(p.sum(), 1.0)
        for m in ("existing_only", "volume", "debut_only"):
            np.testing.assert_array_equal(f[m][[2, 5]], self.base.probability.to_numpy()[[2, 5]])
        np.testing.assert_array_equal(f["existing_only"][3:5], f["dynamic_log"][3:5])
        np.testing.assert_array_equal(f["debut_only"][3:5], f["volume"][3:5])
        self.assertAlmostEqual(f["debut_only"][0] / f["debut_only"][1], 4.0)
        self.assertAlmostEqual(g[0]["p_race"], sum(row["p_race"] for row in t))
        self.assertGreater(g[0]["p_race"], 0.4)
        self.assertLess(g[0]["p_race"], 0.55)

    def test_frozen_randomness_and_impossible_entry(self):
        self.groups["entry_log"] = 0
        f, t, g = self.run_race()
        self.assertEqual(g[0]["p_race"], 0)
        self.assertEqual(sum(row["p_chart"] for row in t), 0)
        self.assertLess(f["volume"][3:5].sum(), 1 / 4096)
        self.day["matched_rank"] = [1, 2]
        self.day["winner"] = [1, 0]
        np.testing.assert_array_equal(self.run_race()[0]["volume"], f["volume"])

    def test_time_and_identity_guards(self):
        self.day.loc[0, "known_at"] = self.target.tz_localize("UTC")
        with self.assertRaises(ValueError):
            self.run_race()
        self.day.loc[0, "known_at"] = self.day.known_at.iloc[1]
        self.day.loc[0, "candidate_id"] = "b"
        with self.assertRaises(ValueError):
            self.run_race()
        with self.assertRaises(ValueError):
            debut.fit_entry(self.groups, self.day, "log")

    def test_causal_floor(self):
        chart = pd.DataFrame(
            dict(
                date=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-05"]),
                streams=[40, 60, 500],
            )
        )
        self.assertEqual(debut.market_scale(chart).tolist(), [40, 50, 500])

    def test_fixed_trade_price_and_date_stress(self):
        ledger = pd.DataFrame(
            dict(
                model="volume",
                ticker=["a", "b", "c"],
                contracts=1,
                target_end=["d1", "d2", "d2"],
                net_profit=[-0.06, 0.84, -0.16],
                ask=[0.05, 0.15, 0.15],
                settlement_yes=[0, 1, 0],
            )
        )
        quotes = pd.DataFrame(dict(ticker=["a", "b", "c"], fee_multiplier=1, fee_quantum=0.01))
        r = stress_trades(ledger, quotes)
        self.assertEqual(r["net_excluding_each_traded_date"]["d2"], -0.06)
        self.assertEqual(r["extra_cents_net"][1], 0.59)
        self.assertEqual(r["extra_cents_net"][3], 0.51)
