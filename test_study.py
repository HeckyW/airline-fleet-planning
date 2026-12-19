import unittest
from collections import Counter

import numpy as np
import pandas as pd

from models import fleet_plan, propagate
from study import DATA, FLEET, forecast, study


class AtlantaTests(unittest.TestCase):
    def test_forecast_does_not_use_holdout(self):
        loads = pd.read_csv(DATA / "loads.csv")
        first = forecast(loads)
        loads.loc[(loads.year == 2024) & (loads.month == 6), "passengers"] = 0
        pd.testing.assert_frame_equal(first.iloc[:, :2], forecast(loads).iloc[:, :2])

    def test_chained_delays_and_recovery(self):
        delays = propagate(
            (0, 1, 2),
            [0, 145, 300],
            [100, 245, 400],
            np.array([[40, 5, 0], [5, -10, 0]]),
        )
        np.testing.assert_array_equal(delays, [45, 0])

    def test_scarce_fleet(self):
        with self.assertRaises(ValueError):
            fleet_plan(
                [0, 5], [90, 100], np.ones((2, 1)), np.zeros((1, 2)), (1,), 0, 1, 0
            )

    def test_buffer_and_duty_limits(self):
        result, plans, _ = study(days=100)
        for label, table in plans.items():
            self.assertEqual(len(table), 38)
            self.assertFalse(table.outbound.duplicated().any())
            counts = Counter()
            for name, group in table.groupby("aircraft"):
                counts[name[0]] += 1
                gap = group.start.to_numpy()[1:] - group.finish.to_numpy()[:-1]
                self.assertTrue((gap >= (55 if label == "Fixed buffer" else 35)).all())
                self.assertEqual(group.seats.nunique(), 1)
            self.assertLessEqual(counts["S"], FLEET[0])
            self.assertLessEqual(counts["L"], FLEET[1])
            for _, g in table.groupby("duty"):
                self.assertLessEqual(len(g), 2)
                self.assertEqual(g.seats.nunique(), 1)
                self.assertLessEqual(g.finish.max() - g.start.min(), 600)
                if len(g) == 2:
                    self.assertGreaterEqual(g.start.iloc[1] - g.finish.iloc[0], 45)
        np.testing.assert_allclose(
            result.net, result.before_delay - 60 * result.minutes
        )

    def test_identical_settings_give_identical_samples(self):
        result, _, _ = study(price=0, buffer=0, days=100)
        self.assertTrue((result.gain == 0).all())
        self.assertTrue((result.paired_se == 0).all())
