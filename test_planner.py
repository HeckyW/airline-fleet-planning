import unittest
from itertools import product

import numpy as np

import planner as p


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.v = p.scores(p.sample(60, 42))

    def test_global_optimum(self):
        # Exhaustive reference uses a chronological event sweep.
        for turn in (35, 45, 50):
            best = -np.inf
            for bits in product(range(2), repeat=len(p.rows)):
                events = sorted([(s, 1, k) for s, k in zip(p.START, bits)] +
                                [(e + turn, -1, k) for e, k in zip(p.END, bits)])
                busy = [0, 0]
                for _, change, k in events:
                    busy[k] += change
                    if busy[k] > p.FLEET[k]:
                        break
                else:
                    best = max(best, sum(row[k] for row, k in zip(self.v, bits)))
            plan = p.assign(self.v, turn=turn)
            self.assertAlmostEqual(self.v[np.arange(len(plan)), plan].sum(), best)

    def test_crew_and_aircraft(self):
        for turn in (35, 40, 45, 50, 60):
            plan = p.assign(self.v, turn=turn)
            ids = p.tails(plan, turn=turn)
            for name in set(ids):
                idx = np.flatnonzero(np.array(ids) == name)
                self.assertTrue(np.all(p.START[idx[1:]] >= p.END[idx[:-1]] + turn))
            duties = p.pair_crews(plan)
            self.assertEqual(sorted(i for d in duties for i in d), list(range(len(plan))))
            for d in duties:
                self.assertLessEqual(p.END[d[-1]] - p.START[d[0]], 600)
                if len(d) == 2:
                    i, j = d
                    self.assertEqual(plan[i], plan[j])
                    self.assertGreaterEqual(p.START[j] - p.END[i], 45)

    def test_exact_turn(self):
        self.assertEqual(p.occupancy(40)[3, 0], 0)
        self.assertEqual(p.occupancy(41)[3, 0], 1)

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            p.assign(self.v, turn=65)

    def test_accounting(self):
        plan = p.assign(self.v)
        demand = p.sample(50, 11)
        margin, spill = p.evaluate(plan, demand)
        self.assertAlmostEqual(margin.mean(), p.scores(demand)[np.arange(len(plan)), plan].sum())
        self.assertTrue(np.all(spill >= 0))
