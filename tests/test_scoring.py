import math
import unittest

from forecaster import scoring
from forecaster.models import PERCENTILES


def pcts(vals):
    return {str(p): v for p, v in zip(PERCENTILES, vals)}


class TestScoring(unittest.TestCase):
    def test_binary(self):
        self.assertAlmostEqual(scoring.binary_score(0.5, "yes"), 0.0)
        self.assertAlmostEqual(scoring.binary_score(0.5, "no"), 0.0)
        self.assertAlmostEqual(scoring.binary_score(1.0, "yes"), 100 * (math.log2(1 - 1e-4) + 1))
        self.assertGreater(scoring.binary_score(0.8, "yes"), scoring.binary_score(0.6, "yes"))
        self.assertLess(scoring.binary_score(0.8, "no"), 0)
        with self.assertRaises(ValueError):
            scoring.binary_score(0.5, "maybe")

    def test_multiple_choice(self):
        uniform = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        self.assertAlmostEqual(scoring.mc_score(uniform, "B"), 0.0, places=6)
        self.assertAlmostEqual(scoring.mc_score({"A": 1.0, "B": 0.0, "C": 0.0}, "A"), 100.0, places=2)
        with self.assertRaises(ValueError):
            scoring.mc_score(uniform, "D")

    def test_numeric_sharp_beats_wide(self):
        q = {"lower_bound": 0, "upper_bound": 100}
        sharp = pcts([45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55])
        wide = pcts([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95])
        self.assertGreater(scoring.score("numeric", sharp, "50", q), scoring.score("numeric", wide, "50", q))
        self.assertLess(scoring.score("numeric", sharp, "90", q), scoring.score("numeric", wide, "90", q))

    def test_numeric_uniform_scores_near_zero(self):
        q = {"lower_bound": 0, "upper_bound": 100}
        uniform = pcts(list(PERCENTILES))
        self.assertAlmostEqual(scoring.score("numeric", uniform, "37", q), 0.0, delta=5)

    def test_numeric_out_of_range(self):
        q = {"lower_bound": 0, "upper_bound": 100}
        f = pcts([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95])
        s = scoring.score("numeric", f, "above_upper_bound", q)
        self.assertTrue(math.isfinite(s))

    def test_mean_combine(self):
        self.assertAlmostEqual(scoring.mean_combine("binary", [0.2, 0.4]), 0.3)
        mc = scoring.mean_combine("multiple_choice", [{"A": 0.2, "B": 0.8}, {"A": 0.4, "B": 0.6}])
        self.assertAlmostEqual(mc["A"], 0.3)
        num = scoring.mean_combine("numeric", [{5: 0, 10: 1, 20: 2, 30: 3, 40: 4, 50: 5, 60: 6, 70: 7, 80: 8, 90: 9, 95: 10},
                                               pcts([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])])
        self.assertAlmostEqual(num["50"], 6.0)


if __name__ == "__main__":
    unittest.main()
