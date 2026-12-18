import unittest

from src.risk_score import RISK_WEIGHTS, compute_risk_score, map_risk_band


class TestRiskScore(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(RISK_WEIGHTS.values()), 1.0, places=9)

    def test_bands(self):
        self.assertEqual(map_risk_band(0.0), "Low")
        self.assertEqual(map_risk_band(20.0), "Low")
        self.assertEqual(map_risk_band(20.1), "Medium")
        self.assertEqual(map_risk_band(50.0), "Medium")
        self.assertEqual(map_risk_band(50.1), "High")
        self.assertEqual(map_risk_band(80.0), "High")
        self.assertEqual(map_risk_band(80.1), "Critical")
        self.assertEqual(map_risk_band(100.0), "Critical")

    def test_extremes(self):
        low = compute_risk_score(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(low.score, 0.0)
        self.assertEqual(low.band, "Low")

        crit = compute_risk_score(1.0, 1.0, 1.0, 1.0)
        self.assertEqual(crit.score, 100.0)
        self.assertEqual(crit.band, "Critical")

    def test_clamping(self):
        res = compute_risk_score(1.5, -0.2, 2.0, -1.0)
        expected = round(100.0 * (RISK_WEIGHTS["w_c"] * 1.0 + RISK_WEIGHTS["w_i"] * 1.0), 2)
        self.assertEqual(res.score, expected)

    def test_invalid_weights_raise(self):
        with self.assertRaises(ValueError):
            compute_risk_score(0.5, 0.5, 0.5, 0.5, weights={"w_c": 0.5, "w_a": 0.5, "w_i": 0.5, "w_h": 0.5})


if __name__ == "__main__":
    unittest.main()
