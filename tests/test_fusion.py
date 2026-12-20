import unittest
import numpy as np

from src.fusion import (
    compute_threshold_tau,
    confidence_gated_verdict,
    weighted_fusion_score,
)


class TestFusion(unittest.TestCase):
    def test_compute_threshold_tau(self):
        scores = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 1.0])
        tau = compute_threshold_tau(scores, percentile=98.5)
        expected_p = float(np.percentile(scores, 98.5))
        expected_std = float(np.mean(scores) + 3.0 * np.std(scores))
        self.assertAlmostEqual(tau, max(expected_p, expected_std), places=9)

    def test_weighted_fusion_score(self):
        p_benign = np.array([1.0, 0.0, 0.2])
        anomaly = np.array([0.0, 1.0, 0.8])
        scores = weighted_fusion_score(p_benign, anomaly, alpha=0.6)
        expected = np.array([0.0, 1.0, 0.6 * 0.8 + 0.4 * 0.8])
        np.testing.assert_allclose(scores, expected, rtol=1e-7)

    def test_confidence_gated_known_attack(self):
        v = confidence_gated_verdict("DoS", 0.85, 0.1, tau=0.5, theta_conf=0.60, benign_label="normal")
        self.assertEqual(v["status"], "KNOWN_ATTACK")
        self.assertTrue(v["is_attack"])

    def test_confidence_gated_zero_day(self):
        v = confidence_gated_verdict("normal", 0.90, 0.9, tau=0.5, theta_conf=0.60, benign_label="normal")
        self.assertEqual(v["status"], "SUSPECTED_ZERO_DAY")
        self.assertTrue(v["is_attack"])
        self.assertTrue(v["is_anomaly"])

    def test_confidence_gated_low_conf_alert(self):
        v = confidence_gated_verdict("Probe", 0.45, 0.2, tau=0.5, theta_conf=0.60, benign_label="normal")
        self.assertEqual(v["status"], "LOW_CONF_ALERT")
        self.assertTrue(v["is_attack"])
        self.assertFalse(v["is_anomaly"])

    def test_confidence_gated_benign(self):
        v = confidence_gated_verdict("normal", 0.95, 0.2, tau=0.5, theta_conf=0.60, benign_label="normal")
        self.assertEqual(v["status"], "BENIGN")
        self.assertFalse(v["is_attack"])
        self.assertFalse(v["is_anomaly"])


if __name__ == "__main__":
    unittest.main()
