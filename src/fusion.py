"""
Decision fusion module for CyberGuard AI (Path A + Path B).

Implements:
1. Weighted score fusion:
       S = alpha * (1 - P_benign) + (1 - alpha) * anomaly
2. Confidence-gated fusion rule:
       theta_conf = 0.60
       tau = max(P98.5(benign_scores), mu + 3 * sigma)
"""

from typing import Dict
import numpy as np


def compute_threshold_tau(benign_scores: np.ndarray, percentile: float = 98.5) -> float:
    """Compute anomaly threshold tau = max(P98.5, mu + 3*sigma) from benign training/val scores."""
    scores = np.asarray(benign_scores, dtype=float)
    p = float(np.percentile(scores, percentile))
    mu = float(np.mean(scores))
    sigma = float(np.std(scores))
    return float(max(p, mu + 3.0 * sigma))


def weighted_fusion_score(
    p_benign: np.ndarray,
    anomaly_score: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute S = alpha * (1 - P_benign) + (1 - alpha) * anomaly_score."""
    p_b = np.asarray(p_benign, dtype=float)
    a = np.asarray(anomaly_score, dtype=float)
    return alpha * (1.0 - p_b) + (1.0 - alpha) * a


def confidence_gated_verdict(
    pred_class: str,
    max_prob: float,
    anomaly_score: float,
    tau: float,
    theta_conf: float = 0.60,
    benign_label: str = "BENIGN",
) -> Dict[str, object]:
    """
    Apply the confidence-gated fusion rule for a single sample.

    Returns dict with keys: status, is_attack, is_anomaly.
    """
    is_anom = bool(anomaly_score > tau)
    if pred_class != benign_label and max_prob >= theta_conf:
        return {"status": "KNOWN_ATTACK", "is_attack": True, "is_anomaly": is_anom}
    if is_anom:
        return {"status": "SUSPECTED_ZERO_DAY", "is_attack": True, "is_anomaly": True}
    if pred_class != benign_label and max_prob < theta_conf:
        return {"status": "LOW_CONF_ALERT", "is_attack": True, "is_anomaly": False}
    return {"status": "BENIGN", "is_attack": False, "is_anomaly": False}
