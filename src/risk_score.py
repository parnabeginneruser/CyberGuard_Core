"""
Risk score calculation module for CyberGuard AI.

Computes a composite risk score:
    R = 100 * (w_c * C + w_a * A + w_i * I + w_h * H)

where:
    C: Classifier confidence component in [0, 1]
    A: Anomaly score component in [0, 1]
    I: Impact / asset criticality component in [0, 1]
    H: Historical / frequency component in [0, 1]
"""

from dataclasses import dataclass
from typing import Dict

# Single config constant for risk score weights; must sum to 1.0.
RISK_WEIGHTS: Dict[str, float] = {
    "w_c": 0.35,  # Confidence
    "w_a": 0.30,  # Anomaly score
    "w_i": 0.25,  # Impact
    "w_h": 0.10,  # History / recurrence
}

if abs(sum(RISK_WEIGHTS.values()) - 1.0) > 1e-9:
    raise ValueError(f"RISK_WEIGHTS must sum to 1.0, got {sum(RISK_WEIGHTS.values())}")


@dataclass(frozen=True)
class RiskResult:
    score: float
    band: str
    components: Dict[str, float]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def map_risk_band(score: float) -> str:
    """Map a risk score in [0, 100] to its severity band."""
    if score <= 20.0:
        return "Low"
    if score <= 50.0:
        return "Medium"
    if score <= 80.0:
        return "High"
    return "Critical"


def compute_risk_score(
    confidence: float,
    anomaly: float,
    impact: float = 0.5,
    history: float = 0.0,
    weights: Dict[str, float] | None = None,
) -> RiskResult:
    """
    Compute R = 100 * (w_c * C + w_a * A + w_i * I + w_h * H),
    clamping each component to [0, 1] and returning a RiskResult.
    """
    w = RISK_WEIGHTS if weights is None else weights
    if abs(sum(w.values()) - 1.0) > 1e-9:
        raise ValueError(f"Weights must sum to 1.0, got {sum(w.values())}")

    c = _clamp01(confidence)
    a = _clamp01(anomaly)
    i = _clamp01(impact)
    h = _clamp01(history)

    raw = 100.0 * (w["w_c"] * c + w["w_a"] * a + w["w_i"] * i + w["w_h"] * h)
    score = round(max(0.0, min(100.0, raw)), 2)

    return RiskResult(
        score=score,
        band=map_risk_band(score),
        components={"C": c, "A": a, "I": i, "H": h},
    )
