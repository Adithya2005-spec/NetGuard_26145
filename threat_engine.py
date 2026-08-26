"""Threat fusion and explainability primitives for NetGuard."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class FusionWeights:
    autoencoder: float = 0.60
    statistical: float = 0.25
    temporal: float = 0.15

    def __post_init__(self) -> None:
        values = (self.autoencoder, self.statistical, self.temporal)
        if any(value < 0 for value in values) or sum(values) <= 0:
            raise ValueError("Fusion weights must be non-negative and have a positive sum")

    @property
    def normalized(self) -> tuple[float, float, float]:
        total = self.autoencoder + self.statistical + self.temporal
        return tuple(value / total for value in (self.autoencoder, self.statistical, self.temporal))


class ThreatFusionEngine:
    """Combine independent anomaly, statistical, and temporal signals."""

    def __init__(self, weights: FusionWeights | None = None) -> None:
        self.weights = weights or FusionWeights()

    def fuse(self, autoencoder_score: float, statistical_score: float, temporal_score: float, confidence: float | None = None) -> dict[str, float | str]:
        scores = [max(0.0, min(1.0, float(score))) for score in (autoencoder_score, statistical_score, temporal_score)]
        wa, ws, wt = self.weights.normalized
        threat_score = max(0.0, min(100.0, 100.0 * (wa * scores[0] + ws * scores[1] + wt * scores[2])))
        fused_confidence = max(scores) if confidence is None else max(0.0, min(1.0, float(confidence)))
        return {
            "autoencoder_score": scores[0],
            "statistical_score": scores[1],
            "temporal_score": scores[2],
            "threat_score": threat_score,
            "confidence": fused_confidence,
            "severity": self.severity(threat_score),
        }

    @staticmethod
    def severity(score: float) -> str:
        if score >= 75:
            return "CRITICAL"
        if score >= 50:
            return "HIGH"
        if score >= 25:
            return "MEDIUM"
        return "LOW"


@dataclass
class EvidenceItem:
    feature: str
    observed: float | str
    baseline: float | str
    deviation: float | str
    impact: str
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class EvidenceEngine:
    """Create transparent evidence; it does not claim causal neural explanations."""

    def build(self, observed: Mapping[str, Any], baseline: Mapping[str, Any] | None = None, *, reconstruction_loss: float | None = None, threshold: float | None = None, temporal_anomaly_frequency: float | None = None) -> list[dict[str, Any]]:
        base = baseline or {}
        candidates: list[tuple[str, Any, Any, float]] = []
        for key in ("packet_rate", "byte_rate", "unique_destination_ports", "syn_packet_ratio", "destination_port_diversity"):
            if key in observed:
                actual = float(observed[key])
                expected = float(base.get(key, 0.0))
                deviation = abs(actual - expected) / max(abs(expected), 1e-9) if expected else abs(actual)
                candidates.append((key, actual, expected, deviation))
        if reconstruction_loss is not None and threshold is not None:
            deviation = float(reconstruction_loss) / max(float(threshold), 1e-9)
            candidates.append(("reconstruction_loss", float(reconstruction_loss), float(threshold), deviation))
        if temporal_anomaly_frequency is not None:
            candidates.append(("temporal_anomaly_frequency", float(temporal_anomaly_frequency), float(base.get("temporal_anomaly_frequency", 0.0)), float(temporal_anomaly_frequency)))
        candidates.sort(key=lambda item: item[3], reverse=True)
        evidence: list[dict[str, Any]] = []
        for feature, actual, expected, deviation in candidates:
            impact = "HIGH" if deviation >= 3 else "MEDIUM" if deviation >= 1.5 else "LOW"
            evidence.append(EvidenceItem(feature, actual, expected, round(deviation, 4), impact, self._rationale(feature, deviation)).as_dict())
        return evidence

    def explain(self, source_ip: str, threat_score: float, confidence: float, severity: str, behavior: str, evidence: Iterable[Mapping[str, Any]]) -> str:
        strongest = next(iter(evidence), None)
        detail = f" Strongest transparent signal: {strongest['feature']} deviation {strongest['deviation']}." if strongest else ""
        return f"Traffic from {source_ip} produced a threat score of {threat_score:.1f} with {confidence:.2f} confidence. Observed behavior is {behavior.lower()}; this is a feature-level behavioral explanation, not a causal explanation from the neural network.{detail}"

    @staticmethod
    def _rationale(feature: str, deviation: float) -> str:
        if feature in {"unique_destination_ports", "destination_port_diversity"}:
            return "A wider destination-port pattern can be consistent with reconnaissance behavior; dataset labels and context are required for an attack claim."
        if feature == "reconstruction_loss":
            return "The flow reconstruction loss exceeded the configured benign baseline threshold."
        if feature == "temporal_anomaly_frequency":
            return "Repeated anomalous flows in the time window increased the behavioral signal."
        return "The observed flow statistic deviated from the configured baseline."
