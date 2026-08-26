"""In-process telemetry index for the SOC API.

The index is an observability cache, not a synthetic data source. It starts
empty, receives only evaluated flow results, and can be replaced by the
additive Prisma tables in production.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Mapping
import json

from threat_engine import EvidenceEngine, ThreatFusionEngine
from temporal import TemporalAnalyzer


class TelemetryStore:
    def __init__(self) -> None:
        self._lock = Lock(); self.flows: list[dict[str, Any]] = []; self.alerts: list[dict[str, Any]] = []; self.hosts: dict[str, dict[str, Any]] = {}; self.temporal = TemporalAnalyzer(); self.fusion = ThreatFusionEngine(); self.evidence = EvidenceEngine(); self.measurements: dict[str, Any] = {}

    def record(self, flow: Mapping[str, Any], *, reconstruction_loss: float, is_anomaly: bool, confidence: float, threshold: float, traffic_mode: str = "bidirectional", timestamps: Mapping[str, Any] | None = None) -> dict[str, Any]:
        now = flow.get("timestamp", datetime.now(timezone.utc)); event = dict(flow); event.update({"timestamp": now.isoformat() if isinstance(now, datetime) else str(now), "reconstruction_loss": float(reconstruction_loss), "isAnomaly": bool(is_anomaly), "confidence": float(confidence), "traffic_mode": traffic_mode})
        with self._lock:
            windows = self.temporal.add({**event, "packets": flow.get("packets", flow.get("packet_count", flow.get("Tot Fwd Pkts", 0))), "bytes": flow.get("bytes", flow.get("total_bytes", flow.get("TotLen Fwd Pkts", 0))), "anomaly_score": confidence})
            latest = windows.get(10) or next(iter(windows.values()), None)
            temporal_score = min(1.0, (latest.anomaly_frequency if latest else 0.0) + (latest.burstiness / 10.0 if latest else 0.0))
            statistical_score = min(1.0, abs(float(reconstruction_loss)) / max(float(threshold), 1e-9))
            fusion = self.fusion.fuse(1.0 if is_anomaly else min(1.0, statistical_score), statistical_score, temporal_score, confidence)
            source = str(flow.get("srcIp", "")); previous = float(self.hosts.get(source, {}).get("currentRisk", 0.0)); current = min(100.0, previous * 0.85 + (fusion["threat_score"] if is_anomaly else 0.0) * 0.15)
            behavior = "Possible reconnaissance" if latest and latest.unique_destination_ports >= 5 else "Elevated anomaly activity" if is_anomaly else "Normal"
            evidence = self.evidence.build({"packet_rate": latest.packet_rate if latest else 0.0, "unique_destination_ports": latest.unique_destination_ports if latest else 0.0, "temporal_anomaly_frequency": latest.anomaly_frequency if latest else 0.0}, reconstruction_loss=reconstruction_loss, threshold=threshold, temporal_anomaly_frequency=latest.anomaly_frequency if latest else 0.0)
            risk_trend = "RISING" if current - previous > 1 else "FALLING" if current - previous < -1 else "STABLE"
            host = self.hosts.setdefault(source, {"ipAddress": source, "currentRisk": 0.0, "previousRisk": 0.0, "anomalyCount": 0, "timeline": [], "protocolDistribution": defaultdict(int), "destinations": set()})
            host.update({"previousRisk": previous, "currentRisk": current, "riskTrend": risk_trend, "threatScore": fusion["threat_score"], "confidence": fusion["confidence"], "severity": fusion["severity"], "lastUpdated": event["timestamp"]})
            if is_anomaly: host["anomalyCount"] += 1
            host["timeline"].append(event); host["protocolDistribution"][str(flow.get("protocol", "UNKNOWN"))] += 1; host["destinations"].add(str(flow.get("dstIp", "")))
            event.update({"autoencoder_score": fusion["autoencoder_score"], "statistical_score": fusion["statistical_score"], "temporal_score": fusion["temporal_score"], "threat_score": fusion["threat_score"], "severity": fusion["severity"], "behavior": behavior, "evidence": evidence, "explanation": self.evidence.explain(source, fusion["threat_score"], fusion["confidence"], fusion["severity"], behavior, evidence), "risk_score": current, "risk_trend": risk_trend})
            if timestamps: event["timings"] = dict(timestamps)
            self.flows.append(event)
            if is_anomaly:
                alert = {"id": f"alert-{len(self.alerts) + 1}", "status": "OPEN", "sourceIp": source, "timestamp": event["timestamp"], **{key: event[key] for key in ("dstIp", "protocol", "threat_score", "confidence", "severity", "behavior", "evidence", "explanation")}}
                self.alerts.append(alert)
            return event

    def summary(self) -> dict[str, Any]:
        with self._lock:
            measured = [float(item["timings"]["end_to_end_ms"]) for item in self.flows if "timings" in item and "end_to_end_ms" in item["timings"]]
            anomalies = sum(bool(item.get("isAnomaly")) for item in self.flows)
            high = sum(float(item.get("currentRisk", item.get("risk_score", 0))) >= 50 for item in self.hosts.values())
            critical = sum(item.get("severity") == "CRITICAL" for item in self.alerts)
            return {"active_hosts": len(self.hosts), "total_flows": len(self.flows), "anomalies": anomalies, "high_risk_hosts": high, "critical_alerts": critical, "average_detection_latency_ms": sum(measured) / len(measured) if measured else None, "p95_detection_latency_ms": _percentile(measured, 95), "current_throughput": None}

    def host_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._host_json(value) for value in self.hosts.values()]

    def host(self, ip: str) -> dict[str, Any] | None:
        with self._lock: return self._host_json(self.hosts[ip]) if ip in self.hosts else None

    def _host_json(self, value: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(value); result["protocolDistribution"] = dict(result.get("protocolDistribution", {})); result["destinations"] = len(result.get("destinations", set())); return result

    def dataset_statistics(self) -> dict[str, Any] | None:
        path = Path("data/processed/data_statistics.json")
        if not path.exists(): return None
        return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values: return None
    ordered = sorted(values); index = min(len(ordered) - 1, max(0, round((percentile / 100) * (len(ordered) - 1)))); return ordered[index]

store = TelemetryStore()
