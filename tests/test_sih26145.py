from datetime import datetime, timezone
import pytest

from metrics import classification_metrics, calibration_results
from risk_engine import RiskScorer
from temporal import TemporalAnalyzer
from threat_engine import EvidenceEngine, ThreatFusionEngine
from unidirectional import UnidirectionalFeatureExtractor


def test_unidirectional_forward_only_and_tcp_flags():
    packets = [
        {"timestamp": 0.0, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2", "src_port": 4000, "dst_port": 22, "protocol": "TCP", "length": 100, "flags": "SYN"},
        {"timestamp": 1.0, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2", "src_port": 4000, "dst_port": 22, "protocol": "TCP", "length": 200, "flags": "ACK"},
        {"timestamp": 2.0, "src_ip": "10.0.0.2", "dst_ip": "10.0.0.1", "src_port": 22, "dst_port": 4000, "protocol": "TCP", "length": 150, "flags": "ACK"},
    ]
    rows = UnidirectionalFeatureExtractor().extract(packets)
    assert len(rows) == 2
    forward = next(row for row in rows if row["srcIp"] == "10.0.0.1")
    assert forward["traffic_mode"] == "unidirectional"
    assert forward["packet_count"] == 2
    assert forward["syn_count"] == 1
    assert forward["total_bytes"] == 300


def test_temporal_window_tracks_behavior_and_trend():
    analyzer = TemporalAnalyzer(windows=(10, 30, 60))
    for timestamp in (0, 1, 2):
        windows = analyzer.add({"timestamp": timestamp, "srcIp": "a", "dstIp": f"d{timestamp}", "dstPort": 20 + timestamp, "protocol": "UDP", "packets": 2, "bytes": 100, "isAnomaly": True, "anomaly_score": 0.9})
    window = windows[10]
    assert window.flow_count == 3
    assert window.unique_destinations == 3
    assert window.anomaly_frequency == 1.0
    updated = analyzer.update_risk("a", 40, 20, now=2)[10]
    assert updated.risk_trend == "RISING"


def test_fusion_and_evidence_are_bounded_and_structured():
    fusion = ThreatFusionEngine().fuse(1.0, 0.5, 0.25, 0.9)
    assert fusion["threat_score"] == 76.25
    assert fusion["severity"] == "CRITICAL"
    evidence = EvidenceEngine().build({"packet_rate": 420, "unique_destination_ports": 8}, {"packet_rate": 100, "unique_destination_ports": 2}, reconstruction_loss=2, threshold=1)
    assert evidence and {"feature", "observed", "baseline", "deviation", "impact"}.issubset(evidence[0])
    assert "feature-level" in EvidenceEngine().explain("a", 80, .9, "CRITICAL", "Possible reconnaissance", evidence)


def test_classification_metrics_and_calibration():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.8, 0.9, 0.2])
    assert (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (1, 1, 1, 1)
    assert metrics["fpr"] == 0.5 and metrics["fnr"] == 0.5
    rows = calibration_results([0, 1], [0.1, 0.2], [0.1, 0.9])
    assert len(rows) == 5 and all("f1" in row for row in rows)


def test_original_ema_formula_is_preserved():
    scorer = RiskScorer(alpha=0.85)
    assert scorer.compute(0, 1, True) == pytest.approx(15.0)
    assert scorer.compute(80, 1, False) == pytest.approx(68.0)
    assert scorer.severity(75) == "CRITICAL"
    assert scorer.trend(60, 20) == "RISING"
