"""Temporal behavioral analysis over source-IP sliding windows."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

DEFAULT_WINDOWS = (10, 30, 60)


def _ts(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return float(value)


@dataclass
class FlowEvent:
    timestamp: float
    src_ip: str
    dst_ip: str
    dst_port: int
    protocol: str
    packets: float
    bytes: float
    anomaly: bool = False
    anomaly_score: float = 0.0


@dataclass
class BehaviorWindow:
    source_ip: str
    window_seconds: int
    start_time: float
    end_time: float
    flow_count: int
    packet_count: float
    byte_count: float
    packet_rate: float
    byte_rate: float
    unique_destinations: int
    unique_destination_ports: int
    protocol_distribution: dict[str, int]
    anomaly_count: int
    average_anomaly_score: float
    maximum_anomaly_score: float
    anomaly_frequency: float
    burstiness: float
    current_risk: float = 0.0
    previous_risk: float = 0.0
    risk_change: float = 0.0
    risk_trend: str = "STABLE"

    def as_dict(self) -> dict[str, Any]:
        data = self.__dict__.copy()
        data["start_time"] = datetime.fromtimestamp(self.start_time, timezone.utc).isoformat()
        data["end_time"] = datetime.fromtimestamp(self.end_time, timezone.utc).isoformat()
        return data


class TemporalAnalyzer:
    """Maintain bounded event history and calculate source behavior windows."""

    def __init__(self, windows: Iterable[int] = DEFAULT_WINDOWS, history_seconds: int = 3600) -> None:
        self.windows = tuple(sorted({int(w) for w in windows if int(w) > 0}))
        if not self.windows:
            raise ValueError("At least one positive temporal window is required")
        self.history_seconds = max(max(self.windows), int(history_seconds))
        self._events: dict[str, deque[FlowEvent]] = {}

    def add(self, event: Mapping[str, Any]) -> dict[int, BehaviorWindow]:
        item = FlowEvent(
            timestamp=_ts(event.get("timestamp", datetime.now(timezone.utc))),
            src_ip=str(event["srcIp"]),
            dst_ip=str(event.get("dstIp", "0.0.0.0")),
            dst_port=int(event.get("dstPort", 0)),
            protocol=str(event.get("protocol", "UNKNOWN")).upper(),
            packets=float(event.get("packets", event.get("packet_count", event.get("Tot Fwd Pkts", 0)))),
            bytes=float(event.get("bytes", event.get("total_bytes", event.get("TotLen Fwd Pkts", 0)))),
            anomaly=bool(event.get("isAnomaly", event.get("anomaly", False))),
            anomaly_score=float(event.get("threat_score", event.get("anomaly_score", event.get("reconstruction_loss", 0.0)))),
        )
        history = self._events.setdefault(item.src_ip, deque())
        history.append(item)
        cutoff = item.timestamp - self.history_seconds
        while history and history[0].timestamp < cutoff:
            history.popleft()
        return self.windows_for(item.src_ip, item.timestamp)

    def windows_for(self, source_ip: str, now: float | datetime | None = None) -> dict[int, BehaviorWindow]:
        current = _ts(now or datetime.now(timezone.utc))
        events = self._events.get(source_ip, deque())
        result: dict[int, BehaviorWindow] = {}
        for window in self.windows:
            cutoff = current - window
            selected = [item for item in events if cutoff <= item.timestamp <= current]
            if not selected:
                continue
            packet_count = sum(item.packets for item in selected)
            byte_count = sum(item.bytes for item in selected)
            anomaly_count = sum(item.anomaly for item in selected)
            scores = [item.anomaly_score for item in selected]
            event_times = sorted(item.timestamp for item in selected)
            gaps = [b - a for a, b in zip(event_times, event_times[1:])]
            gap_mean = sum(gaps) / len(gaps) if gaps else 0.0
            gap_std = (sum((gap - gap_mean) ** 2 for gap in gaps) / len(gaps)) ** 0.5 if gaps else 0.0
            result[window] = BehaviorWindow(
                source_ip=source_ip,
                window_seconds=window,
                start_time=cutoff,
                end_time=current,
                flow_count=len(selected),
                packet_count=packet_count,
                byte_count=byte_count,
                packet_rate=packet_count / window,
                byte_rate=byte_count / window,
                unique_destinations=len({item.dst_ip for item in selected}),
                unique_destination_ports=len({item.dst_port for item in selected}),
                protocol_distribution=dict(Counter(item.protocol for item in selected)),
                anomaly_count=anomaly_count,
                average_anomaly_score=sum(scores) / len(scores),
                maximum_anomaly_score=max(scores),
                anomaly_frequency=anomaly_count / len(selected),
                burstiness=(gap_std / gap_mean) if gap_mean > 0 else 0.0,
            )
        return result

    def update_risk(self, source_ip: str, current_risk: float, previous_risk: float, now: float | datetime | None = None) -> dict[int, BehaviorWindow]:
        windows = self.windows_for(source_ip, now)
        change = current_risk - previous_risk
        trend = "RISING" if change > 1.0 else "FALLING" if change < -1.0 else "STABLE"
        for item in windows.values():
            item.current_risk = current_risk
            item.previous_risk = previous_risk
            item.risk_change = change
            item.risk_trend = trend
        return windows

    def clear(self) -> None:
        self._events.clear()
