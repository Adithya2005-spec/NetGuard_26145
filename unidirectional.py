"""Forward-only network-flow feature extraction for SIH26145.

The extractor consumes packet metadata only; it never inspects encrypted payloads.
It is deliberately independent of pcap, Redis, and the database so it can be
used by the Go adapter, replay scripts, and unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import sqrt
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

UNIDIRECTIONAL_FEATURES = [
    "flow_duration",
    "packet_count",
    "total_bytes",
    "packet_rate",
    "byte_rate",
    "mean_packet_size",
    "packet_size_std",
    "min_packet_size",
    "max_packet_size",
    "iat_mean",
    "iat_std",
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "protocol",
    "source_port",
    "destination_port",
    "unique_destination_count",
    "unique_destination_port_count",
    "burstiness",
]


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if result == result else default
    except (TypeError, ValueError):
        return default


def _timestamp(packet: Mapping[str, Any], fallback: float) -> float:
    value = packet.get("timestamp", packet.get("time", fallback))
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return fallback
    return _number(value, fallback)


def _flag_set(packet: Mapping[str, Any]) -> set[str]:
    flags = packet.get("tcp_flags", packet.get("flags", ""))
    if isinstance(flags, int):
        # Common TCP bit masks: FIN 0x01, SYN 0x02, RST 0x04, ACK 0x10.
        return {name for bit, name in ((1, "FIN"), (2, "SYN"), (4, "RST"), (16, "ACK")) if flags & bit}
    if isinstance(flags, (list, tuple, set)):
        return {str(flag).upper() for flag in flags}
    return {part.strip().upper() for part in str(flags).replace(",", " ").split() if part.strip()}


@dataclass
class UnidirectionalFlow:
    """Forward-only aggregate and stable metadata for one source direction."""

    src_ip: str
    dst_ip: str
    protocol: str
    src_port: int = 0
    dst_port: int = 0
    timestamps: list[float] = field(default_factory=list)
    packet_sizes: list[float] = field(default_factory=list)
    tcp_flags: list[set[str]] = field(default_factory=list)
    destination_ips: set[str] = field(default_factory=set)
    destination_ports: set[int] = field(default_factory=set)

    def add_packet(self, packet: Mapping[str, Any]) -> None:
        fallback = self.timestamps[-1] + 1e-6 if self.timestamps else 0.0
        self.timestamps.append(_timestamp(packet, fallback))
        self.packet_sizes.append(max(0.0, _number(packet.get("length", packet.get("size", 0.0)))))
        self.tcp_flags.append(_flag_set(packet) if self.protocol == "TCP" else set())
        dst_ip = str(packet.get("dst_ip", packet.get("dstIp", self.dst_ip)))
        dst_port = int(_number(packet.get("dst_port", packet.get("dstPort", self.dst_port))))
        self.destination_ips.add(dst_ip)
        self.destination_ports.add(dst_port)

    def features(self) -> dict[str, float | str]:
        if not self.timestamps:
            raise ValueError("Cannot extract features from an empty unidirectional flow")
        timestamps = sorted(self.timestamps)
        sizes = self.packet_sizes
        duration = max(0.0, timestamps[-1] - timestamps[0])
        iats = [b - a for a, b in zip(timestamps, timestamps[1:])]
        packets = float(len(sizes))
        total_bytes = float(sum(sizes))
        packet_rate = packets / duration if duration > 0 else 0.0
        byte_rate = total_bytes / duration if duration > 0 else 0.0
        iat_mean = mean(iats) if iats else 0.0
        iat_std = pstdev(iats) if len(iats) > 1 else 0.0
        packet_std = pstdev(sizes) if len(sizes) > 1 else 0.0
        burstiness = (iat_std / iat_mean) if iat_mean > 0 else 0.0
        flags = self.tcp_flags
        return {
            "flow_duration": duration,
            "packet_count": packets,
            "total_bytes": total_bytes,
            "packet_rate": packet_rate,
            "byte_rate": byte_rate,
            "mean_packet_size": mean(sizes),
            "packet_size_std": packet_std,
            "min_packet_size": min(sizes),
            "max_packet_size": max(sizes),
            "iat_mean": iat_mean,
            "iat_std": iat_std,
            "syn_count": float(sum("SYN" in item for item in flags)),
            "ack_count": float(sum("ACK" in item for item in flags)),
            "fin_count": float(sum("FIN" in item for item in flags)),
            "rst_count": float(sum("RST" in item for item in flags)),
            "protocol": self.protocol,
            "source_port": float(self.src_port),
            "destination_port": float(self.dst_port),
            "unique_destination_count": float(len(self.destination_ips)),
            "unique_destination_port_count": float(len(self.destination_ports)),
            "burstiness": burstiness,
        }


class UnidirectionalFeatureExtractor:
    """Extract a forward-only representation from packet metadata.

    Packets are grouped by the exact `(src_ip, dst_ip, src_port, dst_port,
    protocol)` direction. Reverse packets are never required and never merged
    into the forward aggregate.
    """

    traffic_mode = "unidirectional"

    def extract(self, packets: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        flows: dict[tuple[str, str, int, int, str], UnidirectionalFlow] = {}
        for packet in packets:
            src_ip = str(packet.get("src_ip", packet.get("srcIp", "")))
            dst_ip = str(packet.get("dst_ip", packet.get("dstIp", "")))
            if not src_ip or not dst_ip:
                continue
            protocol = str(packet.get("protocol", "UNKNOWN")).upper()
            src_port = int(_number(packet.get("src_port", packet.get("srcPort", 0))))
            dst_port = int(_number(packet.get("dst_port", packet.get("dstPort", 0))))
            key = (src_ip, dst_ip, src_port, dst_port, protocol)
            flow = flows.setdefault(key, UnidirectionalFlow(src_ip, dst_ip, protocol, src_port, dst_port))
            flow.add_packet(packet)
        rows: list[dict[str, Any]] = []
        for flow in flows.values():
            row = flow.features()
            row.update({"srcIp": flow.src_ip, "dstIp": flow.dst_ip, "srcPort": flow.src_port, "dstPort": flow.dst_port, "protocol": flow.protocol, "traffic_mode": self.traffic_mode})
            rows.append(row)
        return rows

    def from_flow_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Represent an already aggregated forward-only record consistently."""
        result = dict(record)
        result["traffic_mode"] = "unidirectional"
        result["protocol"] = str(result.get("protocol", "UNKNOWN")).upper()
        return result

    @staticmethod
    def protocol_metadata(protocol: str, features: Mapping[str, Any]) -> dict[str, Any]:
        protocol = str(protocol).upper()
        metadata: dict[str, Any] = {"protocol": protocol}
        if protocol == "TCP":
            packets = max(_number(features.get("packet_count")), 1.0)
            metadata["syn_packet_ratio"] = _number(features.get("syn_count")) / packets
        elif protocol == "UDP":
            metadata["payload_inspection"] = False
            metadata["port_behavior"] = "destination-port metadata only"
        elif protocol == "ICMP":
            metadata["payload_inspection"] = False
            metadata["timing_behavior"] = {"iat_mean": _number(features.get("iat_mean")), "iat_std": _number(features.get("iat_std"))}
        return metadata
