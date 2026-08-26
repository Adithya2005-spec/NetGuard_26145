# NetGuard SIH26145 Architecture

```text
LIVE NETWORK / RECORDED CIC-IDS2017 CSV
                |
                v
        GO PASSIVE SENSOR (gopacket)
                |
                v
   UNIDIRECTIONAL FLOW REPRESENTATION
                |
                v
          FEATURE ENGINE
        /       |        \
       v        v         v
 statistical  temporal  protocol-aware
    signals    windows   TCP/UDP/ICMP metadata
        \       |        /
                v
          REDIS QUEUE
                |
                v
          PYTHON WORKER
                |
                v
          AI DETECTION
        /       |        \
       v        v         v
 autoencoder statistical temporal
        \       |        /
                v
          THREAT FUSION
                |
                v
        EVIDENCE ENGINE
                |
                v
           RISK ENGINE
        (preserved EMA alpha)
                |
         +------+------+
         |             |
         v             v
   PostgreSQL/Prisma  runtime telemetry index
         |             |
         +------+------+
                v
             FASTAPI
                |
                v
           SOC DASHBOARD
```

## Data modes

The existing bidirectional mode remains available through the original twelve CIC-compatible features and the `POST /api/v1/flows/evaluate` contract. The Go sensor now marks its forward source-to-destination view as `traffic_mode=unidirectional` and emits packet/byte totals without requiring reverse traffic. The pure `UnidirectionalFeatureExtractor` groups packets by the exact forward five-tuple and can be reused by replay and tests.

The safe replay controller reads only an existing CSV inside `DATASET_DIR`. It does not generate packets, malware, exploit traffic, or substitute records. Every replay batch enters `_run_evaluation`, which calls the existing `AnomalyDetector` before temporal analysis, threat fusion, evidence generation, risk scoring, and telemetry persistence.

## Observability and persistence

The original `network_flow_logs` and `host_risk_scores` mappings remain in `schema.prisma`. Additive models map to `threat_alerts`, `threat_evidence`, `host_behavior_windows`, `model_evaluation_runs`, `performance_metrics`, and `demo_sessions`. The runtime telemetry index is intentionally empty at startup and receives only evaluated flows; benchmark and dataset panels read JSON artifacts produced by the reproducible scripts.
