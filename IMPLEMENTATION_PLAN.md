# NetGuard SIH26145 Implementation Plan

## 1. Current architecture

The inspected `backend_version1` branch is a Python/Go defensive network-flow anomaly detection prototype. `sniffer.go` captures packets through gopacket/libpcap, aggregates them into time-windowed 5-tuples, computes twelve flow features, and publishes JSON records to a Redis list named `ntro:flow_queue`. `worker.py` consumes those records, calls `AnomalyDetector`, updates per-source-IP risk through `RiskScorer`, and persists `NetworkFlowLog` and `HostRiskScore` records through the Prisma Python client. `main.py` exposes the FastAPI service and repeats the evaluation path synchronously for JSON and CSV requests.

## 2. Current data flow

The existing path is:

```text
Live packets -> Go packet capture and flow aggregation -> Redis list
-> Python worker -> feature DataFrame -> PyTorch autoencoder
-> EMA risk scorer -> PostgreSQL/Prisma
```

The repository does not contain a frontend, PCAP replay service, temporal behavior store, alert store, evidence store, or measured evaluation/benchmark result files. The Redis wrapper has a dead-letter helper but the worker does not yet use structured retries or dead-letter persistence.

## 3. Current ML pipeline

`data_loader.py` reads CIC-IDS2017 CSV files, strips column whitespace, computes `Byte_Asymmetry_Ratio`, removes rows containing NaN or infinite numeric values, and returns twelve columns. `preprocessing.py` fits a `StandardScaler` on benign training traffic and transforms the same twelve features. `model.py` defines and preserves a 12 -> 8 -> 4 -> 8 -> 12 PyTorch autoencoder. `train.py` currently fits on benign traffic, performs a random benign validation split, and writes model/scaler/metadata artifacts. `inference.py` loads those artifacts and returns reconstruction loss, a thresholded anomaly flag, and sigmoid-normalized confidence.

The current threshold implementation chooses the larger of validation P99 and mean + 3 standard deviations. The implementation brief requires this baseline to remain available while adding documented threshold calibration across 2, 2.5, 3, 3.5, and 4 standard deviations.

## 4. Current features

The preserved bidirectional feature contract is:

| Feature | Current source |
|---|---|
| Flow Duration | CIC-IDS2017 / Go flow window |
| Total Fwd Packets | CIC-IDS2017 / Go flow window |
| Total Backward Packets | CIC-IDS2017 / Go flow window |
| Total Length of Fwd Packets | CIC-IDS2017 / Go flow window |
| Total Length of Bwd Packets | CIC-IDS2017 / Go flow window |
| Fwd Packet Length Mean | CIC-IDS2017 / Go flow window |
| Bwd Packet Length Mean | CIC-IDS2017 / Go flow window |
| Flow IAT Mean | CIC-IDS2017 / Go flow window |
| Flow IAT Std | CIC-IDS2017 / Go flow window |
| SYN Flag Count | CIC-IDS2017 / Go flow window |
| ACK Flag Count | CIC-IDS2017 / Go flow window |
| Byte_Asymmetry_Ratio | Derived by the loader / Go flow window |

There is no explicit traffic-mode field and no forward-only feature extractor.

## 5. Current database

`schema.prisma` contains two models mapped to `network_flow_logs` and `host_risk_scores`. Flow logs persist the timestamp, five-tuple, reconstruction loss, anomaly flag, and confidence. Host risk rows persist only IP, score, last update, and cumulative anomaly count. The upgrade will add additive tables for alerts, evidence, behavior windows, evaluation runs, performance metrics, and demo sessions; existing models and table names will remain unchanged.

## 6. Current APIs

The existing routes are `GET /health`, `POST /api/v1/flows/evaluate`, `POST /api/v1/flows/evaluate/csv`, and `GET /api/v1/risk/{ip}`. These routes will remain compatible. New read-only SOC routes and safe recorded-data demo controls will be added with Pydantic validation and explicit empty/not-measured responses.

## 7. Current frontend

No frontend files were present in the inspected repository. A small static SOC dashboard will therefore be added as a new presentation layer without replacing backend modules. It will consume the new FastAPI endpoints and will not contain hardcoded operational, evaluation, latency, throughput, alert, or dataset values.

## 8. Current dataset

No CIC-IDS2017 CSV file was present in the cloned repository, even though the README describes the expected files. The implementation will accept local CIC-IDS2017 CSV paths through reproducible scripts, generate statistics only after real files are supplied, and display `Not measured` or `No data available` when artifacts or measurements do not exist.

## 9. Existing functionality to preserve

The upgrade must preserve the Go gopacket sensor, Redis queue contract, Python worker entrypoint, 12-feature bidirectional autoencoder, artifact paths, inference API, EMA risk formula, Prisma models/table mappings, current REST routes, and defensive-only scope. No GitHub push or commit will be performed.

## 10. Missing SIH26145 functionality

The main gaps are explicit unidirectional flow extraction, protocol-aware metadata, configurable 10/30/60-second behavior windows, threat-score fusion, structured evidence and human-readable explanations, risk trend persistence, dataset methodology and leakage-resistant splits, real evaluation and threshold calibration scripts, latency/throughput measurement, safe dataset replay through Redis, SOC endpoints, a dashboard, resilience improvements, integration tests, and SIH26145 documentation.

## 11. Incremental implementation plan

1. Add pure, testable unidirectional extraction, temporal aggregation, threat fusion, evidence, and metrics modules while keeping the current feature names and inference contract intact.
2. Extend the data pipeline with dataset validation, deterministic/chronological or group-aware split metadata, statistics output, and reproducible training/evaluation/benchmark scripts. Scripts must fail clearly when the real dataset is not supplied rather than generating substitutes.
3. Extend Prisma schema additively and centralize API/worker processing so the same detection path is used by JSON evaluation, CSV evaluation, worker ingestion, and safe replay.
4. Add alert, host, threat, model, performance, dataset, and demo routes. Use database-backed values when available and explicit not-measured responses otherwise.
5. Add a static SOC dashboard that renders API responses, host investigation, live traffic, alerts, evidence, dataset statistics, model performance, and system performance.
6. Add unit tests for all pure modules and API validation, then run the available test suite and static checks. Document exactly which measurements were run and which remain unmeasured because external services or real CIC-IDS2017 files were unavailable in the build environment.

## Verification policy

All displayed operational metrics must originate from stored records or benchmark outputs. The repository will not include fabricated IPs, alerts, attack counts, precision, recall, F1, FPR, latency, throughput, or dataset statistics. The dashboard will surface `Not measured` and the exact reproduction command when a required artifact is absent.
