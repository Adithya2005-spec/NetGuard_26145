# NetGuard SIH26145 Engineering Report

## Existing system

The starting repository already contained a Go/gopacket passive sensor, Redis flow queue, Python worker, PyTorch 12-feature deep autoencoder, CIC-IDS2017 loader, scaler and model artifacts, FastAPI endpoints, Prisma/PostgreSQL mappings, and a per-source-IP EMA risk scorer. The original bidirectional feature and API contracts were preserved.

## Changes made

The upgrade adds `UnidirectionalFeatureExtractor`, protocol-aware TCP/UDP/ICMP metadata, `TemporalAnalyzer` for configurable 10/30/60-second windows, `ThreatFusionEngine`, `EvidenceEngine`, risk severity/trend helpers, reproducible dataset preparation, threshold calibration and measured evaluation helpers, latency/throughput scripts, additive Prisma models, a safe CSV replay controller, SOC endpoints, static dashboard, methodology and SIH alignment documents, and pure/API smoke tests. The live worker now indexes its actual detector outputs in the same telemetry path used by API evaluation.

## Dataset and ML

The repository contains the existing trained artifact metadata and scaler/model files, including the stored reconstruction threshold of approximately `0.5330517981`. No CIC-IDS2017 CSV data was present in the cloned repository, so dataset counts, attack categories, test-set confusion metrics, ROC-AUC, and PR-AUC are **NOT MEASURED** in this build. Run `python scripts/prepare_dataset.py ...` before evaluation.

The preserved architecture is `12 → 8 → 4 → 8 → 12`. The original runtime features remain available. Forward-only extraction adds duration, packet and byte rates, size and IAT statistics, TCP flags, protocol metadata, destination diversity, and burstiness without inspecting payload contents.

## Unidirectional and temporal analysis

The Go payload now explicitly marks forward source-to-destination records as `traffic_mode=unidirectional` and includes forward packet/byte totals. The pure extractor groups only exact forward five-tuples, so reverse traffic is not required. Temporal windows maintain counts, rates, unique destinations and ports, protocol distribution, anomaly frequency, anomaly scores, burstiness, risk change, and `RISING`/`STABLE`/`FALLING` trend labels.

## Explainability and risk

Alerts are assembled from transparent observed-versus-baseline evidence items. Evidence includes feature, observed value, baseline, normalized deviation, impact, and rationale. Explanations explicitly state that the result is a feature-level behavioral explanation rather than a causal explanation from the neural network. The original EMA formula and alpha default of `0.85` remain intact.

## Evaluation and performance

The repository now contains scripts for real labeled test-set evaluation, 2/2.5/3/3.5/4-sigma calibration, confusion/ROC/PR chart output, per-row latency measurement, and batch throughput measurement. Those commands were not run against CIC-IDS2017 because the real CSV files were not available in the cloned repository. The dashboard therefore reports `NOT_MEASURED` rather than fabricated values.

## Verification performed

The following checks passed:

| Check | Result |
|---|---|
| Python bytecode compilation | Passed |
| Pure SIH26145 unit tests | 5 passed |
| FastAPI import smoke check | Passed; 22 registered routes |
| FastAPI dashboard/read-only API smoke check | Passed |
| Local dashboard visual load | Passed; model ready, empty measured-data states visible |
| Go format/build/test | Not run; Go toolchain was unavailable in the build environment |
| PostgreSQL/Redis integration | Not run; no service credentials were configured |

## Demo commands

After supplying real data and configuring services, run dataset preparation, training, evaluation, and benchmarks as described in `README.md`. Start Redis, FastAPI, and the worker. Open the dashboard at `http://localhost:8000/`. Safe replay accepts an existing CSV inside `DATASET_DIR` and routes it through the same detector/evaluation function; it does not generate packets, malware, exploitation traffic, or payloads.

## Limitations

CIC-IDS2017 is a benchmark dataset and cannot support a universal real-world accuracy claim. The prototype does not confirm attacker identity, inspect encrypted payloads, or guarantee production latency. The in-process telemetry index is an observability cache; durable alert/evidence/behavior persistence requires regenerating and applying the additive Prisma schema in a configured database. Authentication, restricted production CORS, HTTPS termination, retention controls, and scenario-separated operational validation remain deployment responsibilities.

## SIH26145 alignment

The implementation satisfies the primary alignment points through forward-only traffic support, preserved AI anomaly detection, temporal behavior, configurable fusion, transparent evidence, measurable evaluation scripts, passive real-time architecture, and SOC monitoring. See `SIH26145_ALIGNMENT.md` for the requirement-to-implementation-to-evidence matrix.
