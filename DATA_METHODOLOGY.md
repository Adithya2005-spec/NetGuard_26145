# NetGuard Data Methodology

## Dataset and source

NetGuard accepts the real **CIC-IDS2017** flow CSV files supplied by the operator. The preparation command does not download, synthesize, or fabricate rows. It validates the expected CIC-compatible feature columns, strips column whitespace, derives `Byte_Asymmetry_Ratio`, replaces infinite numeric values with missing values, and drops invalid feature rows.

CIC-IDS2017 is a benchmark dataset rather than a complete representation of every production network. Live deployment would require additional representative traffic, site-specific baselines, and operational validation.

## Features and labels

The preserved autoencoder uses twelve stable flow features: duration, forward and backward packet counts, forward and backward byte totals, forward and backward packet-length means, flow IAT mean and standard deviation, SYN and ACK counts, and byte asymmetry ratio. Labels come from the dataset `Label` column. `BENIGN` is treated as normal; every other observed label is retained as an attack category for evaluation and is not renamed into an unsupported claim.

## Split and leakage prevention

`dataset_pipeline.py` orders records by `Timestamp` when that column is available and otherwise preserves the input file order. The training split is a benign-only prefix. Validation and test are contiguous, non-overlapping remainder partitions. The scaler is fitted only on the benign training split and is reused for validation, test, replay, and live inference. The test split is never used to fit the scaler or model.

The contiguous split reduces the risk of mixing near-identical temporal flows across partitions compared with an unseeded row-level random split. It is still a prototype methodology: a stronger deployment study should group by capture scenario, host, or session and validate on additional collection periods.

## Unidirectional transformation

The `UnidirectionalFeatureExtractor` groups packet metadata by the exact source-to-destination five-tuple. Reverse traffic is not required and is not merged into the forward record. It derives duration, counts, rates, size statistics, IAT behavior, TCP flags, protocol metadata, destination diversity, and burstiness. Payload contents are not inspected, including for encrypted traffic.

## Scaling and inference

The existing `FlowPreprocessor` and `FlowAutoencoder` remain the runtime model path. The autoencoder is trained on benign data and flags a flow when reconstruction loss exceeds the stored threshold. Threat fusion adds separately stored autoencoder, statistical, and temporal scores. Fusion weights are configuration defaults, not scientifically proven optimal weights; threshold and weight selection must be validated on representative data.

## Limitations

The repository cannot claim real-world accuracy from CIC-IDS2017 alone. It cannot claim that every anomaly is a confirmed attack, that every feature-level signal is causal, or that prototype latency generalizes to another host. When data, evaluation outputs, or benchmarks are absent, the API and dashboard return `NOT_MEASURED` or `No data available` instead of inventing values.
