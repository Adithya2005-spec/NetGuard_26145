#!/usr/bin/env python3
"""Measure batch flow throughput on real processed CIC-IDS2017 rows."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_loader import CORE_FEATURES
from inference import AnomalyDetector
from metrics import percentiles, write_json_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--input", default="data/processed/test.csv"); parser.add_argument("--artifacts", default="artifacts"); parser.add_argument("--output-dir", default="artifacts/results"); parser.add_argument("--batch-size", type=int, default=128); parser.add_argument("--limit", type=int, default=5000); args = parser.parse_args()
    if not Path(args.input).exists(): parser.error("A real processed CSV is required; run scripts/prepare_dataset.py first.")
    detector = AnomalyDetector(model_path=f"{args.artifacts}/autoencoder.pt", scaler_path=f"{args.artifacts}/scaler.joblib", meta_path=f"{args.artifacts}/model_meta.json")
    frame = pd.read_csv(args.input).head(args.limit); batch_times = []; processed = 0
    for start in range(0, len(frame), args.batch_size):
        batch = frame.iloc[start:start + args.batch_size][CORE_FEATURES]; started = time.perf_counter(); detector.predict(batch); elapsed = time.perf_counter() - started; batch_times.append(elapsed); processed += len(batch)
    total = sum(batch_times); payload = {"dataset": "CIC-IDS2017", "samples": processed, "batch_size": args.batch_size, "flows_per_second": processed / total if total else None, "batch_latency_ms": percentiles([value * 1000 for value in batch_times]), "queue_depth": None, "packets_per_second": None, "cpu_percent": None, "memory_mb": None, "method": "wall-clock batch detector.predict on this host"}
    write_json_csv(payload, Path(args.output_dir) / "performance_results.json", Path(args.output_dir) / "performance_results.csv"); print(payload)

if __name__ == "__main__": main()
