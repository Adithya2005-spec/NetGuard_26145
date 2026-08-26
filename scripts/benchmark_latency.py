#!/usr/bin/env python3
"""Measure inference latency on real processed flow rows."""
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
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--input", default="data/processed/test.csv"); parser.add_argument("--artifacts", default="artifacts"); parser.add_argument("--output-dir", default="artifacts/results"); parser.add_argument("--limit", type=int, default=1000); args = parser.parse_args()
    if not Path(args.input).exists(): parser.error("A real processed CSV is required; run scripts/prepare_dataset.py first.")
    detector = AnomalyDetector(model_path=f"{args.artifacts}/autoencoder.pt", scaler_path=f"{args.artifacts}/scaler.joblib", meta_path=f"{args.artifacts}/model_meta.json")
    frame = pd.read_csv(args.input).head(args.limit); samples = []
    for _, row in frame.iterrows():
        started = time.perf_counter(); detector.predict(pd.DataFrame([row[CORE_FEATURES].to_dict()])); samples.append((time.perf_counter() - started) * 1000)
    metrics = {"dataset": "CIC-IDS2017", "samples": len(samples), "inference_latency_ms": percentiles(samples), "method": "wall-clock per-row detector.predict on this host"}
    write_json_csv(metrics, Path(args.output_dir) / "latency_results.json", Path(args.output_dir) / "latency_results.csv"); print(metrics)

if __name__ == "__main__": main()
