#!/usr/bin/env python3
"""Evaluate the preserved autoencoder on real, labeled CIC-IDS2017 rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_loader import CORE_FEATURES
from inference import AnomalyDetector
from metrics import calibration_results, classification_metrics, write_json_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--validation", default="data/processed/validation.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    test_path = Path(args.test); validation_path = Path(args.validation)
    if not test_path.exists() or not validation_path.exists():
        parser.error("Real processed test and validation CSVs are required. Run scripts/prepare_dataset.py first.")
    test = pd.read_csv(test_path); validation = pd.read_csv(validation_path)
    if "Label" not in test or "Label" not in validation:
        parser.error("Both files must contain the CIC-IDS2017 Label column.")
    detector = AnomalyDetector(model_path=f"{args.artifacts}/autoencoder.pt", scaler_path=f"{args.artifacts}/scaler.joblib", meta_path=f"{args.artifacts}/model_meta.json")
    test_predictions = detector.predict(test[CORE_FEATURES]); val_predictions = detector.predict(validation[CORE_FEATURES])
    y_true = (test["Label"].astype(str).str.upper() != "BENIGN").to_numpy()
    validation_benign = validation[validation["Label"].astype(str).str.upper() == "BENIGN"]
    if validation_benign.empty:
        parser.error("Validation split contains no benign rows; cannot calibrate a benign baseline.")
    validation_losses = detector.predict(validation_benign[CORE_FEATURES])["reconstruction_loss"].to_numpy()
    test_losses = test_predictions["reconstruction_loss"].to_numpy()
    rows = calibration_results(y_true, validation_losses, test_losses)
    selected = next((row for row in rows if abs(float(row["sigma"]) - 3.0) < 1e-9), rows[0])
    base_metrics = classification_metrics(y_true, test_losses > detector.tau, test_losses)
    payload = {"dataset": "CIC-IDS2017", "test_file": str(test_path), "validation_file": str(validation_path), "selected_threshold": float(detector.tau), "metrics": base_metrics, "threshold_calibration": rows}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    write_json_csv(payload, out / "evaluation_results.json", out / "evaluation_results.csv")
    pd.DataFrame(rows).to_csv(out / "threshold_results.csv", index=False)
    _charts(y_true.astype(int), test_losses, detector.tau, out)
    (Path(args.artifacts) / "threshold.json").write_text(json.dumps({"threshold": float(detector.tau), "selection": "preserved model metadata threshold; calibration rows are reported for validation review"}, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=float))


def _charts(y_true: np.ndarray, scores: np.ndarray, threshold: float, out: Path) -> None:
    pred = scores > threshold
    cm = np.array([[int(((y_true == 0) & (pred == 0)).sum()), int(((y_true == 0) & (pred == 1)).sum())], [int(((y_true == 1) & (pred == 0)).sum()), int(((y_true == 1) & (pred == 1)).sum())]])
    fig, ax = plt.subplots(figsize=(4.8, 4)); image = ax.imshow(cm, cmap="Blues"); fig.colorbar(image, ax=ax); ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"], xlabel="Predicted", ylabel="Actual", title="Measured confusion matrix")
    for (row, col), value in np.ndenumerate(cm): ax.text(col, row, value, ha="center", va="center")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)
    order = np.argsort(-scores); truth = y_true[order]; positives = max(int(y_true.sum()), 1); negatives = max(int(len(y_true) - y_true.sum()), 1); tp = np.cumsum(truth); fp = np.cumsum(1 - truth)
    fig, ax = plt.subplots(figsize=(5.2, 4)); ax.plot(fp / negatives, tp / positives, label="Measured scores"); ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Measured ROC curve"); ax.legend(); fig.tight_layout(); fig.savefig(out / "roc_curve.png", dpi=150); plt.close(fig)
    precision = tp / np.maximum(tp + fp, 1); recall = tp / positives
    fig, ax = plt.subplots(figsize=(5.2, 4)); ax.plot(recall, precision, label="Measured scores"); ax.set(xlabel="Recall", ylabel="Precision", title="Measured precision-recall curve"); ax.legend(); fig.tight_layout(); fig.savefig(out / "precision_recall_curve.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
