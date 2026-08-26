"""Measured evaluation and performance helpers used by scripts and APIs."""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def _area(y: np.ndarray, x: np.ndarray) -> float:
    integrator = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if integrator is None:
        raise RuntimeError("NumPy does not provide trapezoidal integration")
    return float(integrator(y, x))


def classification_metrics(y_true: Sequence[int | bool], y_pred: Sequence[int | bool], scores: Sequence[float] | None = None) -> dict[str, float | int | None]:
    truth = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    tp = int(np.sum(truth & pred)); tn = int(np.sum(~truth & ~pred)); fp = int(np.sum(~truth & pred)); fn = int(np.sum(truth & ~pred))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    accuracy = (tp + tn) / len(truth) if len(truth) else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    fpr = fp / (fp + tn) if fp + tn else None
    fnr = fn / (fn + tp) if fn + tp else None
    result: dict[str, Any] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "fpr": fpr, "fnr": fnr}
    if scores is not None:
        result.update(roc_pr_auc(truth.astype(int), np.asarray(scores, dtype=float)))
    return result


def roc_pr_auc(y_true: Sequence[int], scores: Sequence[float]) -> dict[str, float | None]:
    truth = np.asarray(y_true, dtype=int); values = np.asarray(scores, dtype=float)
    if len(truth) != len(values):
        raise ValueError("y_true and scores must have the same length")
    positives = int(truth.sum()); negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return {"roc_auc": None, "pr_auc": None}
    order = np.argsort(-values, kind="stable")
    sorted_truth = truth[order]
    tp = np.cumsum(sorted_truth); fp = np.cumsum(1 - sorted_truth)
    tpr = np.r_[0.0, tp / positives, 1.0]; fpr = np.r_[0.0, fp / negatives, 1.0]
    roc_auc = _area(tpr, fpr)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    pr_auc = _area(np.r_[1.0, precision, 0.0], np.r_[0.0, recall, 1.0])
    return {"roc_auc": roc_auc, "pr_auc": pr_auc}


def calibration_results(y_true: Sequence[int | bool], validation_losses: Sequence[float], test_losses: Sequence[float], sigmas: Iterable[float] = (2, 2.5, 3, 3.5, 4)) -> list[dict[str, Any]]:
    baseline = np.asarray(validation_losses, dtype=float)
    test = np.asarray(test_losses, dtype=float)
    mu = float(np.mean(baseline)); sigma = float(np.std(baseline))
    rows = []
    for multiplier in sigmas:
        threshold = mu + float(multiplier) * sigma
        pred = test > threshold
        metrics = classification_metrics(y_true, pred, test)
        rows.append({"sigma": float(multiplier), "threshold": threshold, **metrics})
    return rows


def percentiles(samples: Sequence[float]) -> dict[str, float | None]:
    values = np.asarray(list(samples), dtype=float)
    if not len(values):
        return {"mean": None, "p50": None, "p95": None, "p99": None}
    return {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99))}


def write_json_csv(rows: Mapping[str, Any] | Sequence[Mapping[str, Any]], json_path: str | Path, csv_path: str | Path) -> None:
    json_dest = Path(json_path); csv_dest = Path(csv_path); json_dest.parent.mkdir(parents=True, exist_ok=True); csv_dest.parent.mkdir(parents=True, exist_ok=True)
    with json_dest.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, default=_json_default)
    records = [rows] if isinstance(rows, Mapping) else list(rows)
    if records:
        keys = sorted({key for record in records for key in record})
        with csv_dest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys); writer.writeheader(); writer.writerows(records)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    return str(value)
