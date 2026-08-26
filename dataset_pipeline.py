"""Reproducible CIC-IDS2017 preparation and leakage-aware split utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from data_loader import CORE_FEATURES, CSVFlowLoader


def prepare_dataset(paths: Sequence[str | Path], output_dir: str | Path, *, label_col: str = "Label", benign_label: str = "BENIGN") -> dict[str, Any]:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    loader = CSVFlowLoader(list(paths), label_col=label_col)
    frame = loader.load()
    if label_col not in frame:
        raise ValueError("CIC-IDS2017 preparation requires a Label column for evaluation")
    frame[label_col] = frame[label_col].astype(str).str.strip()
    train, validation, test = leakage_aware_split(frame, label_col=label_col, benign_label=benign_label)
    train.to_csv(output / "train.csv", index=False); validation.to_csv(output / "validation.csv", index=False); test.to_csv(output / "test.csv", index=False)
    stats = dataset_statistics(frame, train, validation, test, label_col=label_col, benign_label=benign_label)
    (output / "data_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    pd.DataFrame([stats]).to_csv(output / "data_statistics.csv", index=False)
    return stats


def leakage_aware_split(frame: pd.DataFrame, *, label_col: str = "Label", benign_label: str = "BENIGN", train_fraction: float = 0.60, validation_fraction: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction and validation_fraction must leave a non-empty test split")
    data = frame.copy()
    if "Timestamp" in data.columns:
        parsed = pd.to_datetime(data["Timestamp"], errors="coerce")
        data = data.assign(_sort_timestamp=parsed).sort_values(["_sort_timestamp"], kind="stable").drop(columns=["_sort_timestamp"])
    else:
        # Stable input order is intentional: callers should pass files in chronological order.
        data = data.reset_index(drop=True)
    benign = data[data[label_col].str.upper() == benign_label.upper()]
    attack = data[data[label_col].str.upper() != benign_label.upper()]
    n_train = max(1, int(len(data) * train_fraction)); n_validation = max(1, int(len(data) * validation_fraction))
    # Training is benign-only; validation and test retain labels and are contiguous in input order.
    train = benign.iloc[: min(n_train, len(benign))].copy()
    remaining = data.drop(index=train.index)
    n_val = min(n_validation, max(len(remaining) - 1, 1))
    validation = remaining.iloc[:n_val].copy(); test = remaining.iloc[n_val:].copy()
    if test.empty and not validation.empty:
        test = validation.tail(1).copy(); validation = validation.head(max(0, len(validation) - 1)).copy()
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def dataset_statistics(frame: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, *, label_col: str = "Label", benign_label: str = "BENIGN") -> dict[str, Any]:
    labels = frame[label_col].astype(str).str.strip() if label_col in frame else pd.Series(dtype=str)
    return {
        "dataset_name": "CIC-IDS2017",
        "total_samples": int(len(frame)),
        "training_samples": int(len(train)),
        "validation_samples": int(len(validation)),
        "test_samples": int(len(test)),
        "benign_samples": int((labels.str.upper() == benign_label.upper()).sum()),
        "attack_samples": int((labels.str.upper() != benign_label.upper()).sum()),
        "attack_categories": sorted(labels[labels.str.upper() != benign_label.upper()].unique().tolist()),
        "features": list(CORE_FEATURES),
        "feature_count": len(CORE_FEATURES),
        "missing_values": {str(key): int(value) for key, value in frame[CORE_FEATURES].isna().sum().items()},
        "class_distribution": {str(key): int(value) for key, value in labels.value_counts().items()},
        "split_strategy": "benign-only stable training prefix; validation and test are contiguous remainder ordered by Timestamp when available",
        "data_source": "User-supplied CIC-IDS2017 CSV files; no synthetic rows are generated",
    }
