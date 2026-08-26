#!/usr/bin/env python3
"""Compatibility entrypoint for the preserved autoencoder training pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/train.csv")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if not Path(args.data).exists():
        parser.error("Training CSV not found. Run scripts/prepare_dataset.py with real CIC-IDS2017 data first.")
    train.main(csv_path=args.data, epochs=args.epochs)


if __name__ == "__main__": main()
