#!/usr/bin/env python3
"""Prepare CIC-IDS2017 CSV files without generating substitute data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_pipeline import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="One or more real CIC-IDS2017 CSV files")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    for path in args.csv:
        if not Path(path).exists():
            parser.error(f"Dataset file not found: {path}. Supply the real CIC-IDS2017 CSV.")
    stats = prepare_dataset(args.csv, args.output_dir)
    print(f"Prepared {stats['total_samples']} measured rows in {args.output_dir}")


if __name__ == "__main__":
    main()
