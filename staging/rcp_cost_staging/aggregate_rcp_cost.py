#!/usr/bin/env python3
"""Aggregate RCP calibration-cost repeats and compare with SAFT training."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--training-summary", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def summarize(values: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    records = []
    for path in sorted(results_root.glob("*/result.json")):
        if path.parent.name.startswith("smoke_"):
            continue
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["_path"] = str(path)
        records.append(record)
    if not records:
        raise RuntimeError("No formal RCP cost results found")

    with Path(args.training_summary).open("r", encoding="utf-8") as handle:
        training = json.load(handle)
    training_hours = training["methods"]["saft"]["projected_training_hours"]["mean"]
    training_seconds = training_hours * 3600.0

    summary: Dict[str, object] = {
        "schema_version": 1,
        "saft_optimization_seconds": training_seconds,
        "saft_optimization_hours": training_hours,
        "runs": records,
        "modes": {},
    }
    for mode in ("precomputed", "online"):
        selected = [record for record in records if record["mode"] == mode]
        if not selected:
            continue
        seconds = [
            record["projected_calibration"]["total_seconds"] for record in selected
        ]
        memory = [record["memory_gib"]["peak_allocated"] for record in selected]
        mean_seconds = statistics.fmean(seconds)
        summary["modes"][mode] = {
            "repeats": len(selected),
            "calibration_seconds": summarize(seconds),
            "calibration_minutes": summarize([value / 60.0 for value in seconds]),
            "peak_allocated_gib": summarize(memory),
            "calibration_over_training_percent": 100.0
            * mean_seconds
            / training_seconds,
            "calibration_share_of_end_to_end_percent": 100.0
            * mean_seconds
            / (training_seconds + mean_seconds),
            "training_plus_calibration_hours": (
                training_seconds + mean_seconds
            )
            / 3600.0,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
