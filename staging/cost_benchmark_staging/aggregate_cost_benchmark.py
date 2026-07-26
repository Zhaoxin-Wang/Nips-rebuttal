#!/usr/bin/env python3
"""Aggregate short-run cost benchmark repeats."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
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
    root = Path(args.results_root)
    records = []
    for path in sorted(root.glob("*/result.json")):
        if path.parent.name.startswith("smoke_"):
            continue
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["_path"] = str(path)
        records.append(record)
    if not records:
        raise RuntimeError(f"No result.json files under {root}")

    summary: Dict[str, object] = {
        "schema_version": 1,
        "runs": records,
        "methods": {},
    }
    for mode in ("saft", "lora", "full"):
        selected = [record for record in records if record["mode"] == mode]
        if not selected:
            continue
        memory_allocated = [
            record["memory_gib"]["peak_allocated"] for record in selected
        ]
        memory_reserved = [
            record["memory_gib"]["peak_reserved"] for record in selected
        ]
        wall_step = [
            record["seconds_per_step"]["wall"]["mean"] for record in selected
        ]
        gpu_step = [
            record["seconds_per_step"]["gpu"]["mean"] for record in selected
        ]
        projected_hours = [
            record["projected_training_time"]["wall_hours_from_mean"]
            for record in selected
        ]
        summary["methods"][mode] = {
            "repeats": len(selected),
            "peak_allocated_gib": summarize(memory_allocated),
            "peak_reserved_gib": summarize(memory_reserved),
            "wall_seconds_per_step": summarize(wall_step),
            "gpu_seconds_per_step": summarize(gpu_step),
            "projected_training_hours": summarize(projected_hours),
            "parameters": selected[0]["parameters"],
        }

    full = summary["methods"].get("full")
    if full:
        full_memory = full["peak_allocated_gib"]["mean"]
        full_time = full["projected_training_hours"]["mean"]
        for method in summary["methods"].values():
            method["relative_to_full"] = {
                "peak_allocated_memory": (
                    method["peak_allocated_gib"]["mean"] / full_memory
                ),
                "projected_training_time": (
                    method["projected_training_hours"]["mean"] / full_time
                ),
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
