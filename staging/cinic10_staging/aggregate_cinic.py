#!/usr/bin/env python3
"""Aggregate only measured Full-AT, LoRA-AT, and SAFT CINIC-10 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cinic_common import write_json


METHODS = ("full", "lora", "saft")
LABELS = {"full": "Full-AT", "lora": "LoRA-AT", "saft": "SAFT"}


def read_json(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--skip-autoattack", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    rows = []
    for method in METHODS:
        train_path = root / "run" / method / "final_metrics.json"
        aa_path = root / "results" / f"{method}_autoattack.json"
        if not train_path.exists():
            continue
        train = read_json(train_path)
        aa = read_json(aa_path) if aa_path.exists() and not args.skip_autoattack else None
        rows.append(
            {
                "method": LABELS[method],
                "clean": train["clean"]["accuracy"],
                "pgd20": train["pgd20"]["accuracy"],
                "autoattack": aa["autoattack_accuracy"] if aa else None,
                "trainable_parameters": train["trainable_parameters"],
                "trainable_percent": train["trainable_percent"],
                "training_hours": train["training_seconds"] / 3600.0,
                "peak_memory_gib": train["training_peak_memory_bytes"] / (1024**3),
                "source": "measured log-backed CINIC-10 run",
            }
        )
    payload = {
        "dataset": "CINIC-10",
        "model": "ViT-B/4",
        "train_split": "train (90000 images)",
        "validation_split": "valid (90000 images; clean initialization selection only)",
        "test_split": "test (90000 images)",
        "autoattack_requested": not args.skip_autoattack,
        "rows": rows,
    }
    write_json(root / "results" / "cinic10_comparison.json", payload)
    lines = [
        "# CINIC-10 comparison",
        "",
        "All values below are newly measured from the linked run artifacts.",
        "",
        "| Method | Clean | PGD-20 | AutoAttack | Trainable % | Time (h) | Peak GPU GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        aa_text = (
            "not run"
            if args.skip_autoattack
            else ("running" if row["autoattack"] is None else f'{row["autoattack"]:.2f}')
        )
        lines.append(
            f'| {row["method"]} | {row["clean"]:.2f} | {row["pgd20"]:.2f} | '
            f'{aa_text} | {row["trainable_percent"]:.3f} | '
            f'{row["training_hours"]:.2f} | {row["peak_memory_gib"]:.2f} |'
        )
    (root / "results" / "cinic10_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
