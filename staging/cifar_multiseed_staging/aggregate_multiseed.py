#!/usr/bin/env python3
"""Aggregate three log-backed seeds as mean ± sample standard deviation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from cinic_common import write_json


METHODS = ("full", "lora", "saft")
LABELS = {"full": "Full-AT", "lora": "LoRA-AT", "saft": "SAFT"}


def mean_std(values):
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values),
        "n": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 113, 456])
    args = parser.parse_args()
    root = Path(args.root)
    rows = []
    for method in METHODS:
        individual = []
        for seed in args.seeds:
            path = root / "runs" / f"{method}_seed{seed}" / "final_metrics.json"
            if not path.exists():
                raise FileNotFoundError(path)
            payload = json.loads(path.read_text())
            individual.append(
                {
                    "seed": seed,
                    "clean": payload["clean"]["accuracy"],
                    "pgd20": payload["pgd20"]["accuracy"],
                    "training_seconds": payload["training_seconds"],
                    "path": str(path),
                }
            )
        clean = mean_std([item["clean"] for item in individual])
        pgd20 = mean_std([item["pgd20"] for item in individual])
        rows.append(
            {
                "method": LABELS[method],
                "clean": clean,
                "pgd20": pgd20,
                "individual": individual,
            }
        )
    output = {
        "dataset": "CIFAR-10",
        "model": "ViT-B/4",
        "seeds": args.seeds,
        "standard_deviation": "sample standard deviation (ddof=1)",
        "autoattack": "not run",
        "rows": rows,
    }
    result_dir = root / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_dir / "multiseed_mean_std.json", output)
    lines = [
        "# ViT-B/4 CIFAR-10 multi-seed results",
        "",
        f"Seeds: {', '.join(map(str, args.seeds))}; values are mean ± sample std.",
        "",
        "| Method | Clean | PGD-20 |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f'| {row["method"]} | {row["clean"]["mean"]:.2f} ± '
            f'{row["clean"]["sample_std"]:.2f} | {row["pgd20"]["mean"]:.2f} ± '
            f'{row["pgd20"]["sample_std"]:.2f} |'
        )
    (result_dir / "multiseed_mean_std.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
