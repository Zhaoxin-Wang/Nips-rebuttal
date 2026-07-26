#!/usr/bin/env python3
"""Select the shared initialization strictly by CINIC validation accuracy."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from cinic_common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    candidates = []
    for name in args.candidate:
        run_dir = root / "run" / name
        summary = json.loads((run_dir / "summary.json").read_text())
        candidates.append(
            {
                "name": name,
                "validation_accuracy": summary["best_validation_accuracy"],
                "epoch": summary["best_epoch"],
                "checkpoint": str(run_dir / "best_clean.pth"),
            }
        )
    winner = max(candidates, key=lambda item: item["validation_accuracy"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner["checkpoint"], output)
    report = {
        "selection_split": "CINIC-10 valid",
        "selection_metric": "clean accuracy",
        "candidates": candidates,
        "winner": winner,
        "output_checkpoint": str(output),
        "test_split_used_for_selection": False,
    }
    write_json(output.with_suffix(".selection.json"), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

