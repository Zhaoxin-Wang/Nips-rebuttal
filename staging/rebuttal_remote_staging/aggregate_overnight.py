#!/usr/bin/env python3
"""Create an atomic, human-readable snapshot of the overnight runs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict


ROOT = Path("/mnt/data/dzh/DualLoRA/rebuttal_20260725_night_001")
RESULTS = ROOT / "results"
PRIMARY = ("adv_seed42", "clean_seed42", "magnitude_seed42", "random_seed42")
QUEUED = ("adv_seed113", "adv_seed456", "adv_seed777", "adv_seed130")


def load_json(path: Path) -> Dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def last_event(path: Path) -> Dict[str, Any] | None:
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            buffer = b""
            while position > 0:
                position -= 1
                handle.seek(position)
                byte = handle.read(1)
                if byte == b"\n" and buffer:
                    return json.loads(buffer[::-1].decode("utf-8"))
                buffer += byte
            if buffer:
                return json.loads(buffer[::-1].decode("utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return None


def percent(value: Any) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):.2f}"


def run_row(name: str) -> Dict[str, Any]:
    run_dir = RESULTS / name
    manifest = load_json(run_dir / "manifest.json") or {}
    latest = load_json(run_dir / "latest_result.json") or {}
    final = load_json(run_dir / "final_summary.json")
    event = last_event(run_dir / "metrics.jsonl") or {}
    clean = latest.get("clean", {})
    pgd = latest.get("pgd", {})
    audit = latest.get("audit", final.get("audit", {}) if final else {})
    selection = manifest.get("selection", {})
    overlap = manifest.get("overlap_with_adv", {})
    return {
        "run": name,
        "status": "complete" if final else event.get("event", "queued"),
        "epoch": latest.get("epoch", event.get("epoch", "-")),
        "clean_percent": percent(clean.get("accuracy")),
        "pgd20_percent": percent(pgd.get("accuracy")),
        "sparse_pass": audit.get("strict_sparse_update_pass", "-"),
        "unselected_max_change": audit.get("unselected_max_abs_change", "-"),
        "other_max_change": audit.get("other_max_abs_change", "-"),
        "peak_allocated_gib": latest.get(
            "peak_allocated_gib", final.get("peak_allocated_gib", "-") if final else "-"
        ),
        "effective_coordinates": selection.get("coordinates", "-"),
        "fraction_percent": (
            100.0 * selection["coordinate_fraction"]
            if "coordinate_fraction" in selection
            else "-"
        ),
        "adv_row_overlap_percent": (
            100.0 * overlap["row_overlap_over_selected"]
            if "row_overlap_over_selected" in overlap
            else "-"
        ),
        "last_event": event,
    }


def format_value(value: Any, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    rows = [run_row(name) for name in PRIMARY + QUEUED]
    snapshot = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs": rows,
    }
    json_path = RESULTS / "OVERNIGHT_STATUS.json"
    json_tmp = json_path.with_suffix(".json.tmp")
    with json_tmp.open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2, sort_keys=True)
        handle.write("\n")
    json_tmp.replace(json_path)

    lines = [
        "# NeurIPS 23359 overnight rebuttal experiments",
        "",
        f"Last updated: {snapshot['updated']}",
        "",
        "| Run | State | Epoch | Clean % | PGD20 % | Strict sparse | Peak GiB | Adv-row overlap % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run} | {status} | {epoch} | {clean_percent} | {pgd20_percent} | "
            "{sparse_pass} | {peak} | {overlap} |".format(
                run=row["run"],
                status=row["status"],
                epoch=row["epoch"],
                clean_percent=row["clean_percent"],
                pgd20_percent=row["pgd20_percent"],
                sparse_pass=row["sparse_pass"],
                peak=format_value(row["peak_allocated_gib"]),
                overlap=format_value(row["adv_row_overlap_percent"], 2),
            )
        )
    lines.extend(
        [
            "",
            "All formal runs use the same clean checkpoint (96.26% initial clean accuracy),",
            "the same 3,935,232-coordinate budget (4.6214% of all model parameters),",
            "PGD-10 adversarial training, and PGD-20 evaluation.",
            "",
            "A result is rebuttal-ready only when `Strict sparse` is `True`, meaning both",
            "unselected target coordinates and every non-target parameter remained unchanged.",
            "",
        ]
    )
    markdown_path = RESULTS / "OVERNIGHT_STATUS.md"
    markdown_tmp = markdown_path.with_suffix(".md.tmp")
    markdown_tmp.write_text("\n".join(lines), encoding="utf-8")
    markdown_tmp.replace(markdown_path)


if __name__ == "__main__":
    main()
