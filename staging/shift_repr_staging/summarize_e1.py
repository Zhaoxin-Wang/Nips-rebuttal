#!/usr/bin/env python3
"""Build the R1 4x3 mCA table and fog/contrast evidence from E1 summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DATASETS = [
    ("cifar10c", "CIFAR-10-C"),
    ("cifar100c", "CIFAR-100-C"),
    ("tinyimagenetc", "Tiny-ImageNet-C"),
]
MODELS = [
    ("pretrained", "Pretrained"),
    ("full", "Full-AT"),
    ("lora", "LoRA-AT"),
    ("saft", "SAFT"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    source_paths = {}
    for dataset_key, _ in DATASETS:
        path = results_root / dataset_key / f"{dataset_key}_summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise RuntimeError(f"Incomplete E1 summary: {path}")
        if payload.get("dataset") != dataset_key:
            raise RuntimeError(f"Dataset mismatch in {path}")
        summaries[dataset_key] = payload["models"]
        source_paths[dataset_key] = str(path.resolve())

    mca_csv = output_dir / "E1_R1_mca_12cells.csv"
    with mca_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = ["model"] + [key for key, _ in DATASETS]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model_key, model_label in MODELS:
            writer.writerow(
                {
                    "model": model_label,
                    **{
                        dataset_key: (
                            f"{summaries[dataset_key][model_key]['mCA_standard15']:.6f}"
                        )
                        for dataset_key, _ in DATASETS
                    },
                }
            )

    fog_contrast_csv = output_dir / "E1_fog_contrast.csv"
    fog_contrast_rows = []
    with fog_contrast_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = ["dataset", "model", "fog_mean", "contrast_mean"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset_key, dataset_label in DATASETS:
            for model_key, model_label in MODELS:
                item = summaries[dataset_key][model_key]
                row = {
                    "dataset": dataset_label,
                    "model": model_label,
                    "fog_mean": f"{item['fog_mean']:.6f}",
                    "contrast_mean": f"{item['contrast_mean']:.6f}",
                }
                fog_contrast_rows.append(row)
                writer.writerow(row)

    lines = [
        "# E1 corruption results for R1",
        "",
        "Primary metric: unweighted mean accuracy across the standard 15 "
        "corruptions and all five severity levels.",
        "",
        "| Model | CIFAR-10-C mCA | CIFAR-100-C mCA | Tiny-ImageNet-C mCA |",
        "|---|---:|---:|---:|",
    ]
    for model_key, model_label in MODELS:
        values = [
            summaries[dataset_key][model_key]["mCA_standard15"]
            for dataset_key, _ in DATASETS
        ]
        lines.append(
            f"| {model_label} | {values[0]:.2f} | {values[1]:.2f} | "
            f"{values[2]:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Fog and contrast",
            "",
            "| Dataset | Model | Fog | Contrast |",
            "|---|---|---:|---:|",
        ]
    )
    for row in fog_contrast_rows:
        lines.append(
            f"| {row['dataset']} | {row['model']} | "
            f"{float(row['fog_mean']):.2f} | "
            f"{float(row['contrast_mean']):.2f} |"
        )

    lines.extend(["", "## Rebuttal-ready factual sentence", ""])
    sentence_parts = []
    for dataset_key, dataset_label in DATASETS:
        saft = summaries[dataset_key]["saft"]
        full = summaries[dataset_key]["full"]
        lora = summaries[dataset_key]["lora"]
        sentence_parts.append(
            f"on {dataset_label}, SAFT scored {saft['fog_mean']:.2f}/"
            f"{saft['contrast_mean']:.2f} on fog/contrast, compared with "
            f"{full['fog_mean']:.2f}/{full['contrast_mean']:.2f} for Full-AT "
            f"and {lora['fog_mean']:.2f}/{lora['contrast_mean']:.2f} for LoRA-AT"
        )
    lines.append("; ".join(sentence_parts) + ".")
    (output_dir / "E1_R1_TABLE.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (output_dir / "E1_R1_summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "metric": (
                    "unweighted mean accuracy over the standard 15 corruptions "
                    "and five severity levels"
                ),
                "source_summaries": source_paths,
                "mca_table_csv": str(mca_csv.resolve()),
                "fog_contrast_csv": str(fog_contrast_csv.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
