#!/usr/bin/env python3
"""Aggregate completed adversarial-shift summaries into rebuttal tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


MODELS = [
    ("pretrained", "Pretrained"),
    ("full", "Full-AT"),
    ("lora", "LoRA-AT"),
    ("saft", "SAFT"),
]
DATASETS = [
    ("cifar10c", "CIFAR-10-C"),
    ("cifar100c", "CIFAR-100-C"),
    ("tinyimagenetc", "Tiny-ImageNet-C"),
]


def load_complete(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"Incomplete summary: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.results_root)
    natural = load_complete(
        root / "natural" / "natural_shift_pgd_summary.json"
    )
    corruptions = {
        key: load_complete(root / key / f"{key}_pgd_summary.json")
        for key, _ in DATASETS
    }

    lines = [
        "# PGD-20 under distribution shift",
        "",
        "Attack: one-restart PGD-20, L-infinity epsilon 8/255, step 2/255, "
        "random start, pixel-space [0,1] clipping.",
        "",
        "## Natural shifts",
        "",
        "| Model | CIFAR-10.1 clean | CIFAR-10.1 PGD-20 | "
        "CINIC ImageNet clean | CINIC ImageNet PGD-20 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_key, model_label in MODELS[1:]:
        c101 = natural["models"][model_key]["cifar10.1_v6_full"]
        cinic = natural["models"][model_key]["cinic10_imagenet_balanced"]
        lines.append(
            f"| {model_label} | {c101['clean_accuracy']:.2f} | "
            f"{c101['pgd20_accuracy']:.2f} | "
            f"{cinic['clean_accuracy']:.2f} | "
            f"{cinic['pgd20_accuracy']:.2f} |"
        )

    lines.extend(
        [
            "",
            "CIFAR-10.1 uses all 2,000 images. CINIC uses a fixed "
            "class-balanced 10,000-image subset of its 70,000 ImageNet-origin "
            "test images.",
            "",
            "## Corruption plus adversarial perturbation",
            "",
            "Each entry is the unweighted mean over the standard 15 "
            "corruptions at severity 5. Every corruption uses the same fixed "
            "class-balanced 1,000-example subset.",
            "",
            "| Model | CIFAR-10-C clean/PGD-20 | CIFAR-100-C clean/PGD-20 | "
            "Tiny-ImageNet-C clean/PGD-20 |",
            "|---|---:|---:|---:|",
        ]
    )
    for model_key, model_label in MODELS:
        values = []
        for dataset_key, _ in DATASETS:
            item = corruptions[dataset_key]["models"][model_key]
            values.append(
                f"{item['mean_clean_accuracy']:.2f}/"
                f"{item['mean_pgd20_accuracy']:.2f}"
            )
        lines.append(
            f"| {model_label} | {values[0]} | {values[1]} | {values[2]} |"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
