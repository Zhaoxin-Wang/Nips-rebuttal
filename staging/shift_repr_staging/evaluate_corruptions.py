#!/usr/bin/env python3
"""E1: corruption accuracy for CIFAR-10-C, CIFAR-100-C, and Tiny-ImageNet-C."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import common


STANDARD_15 = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]
VALIDATION_4 = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


class CIFARCorruptionSlice(Dataset):
    def __init__(
        self,
        images_path: str | Path,
        labels_path: str | Path,
        severity: int,
        transform: Callable,
    ) -> None:
        if severity not in range(1, 6):
            raise ValueError(severity)
        images = np.load(images_path, mmap_mode="r")
        labels = np.load(labels_path, mmap_mode="r")
        if images.shape[0] != 50_000 or images.shape[1:] != (32, 32, 3):
            raise RuntimeError(
                f"Unexpected CIFAR-C array {images_path}: {images.shape}"
            )
        start = (severity - 1) * 10_000
        stop = severity * 10_000
        self.images = images[start:stop]
        if labels.shape[0] == 50_000:
            self.labels = labels[start:stop]
        elif labels.shape[0] == 10_000:
            self.labels = labels
        else:
            raise RuntimeError(f"Unexpected labels shape: {labels.shape}")
        self.transform = transform

    def __len__(self) -> int:
        return 10_000

    def __getitem__(self, index: int):
        image = Image.fromarray(np.asarray(self.images[index], dtype=np.uint8))
        return self.transform(image), int(self.labels[index])


def loader(dataset: Dataset, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        # A fresh loader is constructed for every corruption/severity slice.
        # Persistent workers would keep the multiprocessing pipes alive until
        # cyclic GC runs and can exhaust the process file-descriptor limit over
        # the full matrix.
        persistent_workers=False,
        worker_init_fn=common.worker_init_fn,
    )


def resolve_tiny_root(path: str | Path) -> Path:
    root = Path(path)
    candidates = [root, root / "Tiny-ImageNet-C", root / "tiny-imagenet-c"]
    for candidate in candidates:
        if all((candidate / corruption).is_dir() for corruption in STANDARD_15):
            return candidate
    raise FileNotFoundError(
        f"Could not locate Tiny-ImageNet-C under {root}; expected corruption directories"
    )


def clean_dataset(dataset_name: str, root: str, transform: Callable) -> Dataset:
    if dataset_name == "cifar10c":
        return datasets.CIFAR10(root, train=False, download=False, transform=transform)
    if dataset_name == "cifar100c":
        return datasets.CIFAR100(
            root, train=False, download=False, transform=transform
        )
    if dataset_name == "tinyimagenetc":
        return datasets.ImageFolder(root, transform=transform)
    raise ValueError(dataset_name)


def available_corruptions(dataset_name: str, root: Path) -> list[str]:
    if dataset_name in {"cifar10c", "cifar100c"}:
        available = [
            name for name in STANDARD_15 + VALIDATION_4 if (root / f"{name}.npy").is_file()
        ]
    else:
        available = [
            name for name in STANDARD_15 + VALIDATION_4 if (root / name).is_dir()
        ]
    missing = [name for name in STANDARD_15 if name not in available]
    if missing:
        raise RuntimeError(f"Missing standard corruption types: {missing}")
    return available


def corruption_dataset(
    dataset_name: str,
    root: Path,
    corruption: str,
    severity: int,
    transform: Callable,
) -> Dataset:
    if dataset_name in {"cifar10c", "cifar100c"}:
        return CIFARCorruptionSlice(
            root / f"{corruption}.npy",
            root / "labels.npy",
            severity,
            transform,
        )
    directory = root / corruption / str(severity)
    dataset = datasets.ImageFolder(str(directory), transform=transform)
    if len(dataset) != 10_000:
        raise RuntimeError(
            f"Expected 10,000 Tiny-ImageNet-C images in {directory}, found {len(dataset)}"
        )
    if len(dataset.classes) != 200:
        raise RuntimeError(
            f"Expected 200 Tiny-ImageNet-C classes in {directory}, "
            f"found {len(dataset.classes)}"
        )
    return dataset


CSV_FIELDS = [
    "dataset",
    "model",
    "label",
    "corruption",
    "corruption_role",
    "severity",
    "examples",
    "correct",
    "accuracy",
    "seconds",
]


def load_partial(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["cifar10c", "cifar100c", "tinyimagenetc"],
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corruption-root", required=True)
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-names", nargs="+")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-tolerance-pp", type=float, default=0.10)
    parser.add_argument("--checkpoint-sha256", action="store_true")
    args = parser.parse_args()

    common.set_seed(args.seed)
    source_dir, all_specs, manifest_payload = common.load_manifest(args.manifest)
    if args.model_names:
        by_name = {spec.name: spec for spec in all_specs}
        specs = [by_name[name] for name in args.model_names]
    else:
        specs = all_specs
    protocol = common.require_shared_input_protocol(specs)
    expected_dataset = {
        "cifar10c": "cifar10",
        "cifar100c": "cifar100",
        "tinyimagenetc": "tinyimagenet",
    }[args.dataset]
    if protocol.dataset != expected_dataset:
        raise ValueError(
            f"Checkpoint/dataset mismatch: manifest={protocol.dataset}, "
            f"evaluation={args.dataset}"
        )

    corruption_root = Path(args.corruption_root)
    if args.dataset == "tinyimagenetc":
        corruption_root = resolve_tiny_root(corruption_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / f"{args.dataset}_details_partial.csv"
    rows = load_partial(detail_path)
    completed = {
        (row["model"], row["corruption"], int(row["severity"])) for row in rows
    }
    corruption_names = available_corruptions(args.dataset, corruption_root)
    transform = transforms.Compose(
        [
            transforms.Resize((protocol.image_size, protocol.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(protocol.mean, protocol.std),
        ]
    )
    clean_loader = loader(
        clean_dataset(args.dataset, args.clean_root, transform),
        args.batch_size,
        args.workers,
    )
    device = torch.device("cuda")
    provenance = {}
    clean_results = {}
    for spec in specs:
        model = common.build_loaded_model(source_dir, spec).to(device).eval()
        clean = common.evaluate_accuracy(model, clean_loader, device)
        common.validate_expected_clean(
            spec, float(clean["accuracy"]), args.clean_tolerance_pp
        )
        clean_results[spec.name] = clean
        provenance[spec.name] = common.checkpoint_provenance(
            spec.checkpoint, include_sha256=args.checkpoint_sha256
        )
        for corruption in corruption_names:
            for severity in range(1, 6):
                key = (spec.name, corruption, severity)
                if key in completed:
                    continue
                dataset = corruption_dataset(
                    args.dataset,
                    corruption_root,
                    corruption,
                    severity,
                    transform,
                )
                started = time.monotonic()
                result = common.evaluate_accuracy(
                    model,
                    loader(dataset, args.batch_size, args.workers),
                    device,
                )
                seconds = time.monotonic() - started
                row = {
                    "dataset": args.dataset,
                    "model": spec.name,
                    "label": spec.label,
                    "corruption": corruption,
                    "corruption_role": (
                        "standard_test"
                        if corruption in STANDARD_15
                        else "validation_extra"
                    ),
                    "severity": severity,
                    "examples": result["examples"],
                    "correct": result["correct"],
                    "accuracy": f'{float(result["accuracy"]):.6f}',
                    "seconds": f"{seconds:.6f}",
                }
                rows.append(row)
                completed.add(key)
                write_rows(detail_path, rows)
                print(
                    f"dataset={args.dataset} model={spec.name} "
                    f"corruption={corruption} severity={severity} "
                    f"accuracy={float(result['accuracy']):.4f}",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()

    summaries = {}
    for spec in specs:
        model_rows = [row for row in rows if row["model"] == spec.name]
        standard_rows = [
            row for row in model_rows if row["corruption"] in STANDARD_15
        ]
        if len(standard_rows) != 75:
            raise RuntimeError(
                f"Incomplete standard corruption matrix for {spec.name}: "
                f"{len(standard_rows)}/75"
            )
        per_corruption = {}
        for corruption in corruption_names:
            selected = [
                float(row["accuracy"])
                for row in model_rows
                if row["corruption"] == corruption
            ]
            if len(selected) == 5:
                per_corruption[corruption] = float(np.mean(selected))
        summaries[spec.name] = {
            "label": spec.label,
            "clean": clean_results[spec.name],
            "checkpoint": provenance[spec.name],
            "mCA_standard15": float(
                np.mean([float(row["accuracy"]) for row in standard_rows])
            ),
            "mCA_all_available": float(
                np.mean([float(row["accuracy"]) for row in model_rows])
            ),
            "number_of_available_corruptions": len(corruption_names),
            "per_corruption_mean_over_severity": per_corruption,
            "fog_mean": per_corruption["fog"],
            "contrast_mean": per_corruption["contrast"],
        }

    payload = {
        "status": "complete",
        "experiment": "E1_corruption",
        "dataset": args.dataset,
        "primary_metric": (
            "mCA_standard15: unweighted mean accuracy across the standard "
            "15 corruptions and 5 severity levels"
        ),
        "available_corruptions": corruption_names,
        "standard_15": STANDARD_15,
        "validation_4": [
            name for name in VALIDATION_4 if name in corruption_names
        ],
        "manifest": manifest_payload,
        "models": summaries,
    }
    common.atomic_json(output_dir / f"{args.dataset}_summary.json", payload)
    final_detail = output_dir / f"{args.dataset}_details.csv"
    write_rows(final_detail, rows)
    summary_csv = output_dir / f"{args.dataset}_summary.csv"
    summary_fields = [
        "dataset",
        "model",
        "label",
        "clean_accuracy",
        "mCA_standard15",
        "mCA_all_available",
        "fog_mean",
        "contrast_mean",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for spec in specs:
            item = summaries[spec.name]
            writer.writerow(
                {
                    "dataset": args.dataset,
                    "model": spec.name,
                    "label": spec.label,
                    "clean_accuracy": f"{item['clean']['accuracy']:.6f}",
                    "mCA_standard15": f"{item['mCA_standard15']:.6f}",
                    "mCA_all_available": f"{item['mCA_all_available']:.6f}",
                    "fog_mean": f"{item['fog_mean']:.6f}",
                    "contrast_mean": f"{item['contrast_mean']:.6f}",
                }
            )
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
