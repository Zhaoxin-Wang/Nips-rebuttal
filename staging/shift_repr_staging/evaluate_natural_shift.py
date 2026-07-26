#!/usr/bin/env python3
"""E2: evaluate CIFAR-10 AT checkpoints on CIFAR-10.1 v6 and CINIC-10 ImageNet."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import common


class CIFAR101(Dataset):
    def __init__(
        self,
        images_path: str | Path,
        labels_path: str | Path,
        transform: Callable,
    ) -> None:
        self.images = np.load(images_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        if self.images.shape != (2000, 32, 32, 3):
            raise RuntimeError(f"Unexpected CIFAR-10.1 v6 shape: {self.images.shape}")
        if self.labels.shape != (2000,):
            raise RuntimeError(f"Unexpected CIFAR-10.1 v6 labels: {self.labels.shape}")
        if set(np.unique(self.labels).tolist()) != set(range(10)):
            raise RuntimeError("Unexpected CIFAR-10.1 v6 label set")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.fromarray(np.asarray(self.images[index], dtype=np.uint8))
        return self.transform(image), int(self.labels[index])


class CINICImageNetSubset(Dataset):
    _CIFAR_NAME = re.compile(r"^cifar-?10-", flags=re.IGNORECASE)

    def __init__(self, root: str | Path, transform: Callable) -> None:
        source = datasets.ImageFolder(str(root))
        self.classes = source.classes
        self.class_to_idx = source.class_to_idx
        self.loader = source.loader
        self.transform = transform
        self.samples = [
            (path, label)
            for path, label in source.samples
            if not self._CIFAR_NAME.match(Path(path).name)
        ]
        if len(source.samples) != 90_000:
            raise RuntimeError(
                f"Expected 90,000 CINIC-10 test images, found {len(source.samples)}"
            )
        if len(self.samples) != 70_000:
            raise RuntimeError(
                "CINIC-10 source filtering failed: expected exactly 70,000 "
                f"ImageNet-origin test images, found {len(self.samples)}"
            )
        counts = np.bincount(
            np.asarray([label for _, label in self.samples]), minlength=10
        )
        if set(counts.tolist()) != {7000}:
            raise RuntimeError(
                f"Expected 7,000 ImageNet-origin images per class, found {counts.tolist()}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = self.loader(path)
        return self.transform(image), label


def make_loader(
    dataset: Dataset,
    batch_size: int,
    workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=common.worker_init_fn,
    )


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = [
        "model",
        "label",
        "dataset",
        "examples",
        "accuracy",
        "clean_accuracy",
        "drop_pp",
        "relative_drop_percent",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cifar-root", required=True)
    parser.add_argument("--cifar101-root", required=True)
    parser.add_argument("--cinic-test-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model-names", nargs="+", default=["full", "lora", "saft"]
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-tolerance-pp", type=float, default=0.10)
    parser.add_argument("--checkpoint-sha256", action="store_true")
    args = parser.parse_args()

    common.set_seed(args.seed)
    source_dir, all_specs, manifest_payload = common.load_manifest(args.manifest)
    by_name = {spec.name: spec for spec in all_specs}
    specs = [by_name[name] for name in args.model_names]
    protocol = common.require_shared_input_protocol(specs)
    if protocol.dataset != "cifar10":
        raise ValueError(f"E2 requires CIFAR-10 checkpoints, got {protocol.dataset}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose(
        [
            transforms.Resize((protocol.image_size, protocol.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(protocol.mean, protocol.std),
        ]
    )
    clean_data = datasets.CIFAR10(
        args.cifar_root,
        train=False,
        download=False,
        transform=transform,
    )
    cifar101_root = Path(args.cifar101_root)
    cifar101_data = CIFAR101(
        cifar101_root / "cifar10.1_v6_data.npy",
        cifar101_root / "cifar10.1_v6_labels.npy",
        transform,
    )
    cinic_data = CINICImageNetSubset(args.cinic_test_root, transform)
    loaders = {
        "cifar10_clean": make_loader(clean_data, args.batch_size, args.workers),
        "cifar10.1_v6": make_loader(cifar101_data, args.batch_size, args.workers),
        "cinic10_test_imagenet": make_loader(
            cinic_data, args.batch_size, args.workers
        ),
    }

    device = torch.device("cuda")
    results = {
        "status": "running",
        "experiment": "E2_natural_shift",
        "seed": args.seed,
        "input_protocol": {
            "image_size": protocol.image_size,
            "mean": list(protocol.mean),
            "std": list(protocol.std),
            "cinic_source_filter": "filename not matching ^cifar-?10-",
            "expected_cinic_imagenet_count": 70_000,
        },
        "manifest": manifest_payload,
        "models": {},
    }
    rows: list[dict] = []
    started = time.monotonic()
    for spec in specs:
        model = common.build_loaded_model(source_dir, spec).to(device).eval()
        clean = common.evaluate_accuracy(model, loaders["cifar10_clean"], device)
        common.validate_expected_clean(
            spec, float(clean["accuracy"]), args.clean_tolerance_pp
        )
        model_results = {
            "checkpoint": common.checkpoint_provenance(
                spec.checkpoint, include_sha256=args.checkpoint_sha256
            ),
            "clean": clean,
            "shifts": {},
        }
        for dataset_name in ("cifar10.1_v6", "cinic10_test_imagenet"):
            shifted = common.evaluate_accuracy(model, loaders[dataset_name], device)
            drop_pp = float(clean["accuracy"]) - float(shifted["accuracy"])
            relative_drop = 100.0 * drop_pp / float(clean["accuracy"])
            shifted["drop_pp"] = drop_pp
            shifted["relative_drop_percent"] = relative_drop
            model_results["shifts"][dataset_name] = shifted
            rows.append(
                {
                    "model": spec.name,
                    "label": spec.label,
                    "dataset": dataset_name,
                    "examples": shifted["examples"],
                    "accuracy": f'{float(shifted["accuracy"]):.6f}',
                    "clean_accuracy": f'{float(clean["accuracy"]):.6f}',
                    "drop_pp": f"{drop_pp:.6f}",
                    "relative_drop_percent": f"{relative_drop:.6f}",
                }
            )
            print(
                f"model={spec.name} dataset={dataset_name} "
                f"accuracy={float(shifted['accuracy']):.4f} "
                f"clean={float(clean['accuracy']):.4f} "
                f"drop_pp={drop_pp:.4f} relative_drop={relative_drop:.4f}%",
                flush=True,
            )
        results["models"][spec.name] = model_results
        results["elapsed_seconds"] = time.monotonic() - started
        common.atomic_json(output_dir / "natural_shift_partial.json", results)
        write_csv(output_dir / "natural_shift.csv", rows)
        del model
        torch.cuda.empty_cache()

    results["status"] = "complete"
    results["elapsed_seconds"] = time.monotonic() - started
    common.atomic_json(output_dir / "natural_shift_summary.json", results)
    write_csv(output_dir / "natural_shift.csv", rows)

    lines = [
        "# E2 natural distribution shift",
        "",
        "| Model | CIFAR-10 clean | CIFAR-10.1 v6 | Relative drop | "
        "CINIC-10 ImageNet subset | Relative drop |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for spec in specs:
        result = results["models"][spec.name]
        c101 = result["shifts"]["cifar10.1_v6"]
        cinic = result["shifts"]["cinic10_test_imagenet"]
        lines.append(
            f"| {spec.label} | {result['clean']['accuracy']:.2f} | "
            f"{c101['accuracy']:.2f} | {c101['relative_drop_percent']:.2f}% | "
            f"{cinic['accuracy']:.2f} | {cinic['relative_drop_percent']:.2f}% |"
        )
    (output_dir / "natural_shift_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
