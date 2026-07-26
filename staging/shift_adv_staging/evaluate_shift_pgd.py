#!/usr/bin/env python3
"""PGD-20 evaluation on natural and corruption distribution shifts.

The corruption protocol is deliberately a cost-controlled pilot: severity 5,
all standard 15 corruptions, and a fixed class-balanced subset per corruption.
The same examples and attack random starts are reused across model methods.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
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

DETAIL_FIELDS = [
    "mode",
    "dataset",
    "model",
    "label",
    "corruption",
    "severity",
    "examples",
    "clean_correct",
    "clean_accuracy",
    "pgd20_correct",
    "pgd20_accuracy",
    "drop_pp",
    "seconds",
]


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
            raise RuntimeError(f"Unexpected CIFAR-10.1 shape: {self.images.shape}")
        if self.labels.shape != (2000,):
            raise RuntimeError(f"Unexpected CIFAR-10.1 labels: {self.labels.shape}")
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
        self.loader = source.loader
        self.transform = transform
        self.samples = [
            (path, label)
            for path, label in source.samples
            if not self._CIFAR_NAME.match(Path(path).name)
        ]
        if len(source.samples) != 90_000 or len(self.samples) != 70_000:
            raise RuntimeError(
                "Unexpected CINIC test/source counts: "
                f"all={len(source.samples)} ImageNet={len(self.samples)}"
            )
        counts = np.bincount(
            np.asarray([label for _, label in self.samples]), minlength=10
        )
        if counts.tolist() != [7000] * 10:
            raise RuntimeError(f"Unexpected CINIC class counts: {counts.tolist()}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        return self.transform(self.loader(path)), label


class CIFARCorruptionSubset(Dataset):
    def __init__(
        self,
        images_path: str | Path,
        labels_path: str | Path,
        severity: int,
        indices: Sequence[int],
        transform: Callable,
    ) -> None:
        if severity not in range(1, 6):
            raise ValueError(severity)
        images = np.load(images_path, mmap_mode="r")
        labels = np.load(labels_path, mmap_mode="r")
        if images.shape[0] != 50_000 or images.shape[1:] != (32, 32, 3):
            raise RuntimeError(f"Unexpected CIFAR-C array: {images.shape}")
        start = (severity - 1) * 10_000
        stop = severity * 10_000
        self.images = images[start:stop]
        if labels.shape[0] == 50_000:
            self.labels = labels[start:stop]
        elif labels.shape[0] == 10_000:
            self.labels = labels
        else:
            raise RuntimeError(f"Unexpected CIFAR-C labels: {labels.shape}")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        image = Image.fromarray(
            np.asarray(self.images[source_index], dtype=np.uint8)
        )
        return self.transform(image), int(self.labels[source_index])


class ImageFolderSelected(Dataset):
    def __init__(
        self,
        root: str | Path,
        indices: Sequence[int],
        transform: Callable,
    ) -> None:
        source = datasets.ImageFolder(str(root))
        if len(source) != 10_000 or len(source.classes) != 200:
            raise RuntimeError(
                f"Unexpected Tiny-ImageNet-C directory {root}: "
                f"examples={len(source)} classes={len(source.classes)}"
            )
        self.samples = [source.samples[index] for index in indices]
        self.loader = source.loader
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        return self.transform(self.loader(path)), label


def stable_seed(base_seed: int, *parts: str) -> int:
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "little")) % (2**31)


def stratified_indices(
    labels: Sequence[int],
    per_class: int,
    num_classes: int,
    seed: int,
) -> list[int]:
    labels_array = np.asarray(labels)
    generator = np.random.default_rng(seed)
    selected: list[int] = []
    for class_index in range(num_classes):
        candidates = np.flatnonzero(labels_array == class_index)
        if len(candidates) < per_class:
            raise RuntimeError(
                f"Class {class_index} has {len(candidates)} examples, "
                f"needs {per_class}"
            )
        chosen = generator.choice(candidates, size=per_class, replace=False)
        selected.extend(int(index) for index in chosen)
    return sorted(selected)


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
        persistent_workers=False,
        worker_init_fn=common.worker_init_fn,
    )


def pgd_delta(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    mean_values: Sequence[float],
    std_values: Sequence[float],
    steps: int,
    epsilon: float,
    alpha: float,
) -> torch.Tensor:
    mean = torch.tensor(
        mean_values, device=inputs.device, dtype=inputs.dtype
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        std_values, device=inputs.device, dtype=inputs.dtype
    ).view(1, 3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    epsilon_normalized = epsilon / std
    alpha_normalized = alpha / std
    delta = torch.empty_like(inputs).uniform_(-1.0, 1.0)
    delta.mul_(epsilon_normalized)
    delta.copy_(torch.maximum(torch.minimum(delta, upper - inputs), lower - inputs))
    for _ in range(steps):
        delta.requires_grad_(True)
        with torch.enable_grad():
            loss = F.cross_entropy(model(inputs + delta), labels)
        gradient = torch.autograd.grad(loss, delta, only_inputs=True)[0]
        delta = delta.detach() + alpha_normalized * gradient.detach().sign()
        delta = torch.maximum(
            torch.minimum(delta, epsilon_normalized), -epsilon_normalized
        )
        delta = torch.maximum(torch.minimum(delta, upper - inputs), lower - inputs)
    return delta.detach()


def evaluate_clean_pgd(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean: Sequence[float],
    std: Sequence[float],
    attack_seed: int,
    steps: int,
    epsilon: float,
    alpha: float,
) -> dict:
    model.eval()
    common.set_seed(attack_seed)
    clean_correct = 0
    pgd_correct = 0
    count = 0
    started = time.monotonic()
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.no_grad():
            clean_correct += int(
                (model(inputs).argmax(dim=1) == labels).sum().item()
            )
        delta = pgd_delta(
            model,
            inputs,
            labels,
            mean,
            std,
            steps,
            epsilon,
            alpha,
        )
        with torch.no_grad():
            pgd_correct += int(
                (model(inputs + delta).argmax(dim=1) == labels).sum().item()
            )
        count += int(labels.numel())
    return {
        "examples": count,
        "clean_correct": clean_correct,
        "clean_accuracy": 100.0 * clean_correct / count,
        "pgd20_correct": pgd_correct,
        "pgd20_accuracy": 100.0 * pgd_correct / count,
        "drop_pp": 100.0 * (clean_correct - pgd_correct) / count,
        "seconds": time.monotonic() - started,
        "attack_seed": attack_seed,
    }


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: Sequence[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def as_row(
    mode: str,
    dataset_name: str,
    spec: common.ModelSpec,
    result: dict,
    corruption: str = "",
    severity: int | str = "",
) -> dict:
    return {
        "mode": mode,
        "dataset": dataset_name,
        "model": spec.name,
        "label": spec.label,
        "corruption": corruption,
        "severity": severity,
        "examples": result["examples"],
        "clean_correct": result["clean_correct"],
        "clean_accuracy": f'{result["clean_accuracy"]:.6f}',
        "pgd20_correct": result["pgd20_correct"],
        "pgd20_accuracy": f'{result["pgd20_accuracy"]:.6f}',
        "drop_pp": f'{result["drop_pp"]:.6f}',
        "seconds": f'{result["seconds"]:.6f}',
    }


def natural_datasets(args, transform: Callable) -> dict[str, Dataset]:
    cifar101_root = Path(args.cifar101_root)
    cifar101 = CIFAR101(
        cifar101_root / "cifar10.1_v6_data.npy",
        cifar101_root / "cifar10.1_v6_labels.npy",
        transform,
    )
    cinic_all = CINICImageNetSubset(args.cinic_test_root, transform)
    cinic_labels = [label for _, label in cinic_all.samples]
    cinic_indices = stratified_indices(
        cinic_labels,
        per_class=args.cinic_per_class,
        num_classes=10,
        seed=args.seed,
    )
    return {
        "cifar10.1_v6_full": cifar101,
        "cinic10_imagenet_balanced": Subset(cinic_all, cinic_indices),
    }


def cifar_corruption_indices(
    root: Path,
    severity: int,
    per_class: int,
    num_classes: int,
    seed: int,
) -> list[int]:
    labels = np.load(root / "labels.npy", mmap_mode="r")
    start = (severity - 1) * 10_000
    if labels.shape[0] == 50_000:
        labels = labels[start : start + 10_000]
    elif labels.shape[0] != 10_000:
        raise RuntimeError(f"Unexpected labels shape: {labels.shape}")
    return stratified_indices(labels, per_class, num_classes, seed)


def tiny_corruption_indices(
    directory: Path,
    per_class: int,
    seed: int,
) -> list[int]:
    source = datasets.ImageFolder(str(directory))
    labels = [label for _, label in source.samples]
    return stratified_indices(labels, per_class, 200, seed)


def run_natural(args, specs, protocol, transform, device, output_dir) -> None:
    if protocol.dataset != "cifar10":
        raise ValueError("Natural-shift PGD requires CIFAR-10 checkpoints")
    datasets_by_name = natural_datasets(args, transform)
    detail_path = output_dir / "natural_shift_pgd_details.csv"
    rows = load_rows(detail_path)
    completed = {(row["model"], row["dataset"]) for row in rows}
    results: dict[str, dict] = {}
    for spec in specs:
        model = common.build_loaded_model(args.source_dir, spec).to(device).eval()
        for dataset_name, dataset in datasets_by_name.items():
            key = (spec.name, dataset_name)
            if key in completed:
                continue
            attack_seed = stable_seed(args.seed, "natural", dataset_name)
            result = evaluate_clean_pgd(
                model,
                make_loader(dataset, args.batch_size, args.workers),
                device,
                protocol.mean,
                protocol.std,
                attack_seed,
                args.steps,
                args.epsilon,
                args.alpha,
            )
            rows.append(as_row("natural", dataset_name, spec, result))
            completed.add(key)
            write_rows(detail_path, rows)
            print(
                f"mode=natural model={spec.name} dataset={dataset_name} "
                f"n={result['examples']} clean={result['clean_accuracy']:.4f} "
                f"pgd20={result['pgd20_accuracy']:.4f} "
                f"seconds={result['seconds']:.2f}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
    for row in rows:
        results.setdefault(row["model"], {})[row["dataset"]] = {
            "examples": int(row["examples"]),
            "clean_accuracy": float(row["clean_accuracy"]),
            "pgd20_accuracy": float(row["pgd20_accuracy"]),
            "drop_pp": float(row["drop_pp"]),
        }
    expected = len(specs) * len(datasets_by_name)
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete natural results: {len(rows)}/{expected}")
    common.atomic_json(
        output_dir / "natural_shift_pgd_summary.json",
        {
            "status": "complete",
            "mode": "natural",
            "protocol": attack_protocol(args),
            "sampling": {
                "cifar10.1_v6": "all 2,000 examples",
                "cinic10_imagenet": (
                    f"fixed seed-{args.seed} class-balanced subset, "
                    f"{args.cinic_per_class} per class"
                ),
            },
            "models": results,
        },
    )


def resolve_tiny_root(path: str | Path) -> Path:
    root = Path(path)
    for candidate in (root, root / "Tiny-ImageNet-C", root / "tiny-imagenet-c"):
        if all((candidate / name).is_dir() for name in STANDARD_15):
            return candidate
    raise FileNotFoundError(f"Could not resolve Tiny-ImageNet-C under {root}")


def run_corruption(args, specs, protocol, transform, device, output_dir) -> None:
    expected_dataset = {
        "cifar10c": "cifar10",
        "cifar100c": "cifar100",
        "tinyimagenetc": "tinyimagenet",
    }[args.dataset]
    if protocol.dataset != expected_dataset:
        raise ValueError(
            f"Manifest={protocol.dataset}, requested corruption={args.dataset}"
        )
    root = Path(args.corruption_root)
    if args.dataset == "tinyimagenetc":
        root = resolve_tiny_root(root)
    missing = [
        name
        for name in STANDARD_15
        if not (
            (root / f"{name}.npy").is_file()
            if args.dataset != "tinyimagenetc"
            else (root / name / str(args.severity)).is_dir()
        )
    ]
    if missing:
        raise RuntimeError(f"Missing corruption types: {missing}")

    per_class = args.examples_per_corruption // protocol.num_classes
    if per_class * protocol.num_classes != args.examples_per_corruption:
        raise ValueError(
            "examples-per-corruption must be divisible by number of classes"
        )
    shared_cifar_indices: list[int] | None = None
    if args.dataset != "tinyimagenetc":
        shared_cifar_indices = cifar_corruption_indices(
            root,
            args.severity,
            per_class,
            protocol.num_classes,
            args.seed,
        )

    detail_path = output_dir / f"{args.dataset}_pgd_details.csv"
    rows = load_rows(detail_path)
    completed = {
        (row["model"], row["corruption"], int(row["severity"])) for row in rows
    }
    for spec in specs:
        model = common.build_loaded_model(args.source_dir, spec).to(device).eval()
        for corruption in STANDARD_15:
            key = (spec.name, corruption, args.severity)
            if key in completed:
                continue
            if args.dataset == "tinyimagenetc":
                directory = root / corruption / str(args.severity)
                indices = tiny_corruption_indices(directory, per_class, args.seed)
                dataset = ImageFolderSelected(directory, indices, transform)
            else:
                assert shared_cifar_indices is not None
                dataset = CIFARCorruptionSubset(
                    root / f"{corruption}.npy",
                    root / "labels.npy",
                    args.severity,
                    shared_cifar_indices,
                    transform,
                )
            attack_seed = stable_seed(
                args.seed,
                args.dataset,
                corruption,
                str(args.severity),
            )
            result = evaluate_clean_pgd(
                model,
                make_loader(dataset, args.batch_size, args.workers),
                device,
                protocol.mean,
                protocol.std,
                attack_seed,
                args.steps,
                args.epsilon,
                args.alpha,
            )
            rows.append(
                as_row(
                    "corruption",
                    args.dataset,
                    spec,
                    result,
                    corruption,
                    args.severity,
                )
            )
            completed.add(key)
            write_rows(detail_path, rows)
            print(
                f"mode=corruption dataset={args.dataset} model={spec.name} "
                f"corruption={corruption} severity={args.severity} "
                f"n={result['examples']} clean={result['clean_accuracy']:.4f} "
                f"pgd20={result['pgd20_accuracy']:.4f} "
                f"seconds={result['seconds']:.2f}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()

    expected = len(specs) * len(STANDARD_15)
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete corruption results: {len(rows)}/{expected}")
    summaries = {}
    for spec in specs:
        selected = [row for row in rows if row["model"] == spec.name]
        if len(selected) != 15:
            raise RuntimeError(f"{spec.name} has {len(selected)}/15 rows")
        summaries[spec.name] = {
            "label": spec.label,
            "mean_clean_accuracy": float(
                np.mean([float(row["clean_accuracy"]) for row in selected])
            ),
            "mean_pgd20_accuracy": float(
                np.mean([float(row["pgd20_accuracy"]) for row in selected])
            ),
            "mean_drop_pp": float(
                np.mean([float(row["drop_pp"]) for row in selected])
            ),
            "per_corruption": {
                row["corruption"]: {
                    "clean_accuracy": float(row["clean_accuracy"]),
                    "pgd20_accuracy": float(row["pgd20_accuracy"]),
                    "drop_pp": float(row["drop_pp"]),
                }
                for row in selected
            },
        }
    common.atomic_json(
        output_dir / f"{args.dataset}_pgd_summary.json",
        {
            "status": "complete",
            "mode": "corruption",
            "dataset": args.dataset,
            "protocol": attack_protocol(args),
            "sampling": {
                "severity": args.severity,
                "corruptions": STANDARD_15,
                "examples_per_corruption": args.examples_per_corruption,
                "per_class": per_class,
                "seed": args.seed,
            },
            "models": summaries,
        },
    )


def attack_protocol(args) -> dict:
    return {
        "attack": "PGD-Linf",
        "steps": args.steps,
        "epsilon": args.epsilon,
        "alpha": args.alpha,
        "random_start": True,
        "restarts": 1,
        "pixel_space_constraint": True,
        "clamp": "[0,1] before normalization",
        "seed": args.seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["natural", "corruption"])
    parser.add_argument("--dataset", choices=["cifar10c", "cifar100c", "tinyimagenetc"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-names", nargs="+")
    parser.add_argument("--corruption-root")
    parser.add_argument("--cifar101-root")
    parser.add_argument("--cinic-test-root")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--examples-per-corruption", type=int, default=1000)
    parser.add_argument("--cinic-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=8.0 / 255.0)
    parser.add_argument("--alpha", type=float, default=2.0 / 255.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    common.set_seed(args.seed)
    source_dir, all_specs, manifest_payload = common.load_manifest(args.manifest)
    args.source_dir = source_dir
    by_name = {spec.name: spec for spec in all_specs}
    if args.model_names:
        specs = [by_name[name] for name in args.model_names]
    elif args.mode == "natural":
        specs = [by_name[name] for name in ("full", "lora", "saft")]
    else:
        specs = all_specs
    protocol = common.require_shared_input_protocol(specs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    common.atomic_json(
        output_dir / "run_manifest.json",
        {
            "status": "running",
            "mode": args.mode,
            "dataset": args.dataset,
            "source_manifest": manifest_payload,
            "selected_models": [spec.name for spec in specs],
            "attack_protocol": attack_protocol(args),
        },
    )
    transform = transforms.Compose(
        [
            transforms.Resize((protocol.image_size, protocol.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(protocol.mean, protocol.std),
        ]
    )
    device = torch.device("cuda")
    if args.mode == "natural":
        if not args.cifar101_root or not args.cinic_test_root:
            parser.error("natural mode requires --cifar101-root and --cinic-test-root")
        run_natural(args, specs, protocol, transform, device, output_dir)
    else:
        if not args.dataset or not args.corruption_root:
            parser.error("corruption mode requires --dataset and --corruption-root")
        run_corruption(args, specs, protocol, transform, device, output_dir)
    manifest = json.loads((output_dir / "run_manifest.json").read_text())
    manifest["status"] = "complete"
    common.atomic_json(output_dir / "run_manifest.json", manifest)


if __name__ == "__main__":
    main()
