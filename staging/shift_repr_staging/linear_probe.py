#!/usr/bin/env python3
"""E5/E8: frozen-backbone CIFAR-100 linear probes with identical hyperparameters."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import common


def make_loader(
    data_root: str,
    train: bool,
    image_size: int,
    mean,
    std,
    batch_size: int,
    workers: int,
) -> DataLoader:
    dataset = datasets.CIFAR100(
        data_root,
        train=train,
        download=False,
        transform=transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=common.worker_init_fn,
    )


@torch.inference_mode()
def cache_split(
    model: nn.Module,
    loader: DataLoader,
    feature_path: Path,
    label_path: Path,
    device: torch.device,
) -> dict:
    count = len(loader.dataset)
    feature_tmp = feature_path.with_suffix(".tmp.npy")
    label_tmp = label_path.with_suffix(".tmp.npy")
    feature_array = np.lib.format.open_memmap(
        feature_tmp, mode="w+", dtype=np.float32, shape=(count, 768)
    )
    label_array = np.lib.format.open_memmap(
        label_tmp, mode="w+", dtype=np.int64, shape=(count,)
    )
    offset = 0
    started = time.monotonic()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        final_features, _ = common.forward_block_cls(model, images)
        batch = labels.numel()
        feature_array[offset : offset + batch] = (
            final_features.detach().cpu().numpy().astype(np.float32)
        )
        label_array[offset : offset + batch] = labels.numpy().astype(np.int64)
        offset += batch
        if offset % 4096 < batch:
            feature_array.flush()
            label_array.flush()
            print(
                f"cache={feature_path.name} examples={offset}/{count}",
                flush=True,
            )
    if offset != count:
        raise RuntimeError(f"Incomplete feature cache {feature_path}: {offset}/{count}")
    feature_array.flush()
    label_array.flush()
    feature_tmp.replace(feature_path)
    label_tmp.replace(label_path)
    return {
        "feature_path": str(feature_path),
        "label_path": str(label_path),
        "shape": [count, 768],
        "dtype": "float32",
        "seconds": time.monotonic() - started,
    }


def ensure_model_features(
    source_dir: str,
    spec: common.ModelSpec,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cache_dir: Path,
    device: torch.device,
    checkpoint_sha256: bool,
) -> dict:
    metadata_path = cache_dir / f"{spec.name}_probe_features.json"
    train_feature = cache_dir / f"{spec.name}_cifar100_train.float32.npy"
    test_feature = cache_dir / f"{spec.name}_cifar100_test.float32.npy"
    train_label = cache_dir / "cifar100_train_labels.int64.npy"
    test_label = cache_dir / "cifar100_test_labels.int64.npy"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        required = (train_feature, test_feature, train_label, test_label)
        if metadata.get("status") == "complete" and all(
            path.is_file() for path in required
        ):
            print(f"reusing probe cache for {spec.name}", flush=True)
            return metadata

    model = common.build_loaded_model(source_dir, spec).to(device).eval()
    metadata = {
        "status": "running",
        "model": spec.name,
        "label": spec.label,
        "checkpoint": common.checkpoint_provenance(
            spec.checkpoint, include_sha256=checkpoint_sha256
        ),
        "feature": "final LayerNorm CLS token",
    }
    common.atomic_json(metadata_path, metadata)
    metadata["train"] = cache_split(
        model, train_loader, train_feature, train_label, device
    )
    metadata["test"] = cache_split(
        model, test_loader, test_feature, test_label, device
    )
    metadata["status"] = "complete"
    common.atomic_json(metadata_path, metadata)
    del model
    torch.cuda.empty_cache()
    return metadata


@torch.inference_mode()
def accuracy(head: nn.Module, features: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = head(features).argmax(dim=1)
    return 100.0 * float((predictions == labels).sum().item()) / labels.numel()


def train_probe(
    spec: common.ModelSpec,
    cache_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
) -> dict:
    train_features = torch.from_numpy(
        np.asarray(
            np.load(
                cache_dir / f"{spec.name}_cifar100_train.float32.npy",
                mmap_mode="r",
            ),
            dtype=np.float32,
        )
    ).to(device)
    test_features = torch.from_numpy(
        np.asarray(
            np.load(
                cache_dir / f"{spec.name}_cifar100_test.float32.npy",
                mmap_mode="r",
            ),
            dtype=np.float32,
        )
    ).to(device)
    train_labels = torch.from_numpy(
        np.asarray(
            np.load(cache_dir / "cifar100_train_labels.int64.npy", mmap_mode="r"),
            dtype=np.int64,
        )
    ).to(device)
    test_labels = torch.from_numpy(
        np.asarray(
            np.load(cache_dir / "cifar100_test_labels.int64.npy", mmap_mode="r"),
            dtype=np.int64,
        )
    ).to(device)

    common.set_seed(seed)
    head = nn.Linear(train_features.shape[1], 100).to(device)
    optimizer = torch.optim.SGD(
        head.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    curve = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        head.train()
        permutation = torch.randperm(
            train_labels.numel(), generator=generator, device="cpu"
        )
        total_loss = 0.0
        seen = 0
        for start in range(0, len(permutation), batch_size):
            indices = permutation[start : start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_features[indices])
            loss = criterion(logits, train_labels[indices])
            loss.backward()
            optimizer.step()
            batch = indices.numel()
            total_loss += float(loss.item()) * batch
            seen += batch
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            head.eval()
            train_acc = accuracy(head, train_features, train_labels)
            test_acc = accuracy(head, test_features, test_labels)
            item = {
                "epoch": epoch,
                "train_loss": total_loss / seen,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            curve.append(item)
            print(
                f"model={spec.name} epoch={epoch}/{epochs} "
                f"train={train_acc:.4f} test={test_acc:.4f}",
                flush=True,
            )
    head.eval()
    result = {
        "model": spec.name,
        "label": spec.label,
        "final_test_accuracy": accuracy(head, test_features, test_labels),
        "final_train_accuracy": accuracy(head, train_features, train_labels),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "SGD",
        "learning_rate": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "scheduler": "CosineAnnealingLR",
        "seed": seed,
        "curve": curve,
        "seconds": time.monotonic() - started,
    }
    del train_features, test_features, train_labels, test_labels, head
    torch.cuda.empty_cache()
    return result


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "model",
        "label",
        "probe_dataset",
        "final_test_accuracy",
        "final_train_accuracy",
        "epochs",
        "batch_size",
        "optimizer",
        "learning_rate",
        "momentum",
        "weight_decay",
        "scheduler",
        "seed",
        "seconds",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in rows:
            writer.writerow(
                {
                    field: (
                        "CIFAR-100"
                        if field == "probe_dataset"
                        else result.get(field, "")
                    )
                    for field in fields
                }
            )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cifar100-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-names", nargs="+", required=True)
    parser.add_argument("--feature-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--probe-batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-sha256", action="store_true")
    args = parser.parse_args()

    common.set_seed(args.seed)
    source_dir, all_specs, manifest_payload = common.load_manifest(args.manifest)
    by_name = {spec.name: spec for spec in all_specs}
    specs = [by_name[name] for name in args.model_names]
    protocol = common.require_shared_input_protocol(specs)
    output_dir = Path(args.output_dir)
    cache_dir = output_dir / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(
        args.cifar100_root,
        True,
        protocol.image_size,
        protocol.mean,
        protocol.std,
        args.feature_batch_size,
        args.workers,
    )
    test_loader = make_loader(
        args.cifar100_root,
        False,
        protocol.image_size,
        protocol.mean,
        protocol.std,
        args.feature_batch_size,
        args.workers,
    )
    device = torch.device("cuda")
    cache_metadata = {}
    for spec in specs:
        cache_metadata[spec.name] = ensure_model_features(
            source_dir,
            spec,
            train_loader,
            test_loader,
            cache_dir,
            device,
            args.checkpoint_sha256,
        )

    results = []
    payload = {
        "status": "running",
        "experiment": "E5_or_E8_linear_probe",
        "probe_dataset": "CIFAR-100",
        "backbone_dataset": protocol.dataset,
        "manifest": manifest_payload,
        "feature_cache": cache_metadata,
        "shared_probe_hyperparameters": {
            "epochs": args.epochs,
            "probe_batch_size": args.probe_batch_size,
            "optimizer": "SGD",
            "learning_rate": args.learning_rate,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "scheduler": "CosineAnnealingLR",
            "seed": args.seed,
            "augmentation": "none",
        },
        "results": results,
    }
    for spec in specs:
        result = train_probe(
            spec,
            cache_dir,
            device,
            args.seed,
            args.epochs,
            args.probe_batch_size,
            args.learning_rate,
            args.momentum,
            args.weight_decay,
        )
        results.append(result)
        common.atomic_json(output_dir / "linear_probe_partial.json", payload)
        write_summary_csv(output_dir / "linear_probe_summary.csv", results)

    payload["status"] = "complete"
    common.atomic_json(output_dir / "linear_probe_summary.json", payload)
    write_summary_csv(output_dir / "linear_probe_summary.csv", results)
    lines = [
        "# CIFAR-100 frozen-backbone linear probe",
        "",
        "All backbones use the identical probe optimizer, schedule, seed, and epochs.",
        "",
        "| Backbone | Probe accuracy |",
        "|---|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['label']} | {result['final_test_accuracy']:.2f} |"
        )
    (output_dir / "linear_probe_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
