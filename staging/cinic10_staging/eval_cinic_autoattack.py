#!/usr/bin/env python3
"""Evaluate one merged CINIC-10 model with AutoAttack-standard on all 90k test images."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cinic_common import (
    CINIC_MEAN,
    CINIC_STD,
    build_vit,
    cinic_split,
    load_dense_checkpoint,
    write_json,
)


class NormalizedModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(CINIC_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CINIC_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model((images - self.mean) / self.std)


@torch.no_grad()
def accuracy(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    correct = 0
    for start in range(0, labels.numel(), batch_size):
        stop = min(start + batch_size, labels.numel())
        logits = model(images[start:stop].to(device, non_blocking=True))
        correct += (
            logits.argmax(1).cpu() == labels[start:stop]
        ).sum().item()
    return 100.0 * correct / labels.numel()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("full", "lora", "saft"), required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    dense = build_vit(args.source_dir)
    missing, unexpected = load_dense_checkpoint(dense, args.checkpoint, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model = NormalizedModel(dense).to(device).eval()
    dataset = datasets.ImageFolder(
        str(cinic_split(args.data_dir, "test")),
        transform=transforms.ToTensor(),
    )
    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    image_batches = []
    label_batches = []
    for images, labels in loader:
        image_batches.append(images)
        label_batches.append(labels)
    x_test = torch.cat(image_batches)
    y_test = torch.cat(label_batches)
    if y_test.numel() != 90_000:
        raise RuntimeError(f"Expected 90000 CINIC test examples, found {y_test.numel()}")

    clean_accuracy = accuracy(model, x_test, y_test, args.batch_size, device)
    from autoattack import AutoAttack

    Path(args.log_path).parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    adversary = AutoAttack(
        model,
        norm="Linf",
        eps=8.0 / 255.0,
        version="standard",
        log_path=args.log_path,
    )
    x_adv = adversary.run_standard_evaluation(
        x_test, y_test, bs=args.batch_size
    )
    robust_accuracy = accuracy(
        model, x_adv.cpu(), y_test, args.batch_size, device
    )
    result = {
        "status": "complete",
        "method": args.method,
        "checkpoint": args.checkpoint,
        "attack": "AutoAttack standard",
        "norm": "Linf",
        "epsilon": "8/255",
        "count": int(y_test.numel()),
        "batch_size": args.batch_size,
        "clean_accuracy": clean_accuracy,
        "autoattack_accuracy": robust_accuracy,
        "elapsed_seconds": time.perf_counter() - started,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0),
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

