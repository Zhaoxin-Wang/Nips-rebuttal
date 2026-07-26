#!/usr/bin/env python3
"""Validate every checkpoint in a manifest against its clean test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--dataset", required=True, choices=["cifar10", "cifar100", "tinyimagenet"]
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--clean-tolerance-pp", type=float, default=0.10)
    args = parser.parse_args()

    source_dir, specs, manifest_payload = common.load_manifest(args.manifest)
    protocol = common.require_shared_input_protocol(specs)
    if protocol.dataset != args.dataset:
        raise ValueError(
            f"Manifest dataset {protocol.dataset} does not match {args.dataset}"
        )
    transform = transforms.Compose(
        [
            transforms.Resize((protocol.image_size, protocol.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(protocol.mean, protocol.std),
        ]
    )
    if args.dataset == "cifar10":
        dataset = datasets.CIFAR10(
            args.data_root, train=False, download=False, transform=transform
        )
    elif args.dataset == "cifar100":
        dataset = datasets.CIFAR100(
            args.data_root, train=False, download=False, transform=transform
        )
    else:
        dataset = datasets.ImageFolder(args.data_root, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=common.worker_init_fn,
    )

    device = torch.device("cuda")
    results = []
    for spec in specs:
        model = common.build_loaded_model(source_dir, spec).to(device).eval()
        result = common.evaluate_accuracy(model, loader, device)
        common.validate_expected_clean(
            spec, float(result["accuracy"]), args.clean_tolerance_pp
        )
        row = {
            "model": spec.name,
            "label": spec.label,
            **result,
            "checkpoint": common.checkpoint_provenance(spec.checkpoint),
        }
        results.append(row)
        print(
            f"dataset={args.dataset} model={spec.name} "
            f"clean_accuracy={float(result['accuracy']):.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    common.atomic_json(
        Path(args.output),
        {
            "status": "complete",
            "dataset": args.dataset,
            "manifest": str(Path(args.manifest).resolve()),
            "manifest_payload": manifest_payload,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
