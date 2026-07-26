#!/usr/bin/env python3
"""Measure top-5% RCP retention at epochs 10/20/30/40."""

from __future__ import annotations

import argparse
import math
import os
import socket
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import cinic_common as core


CALIBRATION_MEAN = (0.485, 0.456, 0.406)
CALIBRATION_STD = (0.229, 0.224, 0.225)
DEFAULT_EPOCHS = (0, 10, 20, 30, 40)


def make_calibration_loader(
    data_dir: str, batch_size: int, workers: int, seed: int
) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(32),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CALIBRATION_MEAN, CALIBRATION_STD),
        ]
    )
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
    )


def unwrap_checkpoint(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["state_dict"] if "state_dict" in payload else payload


def load_timepoint(
    source_dir: str,
    init_checkpoint: str,
    reference_mask: Mapping[str, Sequence[int]],
    trajectory: str,
    run_dir: Path,
    epoch: int,
    device: torch.device,
) -> torch.nn.Module:
    model = core.build_vit(source_dir)
    core.load_dense_checkpoint(model, init_checkpoint, strict=True)
    if epoch == 0:
        return model.to(device)
    checkpoint = run_dir / f"checkpoint_epoch_{epoch:03d}.pth"
    if trajectory == "full":
        model.load_state_dict(unwrap_checkpoint(checkpoint), strict=True)
        return model.to(device)
    if trajectory == "saft":
        model.to(device)
        core.configure_method(model, "saft", mask=reference_mask)
        model.load_state_dict(unwrap_checkpoint(checkpoint), strict=True)
        dense = core.merged_dense_model(model, source_dir)
        del model
        return dense.to(device)
    raise ValueError(trajectory)


def compute_mask(
    model: torch.nn.Module,
    loader: DataLoader,
    top_ratio: float,
    max_batches: int,
) -> tuple[Dict[str, list[int]], Dict[str, torch.Tensor], dict]:
    targets = core.target_linears(model)
    gradient_sums: Dict[str, torch.Tensor] = {}
    hook_counts = defaultdict(int)
    handles = []

    def make_hook(name):
        def forward_hook(_module, _inputs, output):
            def gradient_hook(gradient):
                flattened = gradient.detach().reshape(-1, gradient.shape[-1])
                mean_absolute = flattened.abs().mean(dim=0).cpu()
                if name not in gradient_sums:
                    gradient_sums[name] = torch.zeros_like(mean_absolute)
                gradient_sums[name].add_(mean_absolute)
                hook_counts[name] += 1

            output.register_hook(gradient_hook)

        return forward_hook

    for name, module in targets.items():
        handles.append(module.register_forward_hook(make_hook(name)))

    device = next(model.parameters()).device
    model.train()
    processed_examples = 0
    processed_batches = 0
    started = time.perf_counter()
    for batch_index, (inputs, labels) in enumerate(loader, start=1):
        if max_batches and batch_index > max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), labels)
        loss.backward()
        processed_examples += labels.numel()
        processed_batches += 1
        if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
            print(
                f"calibration batch={batch_index}/{len(loader)} "
                f"examples={processed_examples} loss={loss.item():.5f}",
                flush=True,
            )

    for handle in handles:
        handle.remove()
    if set(gradient_sums) != set(targets):
        raise RuntimeError(
            f"Missing saliency layers: {sorted(set(targets) - set(gradient_sums))}"
        )
    mask = {}
    saliency = {}
    for name, module in targets.items():
        average = gradient_sums[name] / hook_counts[name]
        count = math.ceil(top_ratio * module.out_features)
        _, indices = torch.topk(average, k=count, largest=True, sorted=True)
        mask[name] = sorted(indices.tolist())
        saliency[name] = average
    metadata = {
        "processed_examples": processed_examples,
        "processed_batches": processed_batches,
        "seconds": time.perf_counter() - started,
        "layer_count": len(mask),
        "selected_rows": sum(len(rows) for rows in mask.values()),
    }
    return mask, saliency, metadata


def overlap(reference: Mapping[str, Sequence[int]], current: Mapping[str, Sequence[int]]):
    if set(reference) != set(current):
        raise RuntimeError("Mask layer names do not match")
    layer_metrics = {}
    intersection_total = 0
    reference_total = 0
    current_total = 0
    union_total = 0
    for name in sorted(reference):
        left = set(reference[name])
        right = set(current[name])
        intersection = len(left & right)
        union = len(left | right)
        intersection_total += intersection
        reference_total += len(left)
        current_total += len(right)
        union_total += union
        layer_metrics[name] = {
            "intersection": intersection,
            "reference_size": len(left),
            "current_size": len(right),
            "retention_percent": 100.0 * intersection / len(left),
            "jaccard_percent": 100.0 * intersection / union,
        }
    return {
        "intersection": intersection_total,
        "reference_size": reference_total,
        "current_size": current_total,
        "union": union_total,
        "retention_percent": 100.0 * intersection_total / reference_total,
        "jaccard_percent": 100.0 * intersection_total / union_total,
        "mean_layer_retention_percent": sum(
            value["retention_percent"] for value in layer_metrics.values()
        )
        / len(layer_metrics),
        "layers": layer_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", choices=("full", "saft"), required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--reference-mask", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--top-ratio", type=float, default=0.05)
    parser.add_argument("--calibration-seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--epochs", nargs="+", type=int, default=list(DEFAULT_EPOCHS))
    args = parser.parse_args()

    device = torch.device("cuda")
    reference_mask = torch.load(
        args.reference_mask, map_location="cpu", weights_only=False
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    results = {}
    recomputed_initial = None
    epochs = tuple(args.epochs)
    if 0 not in epochs:
        raise ValueError("--epochs must include epoch 0 as the controlled reference")
    for epoch in epochs:
        core.set_seed(args.calibration_seed)
        loader = make_calibration_loader(
            args.calibration_data,
            args.batch_size,
            args.workers,
            args.calibration_seed,
        )
        model = load_timepoint(
            args.source_dir,
            args.init_checkpoint,
            reference_mask,
            args.trajectory,
            run_dir,
            epoch,
            device,
        )
        print(f"trajectory={args.trajectory} epoch={epoch}", flush=True)
        mask, saliency, metadata = compute_mask(
            model, loader, args.top_ratio, args.max_batches
        )
        torch.save(mask, output_dir / f"mask_epoch_{epoch:03d}.pth")
        torch.save(saliency, output_dir / f"saliency_epoch_{epoch:03d}.pth")
        if epoch == 0:
            recomputed_initial = mask
        results[str(epoch)] = {
            "metadata": metadata,
            "versus_original_file": overlap(reference_mask, mask),
            "versus_recomputed_epoch0": overlap(recomputed_initial, mask),
        }
        core.write_json(
            output_dir / "drift_partial.json",
            {
                "trajectory": args.trajectory,
                "completed_epochs": list(results),
                "results": results,
            },
        )
        del model, loader
        torch.cuda.empty_cache()

    summary = {
        "status": "complete",
        **vars(args),
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0),
        "timepoints": list(epochs),
        "selection": "per-layer ceil(top_ratio * output_width)",
        "calibration": (
            "full pre-generated PGD-20 CIFAR-10 adversarial train set; "
            "same shuffle/augmentation/dropout seed at every timepoint"
        ),
        "results": results,
    }
    core.write_json(output_dir / "rcp_drift.json", summary)
    lines = [
        f"# RCP drift: {args.trajectory} trajectory",
        "",
        "| Epoch | Retention vs original mask | Jaccard vs original | "
        "Retention vs recomputed epoch 0 |",
        "|---:|---:|---:|---:|",
    ]
    for epoch in epochs:
        record = results[str(epoch)]
        original = record["versus_original_file"]
        recomputed = record["versus_recomputed_epoch0"]
        lines.append(
            f'| {epoch} | {original["retention_percent"]:.2f}% | '
            f'{original["jaccard_percent"]:.2f}% | '
            f'{recomputed["retention_percent"]:.2f}% |'
        )
    (output_dir / "rcp_drift.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
