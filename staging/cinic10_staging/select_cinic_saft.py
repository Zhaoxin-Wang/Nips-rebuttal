#!/usr/bin/env python3
"""Compute a CINIC-specific per-layer top-5% adversarial saliency mask."""

from __future__ import annotations

import argparse
import math
import os
import socket
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from cinic_common import (
    build_vit,
    load_dense_checkpoint,
    make_loader,
    pgd_delta,
    set_seed,
    target_linears,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--top-ratio", type=float, default=0.05)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = build_vit(args.source_dir)
    missing, unexpected = load_dense_checkpoint(model, args.checkpoint, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device)
    targets = target_linears(model)
    loader = make_loader(
        args.data_dir,
        "train",
        args.batch_size,
        args.workers,
        shuffle=False,
        augment=False,
        seed=args.seed,
    )

    gradient_sums: Dict[str, torch.Tensor] = {}
    hook_counts = defaultdict(int)
    collect_saliency = {"enabled": False}
    handles = []

    def make_hook(name: str):
        def forward_hook(_module, _inputs, output):
            if not collect_saliency["enabled"]:
                return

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

    processed_examples = 0
    processed_batches = 0
    started = time.perf_counter()
    for batch_index, (inputs, labels) in enumerate(loader, start=1):
        if args.max_batches and batch_index > args.max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        model.eval()
        delta = pgd_delta(
            model,
            inputs,
            labels,
            steps=args.attack_steps,
            epsilon=8.0 / 255.0,
            alpha=2.0 / 255.0,
            random_start=True,
        )
        model.train()
        model.zero_grad(set_to_none=True)
        collect_saliency["enabled"] = True
        loss = F.cross_entropy(model(inputs + delta), labels)
        loss.backward()
        collect_saliency["enabled"] = False
        processed_examples += labels.numel()
        processed_batches += 1
        if batch_index == 1 or batch_index % 50 == 0 or batch_index == len(loader):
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
    layer_report = {}
    for name, module in targets.items():
        average = gradient_sums[name] / hook_counts[name]
        count = math.ceil(args.top_ratio * module.out_features)
        values, indices = torch.topk(average, k=count, largest=True, sorted=True)
        mask[name] = sorted(indices.tolist())
        saliency[name] = {
            "values": average,
            "sorted_values": values,
            "sorted_indices": indices,
        }
        layer_report[name] = {
            "out_features": module.out_features,
            "selected": count,
            "selected_percent": 100.0 * count / module.out_features,
            "hook_calls": hook_counts[name],
            "threshold": float(values[-1]),
            "maximum": float(values[0]),
        }

    torch.save(mask, output_dir / "cinic_saft_mask_top5.pth")
    torch.save(saliency, output_dir / "cinic_saft_saliency.pth")
    summary = {
        **vars(args),
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0),
        "processed_examples": processed_examples,
        "processed_batches": processed_batches,
        "total_train_examples": len(loader.dataset),
        "seconds": time.perf_counter() - started,
        "layer_count": len(mask),
        "total_selected_rows": sum(len(rows) for rows in mask.values()),
        "selection_rule": "ceil(0.05 * out_features) independently in each of 60 target linears",
        "saliency_rule": "mean absolute output gradient on dynamically generated PGD-10 examples",
        "layers": layer_report,
    }
    write_json(output_dir / "selection_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
