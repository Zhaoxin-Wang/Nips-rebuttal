#!/usr/bin/env python3
"""Matched neuron-zeroing intervention for Reviewer 7fec Q4.

Each process evaluates one condition on the historical SAFT ViT-B checkpoint.
The adversarial, magnitude, and random masks use the exact output-neuron rows
stored by the corresponding experiments.  A forward hook sets those neuron
outputs to zero without modifying or resaving the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

os.environ.setdefault("CONDA_PREFIX", sys.prefix)

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import ViT


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)
TARGET_SUFFIXES = (
    "attn.proj_q",
    "attn.proj_k",
    "attn.proj_v",
    "pwff.fc1",
    "pwff.fc2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        required=True,
        choices=("baseline", "rcp", "magnitude", "random"),
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rcp-mask", required=True)
    parser.add_argument("--magnitude-manifest", required=True)
    parser.add_argument("--random-manifest", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--pgd-iters", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


class EventLogger:
    def __init__(self, path: Path):
        self.path = path

    def log(self, event: str, **values: object) -> None:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "event": event,
            **values,
        }
        text = json.dumps(record, sort_keys=True)
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def build_model(device: torch.device) -> nn.Module:
    return ViT(
        name=None,
        pretrained=False,
        patches=4,
        dim=768,
        ff_dim=3072,
        num_heads=12,
        num_layers=12,
        attention_dropout_rate=0.1,
        dropout_rate=0.1,
        representation_size=None,
        load_repr_layer=False,
        classifier="token",
        positional_embedding="1d",
        in_channels=3,
        image_size=32,
        num_classes=10,
    ).to(device)


def load_state(path: str) -> Dict[str, Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(raw)!r}")
    return {str(key).replace("module.", ""): value for key, value in raw.items()}


def normalize_module_name(name: str) -> str:
    name = name.replace("module.", "")
    if name.endswith(".weight"):
        name = name[: -len(".weight")]
    return name


def load_rcp_mask(path: str) -> Dict[str, List[int]]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise TypeError(f"RCP mask must be a dictionary, got {type(raw)!r}")
    return {
        normalize_module_name(str(name)): sorted({int(index) for index in indices})
        for name, indices in raw.items()
    }


def load_manifest_mask(path: str) -> Dict[str, List[int]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    selected = raw.get("selected_rows")
    if not isinstance(selected, dict):
        raise ValueError(f"No selected_rows dictionary in {path}")
    return {
        normalize_module_name(str(name)): sorted({int(index) for index in indices})
        for name, indices in selected.items()
    }


def validate_mask(
    model: nn.Module,
    mask: Mapping[str, Sequence[int]],
) -> Dict[str, List[int]]:
    modules = dict(model.named_modules())
    expected = {
        name
        for name, module in modules.items()
        if isinstance(module, nn.Linear) and name.endswith(TARGET_SUFFIXES)
    }
    observed = set(mask)
    if observed != expected:
        raise ValueError(
            f"Mask/module mismatch: missing={sorted(expected-observed)}, "
            f"extra={sorted(observed-expected)}"
        )
    result: Dict[str, List[int]] = {}
    for name in sorted(expected):
        rows = sorted({int(index) for index in mask[name]})
        out_features = modules[name].out_features
        if not rows or rows[0] < 0 or rows[-1] >= out_features:
            raise ValueError(f"Invalid rows for {name}: {rows[:2]}...{rows[-2:]}")
        result[name] = rows
    return result


def mask_summary(
    model: nn.Module,
    mask: Mapping[str, Sequence[int]],
) -> Dict[str, object]:
    modules = dict(model.named_modules())
    rows = sum(len(indices) for indices in mask.values())
    coordinates = sum(
        len(indices) * int(modules[name].in_features)
        for name, indices in mask.items()
    )
    return {
        "tensors": len(mask),
        "rows": rows,
        "coordinates": coordinates,
    }


def overlap(
    left: Mapping[str, Sequence[int]],
    right: Mapping[str, Sequence[int]],
) -> Dict[str, float]:
    intersection = 0
    union = 0
    left_total = 0
    right_total = 0
    for name in left:
        left_set = set(left[name])
        right_set = set(right[name])
        intersection += len(left_set & right_set)
        union += len(left_set | right_set)
        left_total += len(left_set)
        right_total += len(right_set)
    return {
        "intersection_rows": intersection,
        "union_rows": union,
        "overlap_over_condition": intersection / left_total,
        "overlap_over_rcp": intersection / right_total,
        "jaccard": intersection / union,
    }


def make_zero_hook(rows: Sequence[int]):
    cpu_rows = torch.tensor(rows, dtype=torch.long)
    device_cache: Dict[torch.device, Tensor] = {}

    def hook(_module: nn.Module, _inputs: Tuple[Tensor, ...], output: Tensor) -> Tensor:
        index = device_cache.get(output.device)
        if index is None:
            index = cpu_rows.to(output.device)
            device_cache[output.device] = index
        result = output.clone()
        result.index_fill_(-1, index, 0.0)
        return result

    return hook


def register_mask(
    model: nn.Module,
    mask: Mapping[str, Sequence[int]],
) -> List[torch.utils.hooks.RemovableHandle]:
    modules = dict(model.named_modules())
    return [
        modules[name].register_forward_hook(make_zero_hook(rows))
        for name, rows in mask.items()
    ]


def make_loader(args: argparse.Namespace) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    dataset = datasets.CIFAR10(
        args.data_dir,
        train=False,
        transform=transform,
        download=False,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )


def attack_limits(
    device: torch.device,
    epsilon_pixels: float,
    alpha_pixels: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    epsilon = (epsilon_pixels / 255.0) / std
    alpha = (alpha_pixels / 255.0) / std
    return lower, upper, epsilon, alpha


def pgd_delta(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    lower: Tensor,
    upper: Tensor,
    epsilon: Tensor,
    alpha: Tensor,
    iterations: int,
) -> Tensor:
    delta = torch.empty_like(images)
    for channel in range(images.shape[1]):
        bound = float(epsilon[channel, 0, 0])
        delta[:, channel].uniform_(-bound, bound)
    delta = torch.maximum(torch.minimum(delta, upper - images), lower - images)
    for _ in range(iterations):
        delta.requires_grad_(True)
        loss = F.cross_entropy(model(images + delta), labels)
        gradient = torch.autograd.grad(loss, delta, only_inputs=True)[0]
        delta = delta.detach() + alpha * gradient.sign()
        delta = torch.maximum(torch.minimum(delta, epsilon), -epsilon)
        delta = torch.maximum(torch.minimum(delta, upper - images), lower - images)
    return delta.detach()


@torch.no_grad()
def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> Dict[str, float]:
    loss_sum = 0.0
    correct = 0
    examples = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        correct += int((logits.argmax(1) == labels).sum())
        examples += labels.numel()
        if max_batches and step >= max_batches:
            break
    return {"loss": loss_sum / examples, "accuracy": correct / examples, "n": examples}


def evaluate_pgd(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    logger: EventLogger,
) -> Dict[str, float]:
    lower, upper, epsilon, alpha = attack_limits(
        device,
        args.epsilon,
        args.alpha,
    )
    loss_sum = 0.0
    correct = 0
    examples = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        worst_loss = torch.full((labels.numel(),), -torch.inf, device=device)
        worst_logits = None
        for _ in range(args.restarts):
            delta = pgd_delta(
                model,
                images,
                labels,
                lower,
                upper,
                epsilon,
                alpha,
                args.pgd_iters,
            )
            with torch.no_grad():
                logits = model(images + delta)
                losses = F.cross_entropy(logits, labels, reduction="none")
                replace = losses >= worst_loss
                worst_loss = torch.where(replace, losses, worst_loss)
                if worst_logits is None:
                    worst_logits = logits
                else:
                    worst_logits[replace] = logits[replace]
        assert worst_logits is not None
        loss_sum += float(worst_loss.sum())
        correct += int((worst_logits.argmax(1) == labels).sum())
        examples += labels.numel()
        if step % args.progress_every == 0:
            logger.log(
                "pgd_progress",
                step=step,
                steps=len(loader),
                n=examples,
                accuracy=correct / examples,
            )
        if args.max_batches and step >= args.max_batches:
            break
    return {"loss": loss_sum / examples, "accuracy": correct / examples, "n": examples}


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    output_dir = Path(args.output_root) / args.condition
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = EventLogger(output_dir / "events.jsonl")
    atomic_json(output_dir / "args.json", vars(args))

    model = build_model(device)
    state = load_state(args.checkpoint)
    incompatibility = model.load_state_dict(state, strict=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise RuntimeError(str(incompatibility))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    rcp = validate_mask(model, load_rcp_mask(args.rcp_mask))
    magnitude = validate_mask(model, load_manifest_mask(args.magnitude_manifest))
    random_mask = validate_mask(model, load_manifest_mask(args.random_manifest))
    condition_masks = {
        "baseline": {},
        "rcp": rcp,
        "magnitude": magnitude,
        "random": random_mask,
    }
    selected = condition_masks[args.condition]
    handles = register_mask(model, selected)
    manifest = {
        "condition": args.condition,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checkpoint": args.checkpoint,
        "mask_summary": mask_summary(model, selected),
        "overlap_with_rcp": overlap(selected, rcp) if selected else None,
        "selected_rows": selected,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    logger.log("start", **{key: value for key, value in manifest.items() if key != "selected_rows"})

    loader = make_loader(args)
    start = time.time()
    torch.cuda.reset_peak_memory_stats()
    clean = evaluate_clean(model, loader, device, args.max_batches)
    logger.log("clean_complete", clean=clean)
    pgd = evaluate_pgd(model, loader, device, args, logger)
    result = {
        **manifest,
        "clean": clean,
        "pgd20": pgd,
        "elapsed_seconds": time.time() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
    }
    atomic_json(output_dir / "result.json", result)
    logger.log(
        "complete",
        condition=args.condition,
        clean=clean,
        pgd20=pgd,
        elapsed_seconds=result["elapsed_seconds"],
        peak_allocated_gib=result["peak_allocated_gib"],
    )
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
