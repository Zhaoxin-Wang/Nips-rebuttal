#!/usr/bin/env python3
"""Benchmark the one-time cost of RCP gradient-saliency calibration."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Sequence, Tuple

os.environ.setdefault("CONDA_PREFIX", sys.prefix)

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TARGET_MODULE_SUFFIXES = (
    "attn.proj_q",
    "attn.proj_k",
    "attn.proj_v",
    "pwff.fc1",
    "pwff.fc2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("precomputed", "online"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--adv-data-dir", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--attack-iters", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--top-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def json_dump(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def build_model() -> nn.Module:
    from model import ViT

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
    )


def load_initial_state(path: str) -> Dict[str, Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(state)!r}")
    return {str(key).replace("module.", ""): value.cpu() for key, value in state.items()}


def make_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def make_loader(args: argparse.Namespace) -> DataLoader:
    if args.mode == "precomputed":
        dataset = datasets.ImageFolder(args.adv_data_dir, transform=make_transform())
    else:
        dataset = datasets.CIFAR10(
            args.data_dir,
            train=True,
            transform=make_transform(),
            download=False,
        )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=generator,
    )


def attack_limits(
    device: torch.device,
    epsilon_pixels: float,
    alpha_pixels: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    mean = torch.tensor(MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(STD, device=device).view(3, 1, 1)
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
    attack_iters: int,
) -> Tensor:
    was_training = model.training
    model.eval()
    delta = torch.empty_like(images).uniform_(-1.0, 1.0) * epsilon
    delta = torch.maximum(torch.minimum(delta, upper - images), lower - images)
    for _ in range(attack_iters):
        delta.requires_grad_(True)
        loss = F.cross_entropy(model(images + delta), labels)
        gradient = torch.autograd.grad(loss, delta, only_inputs=True)[0]
        delta = delta.detach() + alpha * gradient.detach().sign()
        delta = torch.maximum(torch.minimum(delta, epsilon), -epsilon)
        delta = torch.maximum(torch.minimum(delta, upper - images), lower - images)
    model.train(was_training)
    return delta.detach()


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def stats(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p95": percentile(values, 0.95),
    }


class SaliencyCollector:
    def __init__(self, model: nn.Module):
        self.enabled = True
        self.grad_stats: DefaultDict[str, Tensor] = defaultdict(
            lambda: torch.tensor([])
        )
        self.handles = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not name.endswith(TARGET_MODULE_SUFFIXES):
                continue
            self.handles.append(
                module.register_full_backward_hook(self._make_hook(name))
            )
        if len(self.handles) != 60:
            raise RuntimeError(f"Expected 60 target modules, got {len(self.handles)}")

    def _make_hook(self, name: str):
        def hook(module: nn.Module, grad_input: object, grad_output: object) -> None:
            del module, grad_input
            if not self.enabled:
                return
            gradient = grad_output[0].detach()
            gradient = gradient.reshape(-1, gradient.shape[-1])
            mean_gradient = gradient.abs().mean(dim=0).cpu()
            current = self.grad_stats[name]
            if current.numel() == 0 or current.shape != mean_gradient.shape:
                self.grad_stats[name] = torch.zeros_like(mean_gradient)
            self.grad_stats[name] += mean_gradient

        return hook

    def reset(self) -> None:
        self.grad_stats = defaultdict(lambda: torch.tensor([]))

    def rank_and_save(
        self,
        steps: int,
        top_ratio: float,
        output_dir: Path,
    ) -> Dict[str, object]:
        start = time.perf_counter()
        important_neurons: Dict[str, List[int]] = {}
        score_payload: Dict[str, Tensor] = {}
        for name, accumulated in self.grad_stats.items():
            mean_gradient = accumulated / steps
            sorted_scores, sorted_indices = torch.sort(
                mean_gradient, descending=True
            )
            count = max(1, math.ceil(mean_gradient.numel() * top_ratio))
            selected = sorted_indices[:count].sort().values.tolist()
            important_neurons[name] = [int(index) for index in selected]
            score_payload[name] = mean_gradient
        if len(important_neurons) != 60:
            raise RuntimeError(
                f"Expected scores for 60 target modules, got {len(important_neurons)}"
            )
        torch.save(important_neurons, output_dir / "rcp_mask.pth")
        torch.save(score_payload, output_dir / "rcp_scores.pth")
        elapsed = time.perf_counter() - start
        return {
            "seconds": elapsed,
            "modules": len(important_neurons),
            "selected_rows": sum(len(rows) for rows in important_neurons.values()),
            "mask_bytes": (output_dir / "rcp_mask.pth").stat().st_size,
            "scores_bytes": (output_dir / "rcp_scores.pth").stat().st_size,
        }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    set_seed(args.seed)

    output_dir = Path(args.output_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    json_dump(output_dir / "args.json", vars(args))

    device = torch.device("cuda")
    model = build_model()
    model.load_state_dict(load_initial_state(args.init_checkpoint), strict=True)
    model = model.to(device)
    collector = SaliencyCollector(model)
    loader = make_loader(args)
    lower, upper, epsilon, alpha = attack_limits(
        device, args.epsilon, args.alpha
    )

    def calibration_step(images: Tensor, labels: Tensor) -> float:
        if args.mode == "online":
            collector.enabled = False
            delta = pgd_delta(
                model,
                images,
                labels,
                lower,
                upper,
                epsilon,
                alpha,
                args.attack_iters,
            )
            collector.enabled = True
            images = images + delta
        model.train()
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        return float(loss.detach())

    iterator = iter(loader)

    def next_batch() -> Tuple[Tensor, Tensor]:
        nonlocal iterator
        try:
            images, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, labels = next(iterator)
        return (
            images.to(device, non_blocking=True),
            labels.to(device, non_blocking=True),
        )

    collector.enabled = False
    for _ in range(args.warmup_steps):
        warm_images, warm_labels = next_batch()
        calibration_step(warm_images, warm_labels)
    torch.cuda.synchronize()
    collector.reset()
    collector.enabled = True
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    wall_times: List[float] = []
    gpu_times: List[float] = []
    losses: List[float] = []
    steps_to_measure = len(loader) if args.mode == "precomputed" else args.measure_steps

    if args.mode == "precomputed":
        iterator = iter(loader)

    for _ in range(steps_to_measure):
        wall_start = time.perf_counter()
        images, labels = next_batch()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        losses.append(calibration_step(images, labels))
        end_event.record()
        torch.cuda.synchronize()
        wall_times.append(time.perf_counter() - wall_start)
        gpu_times.append(start_event.elapsed_time(end_event) / 1000.0)

    loop_wall_seconds = sum(wall_times)
    ranking = collector.rank_and_save(
        steps_to_measure,
        args.top_ratio,
        output_dir,
    )
    projected_steps = len(loader)
    if args.mode == "precomputed":
        projected_loop_seconds = loop_wall_seconds
    else:
        projected_loop_seconds = statistics.fmean(wall_times) * projected_steps
    projected_total_seconds = projected_loop_seconds + ranking["seconds"]

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    result = {
        "schema_version": 1,
        "run_name": args.run_name,
        "mode": args.mode,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": "fp32",
        "dataset_images": len(loader.dataset),
        "batch_size": args.batch_size,
        "dataset_steps": len(loader),
        "warmup_steps": args.warmup_steps,
        "measured_steps": steps_to_measure,
        "attack_iterations": args.attack_iters if args.mode == "online" else 0,
        "seconds_per_step": {
            "wall": stats(wall_times),
            "gpu": stats(gpu_times),
        },
        "measured_loop_seconds": loop_wall_seconds,
        "ranking_and_serialization": ranking,
        "projected_calibration": {
            "steps": projected_steps,
            "loop_seconds": projected_loop_seconds,
            "total_seconds": projected_total_seconds,
            "total_minutes": projected_total_seconds / 60.0,
        },
        "memory_gib": {
            "peak_allocated": peak_allocated / 2**30,
            "peak_reserved": peak_reserved / 2**30,
        },
        "loss": {"last": losses[-1]},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    json_dump(output_dir / "result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
