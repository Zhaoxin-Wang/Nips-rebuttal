#!/usr/bin/env python3
"""Short-run cost benchmark for SAFT, LoRA, and full adversarial training.

The benchmark uses the same CIFAR-10 ViT-B/4 backbone, PGD-10 inner attack,
batch size, precision, optimizer family, and projected training-step count for
all methods.  It records both PyTorch allocated/reserved peak memory and stable
per-step timings after warm-up.
"""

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
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

os.environ.setdefault("CONDA_PREFIX", sys.prefix)

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)
TARGET_SUFFIXES = (
    "attn.proj_q.weight",
    "attn.proj_k.weight",
    "attn.proj_v.weight",
    "pwff.fc1.weight",
    "pwff.fc2.weight",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("saft", "lora", "full"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--adv-mask", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--attack-iters", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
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


def build_base_model() -> nn.Module:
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


def build_lora_model() -> nn.Module:
    from model_lora import ViT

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


def load_mask(path: str) -> Dict[str, List[int]]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise TypeError(f"Mask must be a dictionary, got {type(raw)!r}")
    result: Dict[str, List[int]] = {}
    for key, indices in raw.items():
        name = str(key)
        if name.endswith(".weight"):
            name = name[: -len(".weight")]
        result[name] = sorted({int(index) for index in indices})
    return result


def rows_from_mask(
    model: nn.Module,
    mask: Mapping[str, Sequence[int]],
) -> Dict[str, Tensor]:
    parameters = dict(model.named_parameters())
    expected = {
        name
        for name, parameter in model.named_parameters()
        if parameter.ndim == 2 and name.endswith(TARGET_SUFFIXES)
    }
    selected: Dict[str, Tensor] = {}
    for module_name, row_list in mask.items():
        weight_name = module_name + ".weight"
        if weight_name not in expected:
            continue
        rows = torch.tensor(sorted({int(row) for row in row_list}), dtype=torch.long)
        if rows.numel() == 0:
            raise ValueError(f"No selected rows for {weight_name}")
        if int(rows.min()) < 0 or int(rows.max()) >= parameters[weight_name].shape[0]:
            raise IndexError(f"Row out of range for {weight_name}")
        selected[weight_name] = rows
    missing = sorted(expected - set(selected))
    if missing:
        raise ValueError(f"Mask/model mismatch; missing target tensors: {missing}")
    return selected


class CompactRowAdam:
    """Adam with moments and updates only for selected output rows."""

    def __init__(
        self,
        entries: Sequence[Tuple[str, nn.Parameter, Tensor]],
        lr: float,
        weight_decay: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.entries = list(entries)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.step_number = 0
        self.exp_avg: Dict[str, Tensor] = {}
        self.exp_avg_sq: Dict[str, Tensor] = {}

    def zero_grad(self) -> None:
        for _, parameter, _ in self.entries:
            parameter.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_number += 1
        bias_correction1 = 1.0 - self.beta1**self.step_number
        bias_correction2 = 1.0 - self.beta2**self.step_number
        step_size = self.lr / bias_correction1
        denominator_scale = math.sqrt(bias_correction2)
        for name, parameter, rows in self.entries:
            if parameter.grad is None:
                continue
            rows_device = rows.to(parameter.device, non_blocking=True)
            gradient = parameter.grad.index_select(0, rows_device)
            selected = parameter.data.index_select(0, rows_device)
            if self.weight_decay:
                gradient = gradient.add(selected, alpha=self.weight_decay)
            if name not in self.exp_avg:
                self.exp_avg[name] = torch.zeros_like(gradient)
                self.exp_avg_sq[name] = torch.zeros_like(gradient)
            first = self.exp_avg[name]
            second = self.exp_avg_sq[name]
            first.mul_(self.beta1).add_(gradient, alpha=1.0 - self.beta1)
            second.mul_(self.beta2).addcmul_(
                gradient, gradient, value=1.0 - self.beta2
            )
            denominator = second.sqrt().div_(denominator_scale).add_(self.eps)
            selected.addcdiv_(first, denominator, value=-step_size)
            parameter.data.index_copy_(0, rows_device, selected)


def clip_selected_grad_norm_(
    entries: Iterable[Tuple[str, nn.Parameter, Tensor]],
    max_norm: float,
) -> float:
    squared_norm = torch.zeros((), device="cuda")
    cached: List[Tuple[nn.Parameter, Tensor]] = []
    for _, parameter, rows in entries:
        if parameter.grad is None:
            continue
        rows_device = rows.to(parameter.device, non_blocking=True)
        selected_gradient = parameter.grad.index_select(0, rows_device)
        squared_norm += selected_gradient.float().square().sum()
        cached.append((parameter, rows_device))
    total_norm = squared_norm.sqrt()
    scale = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    if float(scale) < 1.0:
        for parameter, rows_device in cached:
            values = parameter.grad.index_select(0, rows_device)
            values.mul_(scale)
            parameter.grad.index_copy_(0, rows_device, values)
    return float(total_norm)


def make_loader(args: argparse.Namespace) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    dataset = datasets.CIFAR10(
        args.data_dir, train=True, transform=transform, download=False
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
    if not values:
        raise ValueError("No values")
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


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    source_dir = str(Path(args.source_dir).resolve())
    sys.path.insert(0, source_dir)
    set_seed(args.seed)

    output_dir = Path(args.output_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    json_dump(output_dir / "args.json", vars(args))

    device = torch.device("cuda")
    initial_state = load_initial_state(args.init_checkpoint)
    load_audit: Dict[str, object] = {}

    if args.mode == "lora":
        model = build_lora_model()
        incompatible = model.load_state_dict(initial_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = list(incompatible.missing_keys)
        invalid_missing = [key for key in missing if "lora_" not in key]
        if unexpected or invalid_missing:
            raise RuntimeError(
                f"LoRA checkpoint mismatch: unexpected={unexpected}, "
                f"invalid_missing={invalid_missing}"
            )
        from transformer_lora import mark_only_lora_as_trainable

        mark_only_lora_as_trainable(model, bias="all")
        load_audit = {"missing_lora_keys": len(missing), "unexpected_keys": unexpected}
    else:
        model = build_base_model()
        model.load_state_dict(initial_state, strict=True)

    model = model.to(device)
    selected_rows: Dict[str, Tensor] = {}
    sparse_entries: List[Tuple[str, nn.Parameter, Tensor]] = []

    if args.mode == "saft":
        selected_rows = rows_from_mask(model, load_mask(args.adv_mask))
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        parameters = dict(model.named_parameters())
        for name, rows in selected_rows.items():
            parameters[name].requires_grad_(True)
            sparse_entries.append((name, parameters[name], rows))
        optimizer: object = CompactRowAdam(
            sparse_entries,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        updated_coordinates = sum(
            int(rows.numel()) * int(parameters[name].shape[1])
            for name, rows in selected_rows.items()
        )
        optimizer_state_coordinates = 2 * updated_coordinates
    else:
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(
            trainable,
            lr=args.lr,
            weight_decay=args.weight_decay,
            foreach=False,
        )
        updated_coordinates = sum(int(parameter.numel()) for parameter in trainable)
        optimizer_state_coordinates = 2 * updated_coordinates

    total_parameters = sum(int(parameter.numel()) for parameter in model.parameters())
    autograd_parameters = sum(
        int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad
    )
    loader = make_loader(args)
    steps_per_epoch = len(loader)
    projected_steps = args.epochs * steps_per_epoch
    lower, upper, epsilon, alpha = attack_limits(
        device, args.epsilon, args.alpha
    )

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

    def train_step(images: Tensor, labels: Tensor) -> float:
        model.train()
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
        optimizer.zero_grad()
        loss = F.cross_entropy(model(images + delta), labels)
        loss.backward()
        if args.mode == "saft":
            clip_selected_grad_norm_(sparse_entries, args.grad_clip)
        else:
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                args.grad_clip,
            )
        optimizer.step()
        return float(loss.detach())

    warmup_losses: List[float] = []
    for _ in range(args.warmup_steps):
        batch_images, batch_labels = next_batch()
        warmup_losses.append(train_step(batch_images, batch_labels))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    wall_times: List[float] = []
    gpu_times: List[float] = []
    measured_losses: List[float] = []
    for _ in range(args.measure_steps):
        wall_start = time.perf_counter()
        batch_images, batch_labels = next_batch()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        measured_losses.append(train_step(batch_images, batch_labels))
        end_event.record()
        torch.cuda.synchronize()
        wall_times.append(time.perf_counter() - wall_start)
        gpu_times.append(start_event.elapsed_time(end_event) / 1000.0)

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    current_allocated = torch.cuda.memory_allocated()
    current_reserved = torch.cuda.memory_reserved()
    wall_statistics = stats(wall_times)
    gpu_statistics = stats(gpu_times)

    result = {
        "schema_version": 1,
        "run_name": args.run_name,
        "mode": args.mode,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_index_visible": int(torch.cuda.current_device()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "precision": "fp32",
        "optimizer": "Adam",
        "adam_foreach": False if args.mode != "saft" else None,
        "batch_size": args.batch_size,
        "attack": {
            "name": "PGD",
            "iterations": args.attack_iters,
            "epsilon_pixels": args.epsilon,
            "alpha_pixels": args.alpha,
            "random_start": True,
        },
        "epochs": args.epochs,
        "steps_per_epoch": steps_per_epoch,
        "projected_training_steps": projected_steps,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measure_steps,
        "parameters": {
            "total_model": total_parameters,
            "autograd_trainable": autograd_parameters,
            "updated": updated_coordinates,
            "updated_fraction_of_base_model": updated_coordinates / 85152010,
            "optimizer_state_coordinates": optimizer_state_coordinates,
        },
        "memory_bytes": {
            "peak_allocated": peak_allocated,
            "peak_reserved": peak_reserved,
            "current_allocated": current_allocated,
            "current_reserved": current_reserved,
        },
        "memory_gib": {
            "peak_allocated": peak_allocated / 2**30,
            "peak_reserved": peak_reserved / 2**30,
            "current_allocated": current_allocated / 2**30,
            "current_reserved": current_reserved / 2**30,
        },
        "seconds_per_step": {
            "wall": wall_statistics,
            "gpu": gpu_statistics,
        },
        "projected_training_time": {
            "wall_seconds_from_mean": projected_steps * wall_statistics["mean"],
            "wall_hours_from_mean": projected_steps * wall_statistics["mean"] / 3600.0,
            "gpu_seconds_from_mean": projected_steps * gpu_statistics["mean"],
            "gpu_hours_from_mean": projected_steps * gpu_statistics["mean"] / 3600.0,
        },
        "loss": {
            "last_warmup": warmup_losses[-1],
            "last_measured": measured_losses[-1],
        },
        "load_audit": load_audit,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    json_dump(output_dir / "result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
