#!/usr/bin/env python3
"""Shared, auditable utilities for the CINIC-10 ViT-B/4 experiments."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CINIC_MEAN = (0.47889522, 0.47227842, 0.43047404)
CINIC_STD = (0.24205776, 0.23828046, 0.25874835)
TARGET_LINEAR_TOKENS = (
    ".attn.proj_q",
    ".attn.proj_k",
    ".attn.proj_v",
    ".pwff.fc1",
    ".pwff.fc2",
)


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: str | Path, payload: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(target)


def append_jsonl(path: str | Path, payload: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def build_vit(source_dir: str | Path) -> nn.Module:
    source = str(Path(source_dir).resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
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


def _unwrap_state_dict(payload: object) -> MutableMapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint is not a mapping: {type(payload)!r}")
    for key in ("state_dict", "model", "model_state_dict"):
        if key in payload and isinstance(payload[key], Mapping):
            payload = payload[key]
            break
    else:
        epoch_keys = sorted(
            (key for key in payload if isinstance(key, str) and key.startswith("state_dict")),
            key=lambda key: int(key.replace("state_dict", "") or 0),
        )
        if epoch_keys:
            payload = payload[epoch_keys[-1]]
    return {
        str(key).removeprefix("module."): value
        for key, value in payload.items()
        if torch.is_tensor(value)
    }


def load_dense_checkpoint(
    model: nn.Module, checkpoint: str | Path, strict: bool = True
) -> Tuple[List[str], List[str]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = _unwrap_state_dict(payload)
    result = model.load_state_dict(state, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)


def save_dense_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: Mapping,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "metadata": dict(metadata),
        },
        temporary,
    )
    temporary.replace(target)


def cinic_split(data_root: str | Path, split: str) -> Path:
    root = Path(data_root)
    candidates = (root / split, root / "CINIC-10" / split)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find CINIC-10 split {split!r}; checked "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def make_dataset(data_root: str | Path, split: str, augment: bool):
    operations: List[object] = []
    if augment:
        operations.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(CINIC_MEAN, CINIC_STD),
        ]
    )
    return datasets.ImageFolder(
        str(cinic_split(data_root, split)),
        transform=transforms.Compose(operations),
    )


def make_loader(
    data_root: str | Path,
    split: str,
    batch_size: int,
    workers: int,
    shuffle: bool,
    augment: bool,
    seed: int,
) -> DataLoader:
    dataset = make_dataset(data_root, split, augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=False,
        generator=generator,
    )


def verify_cinic_layout(data_root: str | Path) -> Dict[str, object]:
    expected_classes = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
    result: Dict[str, object] = {"splits": {}}
    for split in ("train", "valid", "test"):
        dataset = make_dataset(data_root, split, augment=False)
        if dataset.classes != expected_classes:
            raise RuntimeError(
                f"Unexpected class order for {split}: {dataset.classes}; "
                f"expected {expected_classes}"
            )
        per_class = {name: 0 for name in dataset.classes}
        for _, label in dataset.samples:
            per_class[dataset.classes[label]] += 1
        if len(dataset) != 90_000 or set(per_class.values()) != {9_000}:
            raise RuntimeError(
                f"Unexpected CINIC-10 counts in {split}: total={len(dataset)}, "
                f"per_class={per_class}"
            )
        result["splits"][split] = {
            "total": len(dataset),
            "per_class": per_class,
            "root": str(cinic_split(data_root, split)),
        }
    result["classes"] = expected_classes
    result["mean"] = list(CINIC_MEAN)
    result["std"] = list(CINIC_STD)
    return result


def target_linears(model: nn.Module) -> Dict[str, nn.Linear]:
    selected = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and any(name.endswith(token) for token in TARGET_LINEAR_TOKENS)
    }
    if len(selected) != 60:
        raise RuntimeError(f"Expected 60 SAFT/LoRA target linears, found {len(selected)}")
    return selected


def _parent_and_leaf(model: nn.Module, name: str) -> Tuple[nn.Module, str]:
    parent: nn.Module = model
    pieces = name.split(".")
    for piece in pieces[:-1]:
        parent = parent[int(piece)] if piece.isdigit() else getattr(parent, piece)
    return parent, pieces[-1]


class LoRALinear(nn.Module):
    def __init__(self, source: nn.Linear, rank: int = 32, alpha: float = 1.0):
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.rank = rank
        self.scaling = alpha / rank
        self.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(source.bias.detach().clone())
        self.lora_A = nn.Parameter(source.weight.new_empty(rank, source.in_features))
        self.lora_B = nn.Parameter(source.weight.new_zeros(source.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = F.linear(inputs, self.weight, self.bias)
        update = F.linear(F.linear(inputs, self.lora_A), self.lora_B)
        return base + self.scaling * update

    def effective_weight(self) -> torch.Tensor:
        return self.weight + self.scaling * (self.lora_B @ self.lora_A)


class SelectiveLinear(nn.Module):
    def __init__(self, source: nn.Linear, selected_rows: Sequence[int]):
        super().__init__()
        selected = torch.as_tensor(
            sorted(set(selected_rows)), dtype=torch.long, device=source.weight.device
        )
        if selected.numel() == 0:
            raise ValueError("SAFT selected_rows cannot be empty")
        if int(selected.min()) < 0 or int(selected.max()) >= source.out_features:
            raise IndexError(
                f"SAFT selected row outside [0, {source.out_features}): {selected.tolist()}"
            )
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(source.bias.detach().clone())
        self.saft_extra = nn.Parameter(
            source.weight.new_zeros(selected.numel(), source.in_features)
        )
        self.register_buffer("selected_rows", selected)
        selection_map = source.weight.new_zeros(selected.numel(), source.out_features)
        selection_map[
            torch.arange(selected.numel(), device=source.weight.device), selected
        ] = 1.0
        self.register_buffer("selection_map", selection_map)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = F.linear(inputs, self.weight, self.bias)
        selected_update = F.linear(inputs, self.saft_extra)
        return base + torch.matmul(selected_update, self.selection_map)

    def effective_weight(self) -> torch.Tensor:
        weight = self.weight.clone()
        weight.index_add_(0, self.selected_rows, self.saft_extra)
        return weight


def configure_method(
    model: nn.Module,
    method: str,
    mask: Mapping[str, Sequence[int]] | None = None,
    lora_rank: int = 32,
    lora_alpha: float = 1.0,
) -> Dict[str, object]:
    method = method.lower()
    targets = target_linears(model)
    if method == "full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    elif method == "lora":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for name, source in list(targets.items()):
            parent, leaf = _parent_and_leaf(model, name)
            setattr(parent, leaf, LoRALinear(source, rank=lora_rank, alpha=lora_alpha))
        for name, parameter in model.named_parameters():
            trainable = (
                "lora_" in name
                or "norm" in name
                or "class_token" in name
                or "embedding" in name
                or ".proj." in name
                or name.endswith("bias")
            )
            parameter.requires_grad_(trainable)
    elif method == "saft":
        if mask is None:
            raise ValueError("SAFT requires a CINIC-specific mask")
        if set(mask) != set(targets):
            missing = sorted(set(targets) - set(mask))
            unexpected = sorted(set(mask) - set(targets))
            raise RuntimeError(f"Mask/target mismatch: missing={missing}, unexpected={unexpected}")
        for name, source in list(targets.items()):
            parent, leaf = _parent_and_leaf(model, name)
            setattr(parent, leaf, SelectiveLinear(source, mask[name]))
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        for module in model.modules():
            if isinstance(module, SelectiveLinear):
                module.weight.requires_grad_(False)
    else:
        raise ValueError(f"Unknown method: {method}")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "method": method,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": 100.0 * trainable / total,
        "target_linear_count": len(targets),
        "lora_rank": lora_rank if method == "lora" else None,
        "lora_alpha": lora_alpha if method == "lora" else None,
    }


@torch.no_grad()
def merged_dense_model(model: nn.Module, source_dir: str | Path) -> nn.Module:
    dense = build_vit(source_dir)
    dense_state = dense.state_dict()
    model_state = model.state_dict()
    for key in list(dense_state):
        if key in model_state:
            dense_state[key] = model_state[key].detach().cpu()
    dense.load_state_dict(dense_state, strict=False)
    wrapped = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (LoRALinear, SelectiveLinear))
    ]
    for name, module in wrapped:
        destination = dict(dense.named_modules())[name]
        assert isinstance(destination, nn.Linear)
        destination.weight.copy_(module.effective_weight().detach().cpu())
        if module.bias is not None:
            destination.bias.copy_(module.bias.detach().cpu())
    return dense


def normalization_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(CINIC_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CINIC_STD, device=device).view(1, 3, 1, 1)
    return (0.0 - mean) / std, (1.0 - mean) / std


def pgd_delta(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    epsilon: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    random_start: bool = True,
) -> torch.Tensor:
    device = inputs.device
    lower, upper = normalization_bounds(device)
    std = torch.tensor(CINIC_STD, device=device).view(1, 3, 1, 1)
    epsilon_normalized = epsilon / std
    alpha_normalized = alpha / std
    delta = torch.zeros_like(inputs)
    if random_start:
        delta.uniform_(-1.0, 1.0)
        delta.mul_(epsilon_normalized)
        delta.copy_(torch.maximum(torch.minimum(delta, upper - inputs), lower - inputs))
    for _ in range(steps):
        delta.requires_grad_(True)
        with torch.enable_grad():
            loss = F.cross_entropy(model(inputs + delta), labels)
        gradient = torch.autograd.grad(loss, delta, only_inputs=True)[0]
        delta = delta.detach() + alpha_normalized * gradient.detach().sign()
        delta = torch.maximum(torch.minimum(delta, epsilon_normalized), -epsilon_normalized)
        delta = torch.maximum(torch.minimum(delta, upper - inputs), lower - inputs)
    return delta.detach()


@torch.no_grad()
def evaluate_clean(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    model.eval()
    correct = 0
    loss_sum = 0.0
    count = 0
    started = time.perf_counter()
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(inputs)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    return {
        "loss": loss_sum / count,
        "accuracy": 100.0 * correct / count,
        "examples": count,
        "seconds": time.perf_counter() - started,
    }


def evaluate_pgd(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    steps: int = 20,
) -> Dict[str, float]:
    model.eval()
    correct = 0
    loss_sum = 0.0
    count = 0
    started = time.perf_counter()
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        delta = pgd_delta(model, inputs, labels, steps=steps)
        with torch.no_grad():
            logits = model(inputs + delta)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.numel()
    return {
        "loss": loss_sum / count,
        "accuracy": 100.0 * correct / count,
        "examples": count,
        "steps": steps,
        "epsilon": 8.0 / 255.0,
        "alpha": 2.0 / 255.0,
        "random_start": True,
        "restarts": 1,
        "seconds": time.perf_counter() - started,
    }


def epoch_lr(epoch_position: float, epochs: int, base_lr: float) -> float:
    if epoch_position < epochs - 5:
        return base_lr
    if epoch_position < epochs - 2:
        return base_lr * 0.1
    return base_lr * 0.01
