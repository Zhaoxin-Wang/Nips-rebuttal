#!/usr/bin/env python3
"""Shared, auditable utilities for shift, CKA, and linear-probe experiments."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np
import torch
import torch.nn as nn


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    method: str
    checkpoint: str
    dataset: str
    image_size: int
    patch_size: int
    num_classes: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    expected_clean: float | None = None
    lora_alpha: float = 1.0


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(target)


def file_sha256(path: str | Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_provenance(path: str | Path, include_sha256: bool = False) -> Dict[str, Any]:
    source = Path(path).resolve()
    stat = source.stat()
    result: Dict[str, Any] = {
        "path": str(source),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_sha256:
        result["sha256"] = file_sha256(source)
    return result


def load_manifest(path: str | Path) -> tuple[str, List[ModelSpec], Dict[str, Any]]:
    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_dir = str(Path(payload["source_dir"]).resolve())
    defaults = dict(payload.get("defaults", {}))
    specs: List[ModelSpec] = []
    for raw in payload["models"]:
        item = {**defaults, **raw}
        specs.append(
            ModelSpec(
                name=str(item["name"]),
                label=str(item.get("label", item["name"])),
                method=str(item["method"]).lower(),
                checkpoint=str(Path(item["checkpoint"]).resolve()),
                dataset=str(item["dataset"]).lower(),
                image_size=int(item["image_size"]),
                patch_size=int(item["patch_size"]),
                num_classes=int(item["num_classes"]),
                mean=tuple(float(value) for value in item["mean"]),
                std=tuple(float(value) for value in item["std"]),
                expected_clean=(
                    None
                    if item.get("expected_clean") is None
                    else float(item["expected_clean"])
                ),
                lora_alpha=float(item.get("lora_alpha", 1.0)),
            )
        )
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("Manifest contains duplicate model names")
    return source_dir, specs, payload


def _unwrap_state_dict(payload: object) -> MutableMapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint is not a mapping: {type(payload)!r}")
    for key in ("state_dict", "model", "model_state_dict"):
        if key in payload and isinstance(payload[key], Mapping):
            payload = payload[key]
            break
    else:
        epoch_keys = sorted(
            (
                key
                for key in payload
                if isinstance(key, str) and key.startswith("state_dict")
            ),
            key=lambda key: int(key.replace("state_dict", "") or 0),
        )
        if epoch_keys:
            payload = payload[epoch_keys[-1]]
    return {
        str(key).removeprefix("module."): value
        for key, value in payload.items()
        if torch.is_tensor(value)
    }


def load_state(path: str | Path) -> MutableMapping[str, torch.Tensor]:
    return _unwrap_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)
    )


def build_vit(source_dir: str | Path, spec: ModelSpec) -> nn.Module:
    source = str(Path(source_dir).resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from model import ViT

    return ViT(
        name=None,
        pretrained=False,
        patches=spec.patch_size,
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
        image_size=spec.image_size,
        num_classes=spec.num_classes,
    )


def _merge_lora_into_dense(
    model: nn.Module,
    state: Mapping[str, torch.Tensor],
    alpha: float,
) -> None:
    dense_state = model.state_dict()
    lora_a_keys = sorted(key for key in state if key.endswith(".lora_A"))
    lora_b_keys = sorted(key for key in state if key.endswith(".lora_B"))
    if not lora_a_keys or len(lora_a_keys) != len(lora_b_keys):
        raise RuntimeError(
            "Invalid LoRA checkpoint: "
            f"lora_A={len(lora_a_keys)}, lora_B={len(lora_b_keys)}"
        )
    for key in list(dense_state):
        if key in state and state[key].shape == dense_state[key].shape:
            dense_state[key] = state[key]

    merged = 0
    for a_key in lora_a_keys:
        prefix = a_key[: -len(".lora_A")]
        b_key = f"{prefix}.lora_B"
        weight_key = f"{prefix}.weight"
        if b_key not in state or weight_key not in state:
            raise KeyError(f"Incomplete LoRA tensors for {prefix}")
        if weight_key not in dense_state:
            raise KeyError(f"LoRA target is absent from dense model: {weight_key}")
        rank = int(state[a_key].shape[0])
        if rank <= 0:
            raise ValueError(f"Invalid LoRA rank for {prefix}: {rank}")
        delta = (state[b_key] @ state[a_key]) * (alpha / rank)
        if delta.shape != state[weight_key].shape:
            raise ValueError(
                f"LoRA shape mismatch for {prefix}: "
                f"delta={tuple(delta.shape)}, weight={tuple(state[weight_key].shape)}"
            )
        dense_state[weight_key] = state[weight_key] + delta
        bias_key = f"{prefix}.bias"
        if bias_key in state and bias_key in dense_state:
            dense_state[bias_key] = state[bias_key]
        merged += 1
    if merged != len(lora_a_keys):
        raise RuntimeError(
            f"Expected to merge {len(lora_a_keys)} LoRA targets, merged {merged}"
        )
    model.load_state_dict(dense_state, strict=True)


def build_loaded_model(source_dir: str | Path, spec: ModelSpec) -> nn.Module:
    checkpoint = Path(spec.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model = build_vit(source_dir, spec)
    state = load_state(checkpoint)
    if spec.method == "lora":
        _merge_lora_into_dense(model, state, alpha=spec.lora_alpha)
    elif spec.method in {"dense", "full", "saft", "pretrained"}:
        model.load_state_dict(state, strict=True)
    else:
        raise ValueError(f"Unknown checkpoint method: {spec.method}")
    return model


@torch.inference_mode()
def evaluate_accuracy(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
) -> Dict[str, float | int]:
    model.eval()
    correct = 0
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        count += int(labels.numel())
    return {
        "accuracy": 100.0 * correct / count,
        "correct": correct,
        "examples": count,
    }


def validate_expected_clean(
    spec: ModelSpec,
    observed: float,
    tolerance_pp: float,
) -> None:
    if spec.expected_clean is None:
        return
    error = abs(observed - spec.expected_clean)
    if error > tolerance_pp:
        raise RuntimeError(
            f"{spec.name} checkpoint load/protocol validation failed: "
            f"observed clean={observed:.4f}, expected={spec.expected_clean:.4f}, "
            f"|diff|={error:.4f} > {tolerance_pp:.4f} pp"
        )


def require_shared_input_protocol(specs: Sequence[ModelSpec]) -> ModelSpec:
    if not specs:
        raise ValueError("No model specs")
    reference = specs[0]
    fields = ("dataset", "image_size", "patch_size", "num_classes", "mean", "std")
    for spec in specs[1:]:
        mismatches = [
            field
            for field in fields
            if getattr(spec, field) != getattr(reference, field)
        ]
        if mismatches:
            raise ValueError(
                f"Models do not share an input protocol: "
                f"{reference.name} vs {spec.name}, mismatches={mismatches}"
            )
    return reference


def forward_block_cls(
    model: nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, List[torch.Tensor]]:
    """Return final normalized CLS features and CLS output after every block."""
    batch = images.shape[0]
    tokens = model.patch_embedding(images).flatten(2).transpose(1, 2)
    tokens = torch.cat(
        (model.class_token.expand(batch, -1, -1), tokens), dim=1
    )
    tokens = model.positional_embedding(tokens)
    block_features: List[torch.Tensor] = []
    for block in model.transformer.blocks:
        tokens = block(tokens, None)
        block_features.append(tokens[:, 0, :])
    final_features = model.norm(tokens)[:, 0, :]
    return final_features, block_features


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
