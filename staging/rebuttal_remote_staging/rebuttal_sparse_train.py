#!/usr/bin/env python3
"""Strict row-sparse adversarial fine-tuning for the NeurIPS rebuttal.

This script intentionally lives outside the historical experiment folders.  It
uses a compact momentum buffer and applies SGD (including weight decay) only to
the selected rows.  Every other model coordinate remains bitwise equal to the
initial clean checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

# The server often invokes the environment's Python directly instead of
# activating micromamba. Triton expects this variable during torch import.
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
    "attn.proj_q.weight",
    "attn.proj_k.weight",
    "attn.proj_v.weight",
    "pwff.fc1.weight",
    "pwff.fc2.weight",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        required=True,
        choices=("adv", "clean", "magnitude", "random"),
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--adv-mask", required=True)
    parser.add_argument("--clean-mask", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-seed", type=int, default=20260725)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--attack-iters", type=int, default=10)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--eval-restarts", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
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


class JsonlLogger:
    def __init__(self, path: Path):
        self.path = path

    def log(self, event: str, **values: object) -> None:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event}
        record.update(values)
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


def target_weight_names(model: nn.Module) -> List[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if parameter.ndim == 2 and name.endswith(TARGET_SUFFIXES)
    ]


def rows_from_mask(
    model: nn.Module,
    mask: Mapping[str, Sequence[int]],
) -> Dict[str, Tensor]:
    parameters = dict(model.named_parameters())
    selected: Dict[str, Tensor] = {}
    expected = set(target_weight_names(model))
    observed: set[str] = set()
    for module_name, row_list in mask.items():
        weight_name = module_name + ".weight"
        if weight_name not in expected:
            continue
        rows = torch.tensor(sorted({int(row) for row in row_list}), dtype=torch.long)
        out_features = parameters[weight_name].shape[0]
        if rows.numel() == 0:
            raise ValueError(f"No selected rows for {weight_name}")
        if int(rows.min()) < 0 or int(rows.max()) >= out_features:
            raise IndexError(f"Row outside [0, {out_features}) for {weight_name}")
        selected[weight_name] = rows
        observed.add(weight_name)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(f"Mask/model mismatch: missing={missing}, extra={extra}")
    return selected


def derive_selection(
    selection: str,
    model: nn.Module,
    init_state: Mapping[str, Tensor],
    adv_mask_path: str,
    clean_mask_path: str,
    selection_seed: int,
) -> Dict[str, Tensor]:
    template = rows_from_mask(model, load_mask(adv_mask_path))
    if selection == "adv":
        return template
    if selection == "clean":
        clean = rows_from_mask(model, load_mask(clean_mask_path))
        for name in template:
            if clean[name].numel() != template[name].numel():
                raise ValueError(f"Budget mismatch in clean mask for {name}")
        return clean

    result: Dict[str, Tensor] = {}
    generator = torch.Generator(device="cpu")
    generator.manual_seed(selection_seed)
    for name, template_rows in template.items():
        count = template_rows.numel()
        weight = init_state[name].float()
        if selection == "magnitude":
            score = torch.linalg.vector_norm(weight, ord=2, dim=1)
            rows = torch.topk(score, k=count, largest=True, sorted=False).indices
        elif selection == "random":
            rows = torch.randperm(weight.shape[0], generator=generator)[:count]
        else:
            raise AssertionError(selection)
        result[name] = rows.sort().values.long()
    return result


@dataclass
class SelectionSummary:
    tensors: int
    rows: int
    coordinates: int
    model_parameters: int
    coordinate_fraction: float
    dense_gradient_coordinates: int
    compact_optimizer_coordinates: int


def summarize_selection(
    model: nn.Module,
    selected_rows: Mapping[str, Tensor],
) -> SelectionSummary:
    parameters = dict(model.named_parameters())
    coordinates = sum(
        int(rows.numel()) * int(parameters[name].shape[1])
        for name, rows in selected_rows.items()
    )
    dense_gradient_coordinates = sum(
        int(parameters[name].numel()) for name in selected_rows
    )
    model_parameters = sum(int(parameter.numel()) for parameter in model.parameters())
    return SelectionSummary(
        tensors=len(selected_rows),
        rows=sum(int(rows.numel()) for rows in selected_rows.values()),
        coordinates=coordinates,
        model_parameters=model_parameters,
        coordinate_fraction=coordinates / model_parameters,
        dense_gradient_coordinates=dense_gradient_coordinates,
        compact_optimizer_coordinates=coordinates,
    )


def overlap_summary(
    selected_rows: Mapping[str, Tensor],
    adv_rows: Mapping[str, Tensor],
) -> Dict[str, float]:
    intersection = 0
    union = 0
    selected_total = 0
    adv_total = 0
    for name in selected_rows:
        left = set(selected_rows[name].tolist())
        right = set(adv_rows[name].tolist())
        intersection += len(left & right)
        union += len(left | right)
        selected_total += len(left)
        adv_total += len(right)
    return {
        "row_intersection": intersection,
        "row_union": union,
        "row_jaccard": intersection / union,
        "row_overlap_over_selected": intersection / selected_total,
        "row_overlap_over_adv": intersection / adv_total,
    }


class SparseRowSGD:
    """SGD whose state and updates exist only for selected output rows."""

    def __init__(
        self,
        entries: Sequence[Tuple[str, nn.Parameter, Tensor]],
        lr: float,
        momentum: float,
        weight_decay: float,
    ):
        self.entries = list(entries)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.momentum_buffers: Dict[str, Tensor] = {}

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for _, parameter, _ in self.entries:
            parameter.grad = None

    @torch.no_grad()
    def step(self) -> None:
        for name, parameter, rows in self.entries:
            if parameter.grad is None:
                continue
            rows_device = rows.to(parameter.device, non_blocking=True)
            gradient = parameter.grad.index_select(0, rows_device)
            selected = parameter.data.index_select(0, rows_device)
            if self.weight_decay:
                gradient = gradient.add(selected, alpha=self.weight_decay)
            if self.momentum:
                buffer = self.momentum_buffers.get(name)
                if buffer is None:
                    buffer = gradient.detach().clone()
                    self.momentum_buffers[name] = buffer
                else:
                    buffer.mul_(self.momentum).add_(gradient)
                update = buffer
            else:
                update = gradient
            selected.add_(update, alpha=-self.lr)
            parameter.data.index_copy_(0, rows_device, selected)

    def state_dict(self) -> Dict[str, object]:
        return {
            "lr": self.lr,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "momentum_buffers": self.momentum_buffers,
        }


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


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    train_dataset = datasets.CIFAR10(
        args.data_dir, train=True, transform=train_transform, download=False
    )
    test_dataset = datasets.CIFAR10(
        args.data_dir, train=False, transform=test_transform, download=False
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    return train_loader, test_loader


def limits(device: torch.device) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    epsilon = (8.0 / 255.0) / std
    alpha = (2.0 / 255.0) / std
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
    model.eval()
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
    model.eval()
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
    iterations: int,
    restarts: int,
    max_batches: int,
) -> Dict[str, float]:
    lower, upper, epsilon, alpha = limits(device)
    model.eval()
    loss_sum = 0.0
    correct = 0
    examples = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        worst_loss = torch.full((labels.numel(),), -torch.inf, device=device)
        worst_logits = None
        for _ in range(restarts):
            delta = pgd_delta(
                model,
                images,
                labels,
                lower,
                upper,
                epsilon,
                alpha,
                iterations,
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
        if max_batches and step >= max_batches:
            break
    return {"loss": loss_sum / examples, "accuracy": correct / examples, "n": examples}


def learning_rate(epoch: int, epochs: int, base_lr: float) -> float:
    if epoch <= epochs - 5:
        return base_lr
    if epoch <= epochs - 2:
        return base_lr * 0.1
    return base_lr * 0.01


def audit_updates(
    model: nn.Module,
    init_state: Mapping[str, Tensor],
    selected_rows: Mapping[str, Tensor],
    threshold: float = 1e-8,
) -> Dict[str, object]:
    selected_changed = 0
    selected_total = 0
    selected_max = 0.0
    unselected_changed = 0
    unselected_total = 0
    unselected_max = 0.0
    other_changed = 0
    other_total = 0
    other_max = 0.0
    for name, parameter in model.named_parameters():
        current = parameter.detach().cpu()
        initial = init_state[name]
        difference = (current - initial).abs()
        if name in selected_rows:
            rows = selected_rows[name]
            row_mask = torch.zeros(current.shape[0], dtype=torch.bool)
            row_mask[rows] = True
            selected_difference = difference[row_mask]
            unselected_difference = difference[~row_mask]
            selected_changed += int((selected_difference > threshold).sum())
            selected_total += selected_difference.numel()
            selected_max = max(selected_max, float(selected_difference.max()))
            unselected_changed += int((unselected_difference > threshold).sum())
            unselected_total += unselected_difference.numel()
            if unselected_difference.numel():
                unselected_max = max(unselected_max, float(unselected_difference.max()))
        else:
            other_changed += int((difference > threshold).sum())
            other_total += difference.numel()
            if difference.numel():
                other_max = max(other_max, float(difference.max()))
    return {
        "threshold": threshold,
        "selected_changed": selected_changed,
        "selected_total": selected_total,
        "selected_max_abs_change": selected_max,
        "unselected_changed": unselected_changed,
        "unselected_total": unselected_total,
        "unselected_max_abs_change": unselected_max,
        "other_changed": other_changed,
        "other_total": other_total,
        "other_max_abs_change": other_max,
        "strict_sparse_update_pass": unselected_changed == 0 and other_changed == 0,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: SparseRowSGD,
    epoch: int,
    args: argparse.Namespace,
    selected_rows: Mapping[str, Tensor],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
            "selected_rows": selected_rows,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    output_dir = Path(args.output_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = JsonlLogger(output_dir / "metrics.jsonl")
    json_dump(output_dir / "args.json", vars(args))

    start_time = time.time()
    init_state = load_initial_state(args.init_checkpoint)
    model = build_model(device)
    incompatibility = model.load_state_dict(init_state, strict=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise RuntimeError(str(incompatibility))

    selected_rows = derive_selection(
        args.selection,
        model,
        init_state,
        args.adv_mask,
        args.clean_mask,
        args.selection_seed,
    )
    adv_rows = rows_from_mask(model, load_mask(args.adv_mask))
    summary = summarize_selection(model, selected_rows)
    manifest = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0),
        "selection": asdict(summary),
        "overlap_with_adv": overlap_summary(selected_rows, adv_rows),
        "selected_rows": {name: rows.tolist() for name, rows in selected_rows.items()},
    }
    json_dump(output_dir / "manifest.json", manifest)

    parameters = dict(model.named_parameters())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    entries: List[Tuple[str, nn.Parameter, Tensor]] = []
    for name, rows in selected_rows.items():
        parameters[name].requires_grad_(True)
        entries.append((name, parameters[name], rows))
    optimizer = SparseRowSGD(
        entries,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    logger.log(
        "start",
        run_name=args.run_name,
        selection=args.selection,
        seed=args.seed,
        selection_summary=asdict(summary),
        overlap_with_adv=manifest["overlap_with_adv"],
    )

    train_loader, test_loader = make_loaders(args)
    clean_initial = evaluate_clean(model, test_loader, device, args.max_eval_batches)
    logger.log("initial_evaluation", clean=clean_initial)
    lower, upper, epsilon, alpha = limits(device)
    epsilon = epsilon * (args.epsilon / 8.0)
    alpha = alpha * (args.alpha / 2.0)
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        lr = learning_rate(epoch, args.epochs, args.lr)
        optimizer.set_lr(lr)
        model.train()
        loss_sum = 0.0
        correct = 0
        examples = 0
        last_grad_norm = 0.0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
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
            model.train()
            optimizer.zero_grad()
            logits = model(images + delta)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            last_grad_norm = clip_selected_grad_norm_(entries, args.grad_clip)
            optimizer.step()
            loss_sum += float(loss.detach()) * labels.numel()
            correct += int((logits.argmax(1) == labels).sum())
            examples += labels.numel()
            if step % args.log_every == 0:
                logger.log(
                    "train_progress",
                    epoch=epoch,
                    step=step,
                    steps=len(train_loader),
                    lr=lr,
                    loss=loss_sum / examples,
                    accuracy=correct / examples,
                    selected_grad_norm=last_grad_norm,
                )
            if args.max_train_batches and step >= args.max_train_batches:
                break

        epoch_record: Dict[str, object] = {
            "epoch": epoch,
            "lr": lr,
            "loss": loss_sum / examples,
            "accuracy": correct / examples,
            "n": examples,
            "seconds": time.time() - epoch_start,
            "selected_grad_norm": last_grad_norm,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
        }
        logger.log("epoch_end", **epoch_record)

        should_evaluate = epoch % args.eval_every == 0 or epoch == args.epochs
        if should_evaluate:
            clean = evaluate_clean(model, test_loader, device, args.max_eval_batches)
            robust = evaluate_pgd(
                model,
                test_loader,
                device,
                args.eval_iters,
                args.eval_restarts,
                args.max_eval_batches,
            )
            audit = audit_updates(model, init_state, selected_rows)
            result = {
                "epoch": epoch,
                "clean": clean,
                "pgd": robust,
                "audit": audit,
                "elapsed_seconds": time.time() - start_time,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
            }
            json_dump(output_dir / f"result_epoch_{epoch:03d}.json", result)
            json_dump(output_dir / "latest_result.json", result)
            logger.log("evaluation", **result)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                output_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                model,
                optimizer,
                epoch,
                args,
                selected_rows,
            )
            logger.log("checkpoint_saved", epoch=epoch)

    final_audit = audit_updates(model, init_state, selected_rows)
    final = {
        "run_name": args.run_name,
        "selection": args.selection,
        "seed": args.seed,
        "selection_summary": asdict(summary),
        "overlap_with_adv": manifest["overlap_with_adv"],
        "audit": final_audit,
        "elapsed_seconds": time.time() - start_time,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
    }
    json_dump(output_dir / "final_summary.json", final)
    logger.log("complete", **final)


if __name__ == "__main__":
    main()
