#!/usr/bin/env python3
"""Faithful ViT-B/4 CIFAR-10 Full/LoRA/SAFT multi-seed training."""

from __future__ import annotations

import argparse
import os
import socket
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import cinic_common as core


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2471, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
core.CINIC_MEAN = CIFAR_MEAN
core.CINIC_STD = CIFAR_STD


def make_cifar_loader(
    data_dir: str,
    train: bool,
    batch_size: int,
    workers: int,
    seed: int,
) -> DataLoader:
    operations = [transforms.Resize((32, 32))]
    if train:
        operations.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    dataset = datasets.CIFAR10(
        data_dir,
        train=train,
        transform=transforms.Compose(operations),
        download=False,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=False,
        generator=generator,
    )


def save_wrapped_checkpoint(
    path: Path,
    model: torch.nn.Module,
    epoch: int,
    config: dict,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "epoch": epoch,
            "config": config,
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("full", "lora", "saft"), required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--mask")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.method == "saft" and not args.mask:
        parser.error("--mask is required for SAFT")

    core.set_seed(args.seed)
    device = torch.device("cuda")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    model = core.build_vit(args.source_dir)
    missing, unexpected = core.load_dense_checkpoint(
        model, args.init_checkpoint, strict=True
    )
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device).eval()

    test_loader = make_cifar_loader(
        args.data_dir,
        train=False,
        batch_size=args.eval_batch_size,
        workers=args.workers,
        seed=args.seed,
    )
    equivalence_inputs, _ = next(iter(test_loader))
    equivalence_inputs = equivalence_inputs[:32].to(device)
    with torch.no_grad():
        reference_logits = model(equivalence_inputs)

    mask = (
        torch.load(args.mask, map_location="cpu", weights_only=False)
        if args.mask
        else None
    )
    method_report = core.configure_method(
        model,
        args.method,
        mask=mask,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    model.eval()
    with torch.no_grad():
        configured_logits = model(equivalence_inputs)
    initial_error = float((reference_logits - configured_logits).abs().max())
    if initial_error > 1e-5:
        raise RuntimeError(f"Initial equivalence failed: {initial_error}")
    del reference_logits, configured_logits, equivalence_inputs

    train_loader = make_cifar_loader(
        args.data_dir,
        train=True,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(
        trainable,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    config = {
        **vars(args),
        **method_report,
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "initial_equivalence_max_abs_error": initial_error,
        "train_examples": len(train_loader.dataset),
        "test_examples": len(test_loader.dataset),
        "training_attack": "PGD-10 Linf eps=8/255 alpha=2/255 random-start",
        "training_attack_normalization": (
            "ImageNet constants for SAFT, matching the historical main-table script"
            if args.method == "saft"
            else "CIFAR-10 constants"
        ),
        "final_attack": "PGD-20 Linf eps=8/255 alpha=2/255 one restart",
        "autoattack": "not run",
    }
    core.write_json(run_dir / "config.json", config)

    torch.cuda.reset_peak_memory_stats()
    training_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        count = 0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            position = epoch - 1 + step / len(train_loader)
            lr = core.epoch_lr(position, args.epochs, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            model.eval()
            if args.method == "saft":
                core.CINIC_MEAN = IMAGENET_MEAN
                core.CINIC_STD = IMAGENET_STD
            delta = core.pgd_delta(
                model,
                inputs,
                labels,
                steps=args.attack_steps,
                epsilon=8.0 / 255.0,
                alpha=2.0 / 255.0,
                random_start=True,
            )
            core.CINIC_MEAN = CIFAR_MEAN
            core.CINIC_STD = CIFAR_STD
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs + delta)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.numel()
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(
                    f"method={args.method} seed={args.seed} epoch={epoch}/{args.epochs} "
                    f"step={step}/{len(train_loader)} lr={lr:.6g} "
                    f"loss={loss_sum / count:.5f} "
                    f"adv_acc={100.0 * correct / count:.3f} "
                    f"grad_norm={float(gradient_norm):.4f}",
                    flush=True,
                )
        core.append_jsonl(
            metrics_path,
            {
                "event": "epoch",
                "method": args.method,
                "seed": args.seed,
                "epoch": epoch,
                "train_loss": loss_sum / count,
                "train_adversarial_accuracy": 100.0 * correct / count,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - epoch_started,
            },
        )
        if epoch in (10, 20, 30, 40):
            save_wrapped_checkpoint(
                run_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                model,
                epoch,
                config,
            )

    training_seconds = time.perf_counter() - training_started
    training_peak = torch.cuda.max_memory_allocated()
    model.eval()
    dense = core.merged_dense_model(model, args.source_dir).to(device).eval()
    merge_inputs, _ = next(iter(test_loader))
    merge_inputs = merge_inputs[:16].to(device)
    with torch.no_grad():
        merge_error = float((model(merge_inputs) - dense(merge_inputs)).abs().max())
    if merge_error > 2e-4:
        raise RuntimeError(f"Dense merge verification failed: {merge_error}")
    core.save_dense_checkpoint(
        run_dir / "merged_model_final.pth",
        dense,
        {
            "method": args.method,
            "seed": args.seed,
            "epoch": args.epochs,
            "merge_max_abs_error": merge_error,
            "source": "new log-backed CIFAR-10 multi-seed run",
        },
    )
    del model
    torch.cuda.empty_cache()

    clean = core.evaluate_clean(dense, test_loader, device)
    print(f"final clean: {clean}", flush=True)
    pgd20 = core.evaluate_pgd(dense, test_loader, device, steps=20)
    print(f"final PGD-20: {pgd20}", flush=True)
    summary = {
        "status": "complete",
        "method": args.method,
        "seed": args.seed,
        "clean": clean,
        "pgd20": pgd20,
        "training_seconds": training_seconds,
        "training_peak_memory_bytes": training_peak,
        "initial_equivalence_max_abs_error": initial_error,
        "merge_max_abs_error": merge_error,
        **method_report,
    }
    core.write_json(run_dir / "final_metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
