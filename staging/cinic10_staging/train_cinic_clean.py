#!/usr/bin/env python3
"""Create one shared CINIC-10 clean initialization for all three AT methods."""

from __future__ import annotations

import argparse
import os
import socket
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from cinic_common import (
    append_jsonl,
    build_vit,
    epoch_lr,
    evaluate_clean,
    load_dense_checkpoint,
    make_loader,
    save_dense_checkpoint,
    set_seed,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-every", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    model = build_vit(args.source_dir)
    missing, unexpected = load_dense_checkpoint(model, args.init_checkpoint, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device)

    train_loader = make_loader(
        args.data_dir,
        "train",
        args.batch_size,
        args.workers,
        shuffle=True,
        augment=True,
        seed=args.seed,
    )
    valid_loader = make_loader(
        args.data_dir,
        "valid",
        args.batch_size * 2,
        args.workers,
        shuffle=False,
        augment=False,
        seed=args.seed,
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "train_examples": len(train_loader.dataset),
        "valid_examples": len(valid_loader.dataset),
        "protocol": "CINIC train only; validation split selects common clean initialization",
    }
    write_json(run_dir / "config.json", config)

    best_accuracy = -1.0
    best_epoch = -1
    total_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        correct = 0
        loss_sum = 0.0
        count = 0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            position = epoch - 1 + step / len(train_loader)
            lr = epoch_lr(position, args.epochs, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip
            )
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.numel()
            if step == 1 or step % 100 == 0 or step == len(train_loader):
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"lr={lr:.6g} loss={loss_sum / count:.5f} "
                    f"acc={100.0 * correct / count:.3f} grad_norm={float(gradient_norm):.4f}",
                    flush=True,
                )
        record = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "train_accuracy": 100.0 * correct / count,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - epoch_started,
        }
        if epoch % args.valid_every == 0 or epoch == args.epochs:
            validation = evaluate_clean(model, valid_loader, device)
            record["validation"] = validation
            print(f"validation epoch={epoch}: {validation}", flush=True)
            if validation["accuracy"] > best_accuracy:
                best_accuracy = validation["accuracy"]
                best_epoch = epoch
                save_dense_checkpoint(
                    run_dir / "best_clean.pth",
                    model,
                    {
                        "epoch": epoch,
                        "validation": validation,
                        "source": "measured CINIC-10 clean training",
                    },
                )
        append_jsonl(metrics_path, record)
        save_dense_checkpoint(
            run_dir / "last_clean.pth",
            model,
            {"epoch": epoch, "source": "measured CINIC-10 clean training"},
        )

    summary = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "total_seconds": time.perf_counter() - total_started,
        "best_checkpoint": str(run_dir / "best_clean.pth"),
    }
    write_json(run_dir / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

