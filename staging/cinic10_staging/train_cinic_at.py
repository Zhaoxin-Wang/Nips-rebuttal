#!/usr/bin/env python3
"""Train Full-AT, LoRA-AT, or SAFT on CINIC-10 under one fixed protocol."""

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
    configure_method,
    epoch_lr,
    evaluate_clean,
    evaluate_pgd,
    load_dense_checkpoint,
    make_loader,
    merged_dense_model,
    pgd_delta,
    save_dense_checkpoint,
    set_seed,
    write_json,
)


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()

    if args.method == "saft" and not args.mask:
        parser.error("--mask is required for SAFT")

    set_seed(args.seed)
    device = torch.device("cuda")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    model = build_vit(args.source_dir)
    missing, unexpected = load_dense_checkpoint(model, args.init_checkpoint, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device).eval()

    equivalence_loader = make_loader(
        args.data_dir,
        "valid",
        min(args.eval_batch_size, 32),
        min(args.workers, 4),
        shuffle=False,
        augment=False,
        seed=args.seed,
    )
    first_inputs, _ = next(iter(equivalence_loader))
    first_inputs = first_inputs.to(device)
    with torch.no_grad():
        reference_logits = model(first_inputs)

    mask = None
    if args.mask:
        mask = torch.load(args.mask, map_location="cpu", weights_only=False)
    method_report = configure_method(
        model,
        args.method,
        mask=mask,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    model.eval()
    with torch.no_grad():
        configured_logits = model(first_inputs)
    initial_max_abs_error = float((reference_logits - configured_logits).abs().max())
    if initial_max_abs_error > 1e-5:
        raise RuntimeError(
            f"{args.method} changed initial predictions: max error={initial_max_abs_error}"
        )
    del reference_logits, configured_logits, first_inputs, equivalence_loader

    train_loader = make_loader(
        args.data_dir,
        "train",
        args.batch_size,
        args.workers,
        shuffle=True,
        augment=True,
        seed=args.seed,
    )
    test_loader = make_loader(
        args.data_dir,
        "test",
        args.eval_batch_size,
        args.workers,
        shuffle=False,
        augment=False,
        seed=args.seed,
    )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.SGD(
        trainable_parameters,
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
        "initial_equivalence_max_abs_error": initial_max_abs_error,
        "train_examples": len(train_loader.dataset),
        "test_examples": len(test_loader.dataset),
        "attack": {
            "training": "PGD-10",
            "norm": "Linf",
            "epsilon": "8/255",
            "alpha": "2/255",
            "random_start": True,
        },
        "schedule": "lr until epoch 35, 0.1x for epochs 36-38, 0.01x for epochs 39-40",
    }
    write_json(run_dir / "config.json", config)

    torch.cuda.reset_peak_memory_stats()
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
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs + delta)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, args.grad_clip
            )
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.numel()
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(
                    f"method={args.method} epoch={epoch}/{args.epochs} "
                    f"step={step}/{len(train_loader)} lr={lr:.6g} "
                    f"loss={loss_sum / count:.5f} acc={100.0 * correct / count:.3f} "
                    f"grad_norm={float(gradient_norm):.4f}",
                    flush=True,
                )
        epoch_record = {
            "event": "epoch",
            "method": args.method,
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "train_adversarial_accuracy": 100.0 * correct / count,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - epoch_started,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        append_jsonl(metrics_path, epoch_record)
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            checkpoint = run_dir / f"wrapped_epoch_{epoch:03d}.pth"
            temporary = checkpoint.with_suffix(".pth.tmp")
            torch.save(
                {
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                },
                temporary,
            )
            temporary.replace(checkpoint)

    training_seconds = time.perf_counter() - total_started
    training_peak_memory_bytes = torch.cuda.max_memory_allocated()
    model.eval()
    dense = merged_dense_model(model, args.source_dir).to(device).eval()
    merge_inputs, _ = next(iter(test_loader))
    merge_inputs = merge_inputs[:16].to(device)
    with torch.no_grad():
        merge_max_abs_error = float(
            (model(merge_inputs) - dense(merge_inputs)).abs().max()
        )
    if merge_max_abs_error > 2e-4:
        raise RuntimeError(f"Dense merge verification failed: {merge_max_abs_error}")
    save_dense_checkpoint(
        run_dir / "merged_model_final.pth",
        dense,
        {
            "method": args.method,
            "epoch": args.epochs,
            "merge_max_abs_error": merge_max_abs_error,
            "source": "measured CINIC-10 adversarial training",
        },
    )
    del model
    torch.cuda.empty_cache()

    clean = evaluate_clean(dense, test_loader, device)
    print(f"final clean: {clean}", flush=True)
    pgd20 = evaluate_pgd(dense, test_loader, device, steps=20)
    print(f"final PGD-20: {pgd20}", flush=True)
    summary = {
        "status": "complete",
        "method": args.method,
        "clean": clean,
        "pgd20": pgd20,
        "training_seconds": training_seconds,
        "training_peak_memory_bytes": training_peak_memory_bytes,
        "initial_equivalence_max_abs_error": initial_max_abs_error,
        "merge_max_abs_error": merge_max_abs_error,
        **method_report,
    }
    write_json(run_dir / "final_metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
