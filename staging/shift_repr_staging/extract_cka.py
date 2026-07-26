#!/usr/bin/env python3
"""E4: layer-wise linear CKA for four CIFAR-10 ViT-B backbones."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import common


def make_loader(
    data_root: str,
    image_size: int,
    mean,
    std,
    batch_size: int,
    workers: int,
) -> DataLoader:
    dataset = datasets.CIFAR10(
        data_root,
        train=False,
        download=False,
        transform=transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=common.worker_init_fn,
    )


@torch.inference_mode()
def cache_features(
    source_dir: str,
    spec: common.ModelSpec,
    loader: DataLoader,
    output_dir: Path,
    device: torch.device,
    clean_tolerance_pp: float,
    checkpoint_sha256: bool,
) -> tuple[Path, dict]:
    feature_path = output_dir / f"{spec.name}_block_cls.float32.npy"
    metadata_path = output_dir / f"{spec.name}_block_cls.json"
    if feature_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") == "complete":
            features = np.load(feature_path, mmap_mode="r")
            expected_shape = (len(loader.dataset), 12, 768)
            if features.shape == expected_shape and features.dtype == np.float32:
                print(f"reusing complete feature cache: {feature_path}", flush=True)
                return feature_path, metadata

    model = common.build_loaded_model(source_dir, spec).to(device).eval()
    count = len(loader.dataset)
    temporary = feature_path.with_suffix(".tmp.npy")
    features = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(count, 12, 768),
    )
    correct = 0
    offset = 0
    started = time.monotonic()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        final_features, blocks = common.forward_block_cls(model, images)
        logits = model.fc(final_features)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        batch = labels.numel()
        stacked = torch.stack(blocks, dim=1)
        features[offset : offset + batch] = stacked.detach().cpu().numpy().astype(
            np.float32
        )
        offset += batch
        if offset % 2048 < batch:
            features.flush()
            print(f"model={spec.name} cached={offset}/{count}", flush=True)
    if offset != count:
        raise RuntimeError(f"Feature cache incomplete: {offset}/{count}")
    features.flush()
    clean_accuracy = 100.0 * correct / count
    common.validate_expected_clean(spec, clean_accuracy, clean_tolerance_pp)
    metadata = {
        "status": "complete",
        "model": spec.name,
        "label": spec.label,
        "checkpoint": common.checkpoint_provenance(
            spec.checkpoint, include_sha256=checkpoint_sha256
        ),
        "shape": [count, 12, 768],
        "dtype": "float32",
        "feature": "CLS token immediately after each transformer block",
        "clean_accuracy": clean_accuracy,
        "correct": correct,
        "examples": count,
        "seconds": time.monotonic() - started,
    }
    common.atomic_json(metadata_path, metadata)
    temporary.replace(feature_path)
    del features
    del model
    torch.cuda.empty_cache()
    return feature_path, metadata


@torch.inference_mode()
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross = x.T @ y
    x_self = x.T @ x
    y_self = y.T @ y
    numerator = cross.square().sum()
    denominator = torch.sqrt(x_self.square().sum() * y_self.square().sum())
    if float(denominator) == 0.0:
        raise RuntimeError("Degenerate representation encountered in CKA")
    return float((numerator / denominator).item())


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["model_a", "model_b", "layer", "cka"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_plot(rows: list[dict], labels: dict[str, str], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    import matplotlib.pyplot as plt

    # Figure contract: a single-column quantitative trend showing how strongly
    # each adapted backbone retains the pretrained representation by depth.
    fig, axis = plt.subplots(figsize=(3.5, 2.6))
    styles = {
        "full": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
        "lora": {"color": "#D55E00", "marker": "s", "linestyle": "--"},
        "saft": {"color": "#009E73", "marker": "^", "linestyle": "-."},
    }
    pairs = sorted({(row["model_a"], row["model_b"]) for row in rows})
    for first, second in pairs:
        if first != "pretrained" and second != "pretrained":
            continue
        selected = [
            row
            for row in rows
            if row["model_a"] == first and row["model_b"] == second
        ]
        selected.sort(key=lambda row: int(row["layer"]))
        other = second if first == "pretrained" else first
        values = [float(row["cka"]) for row in selected]
        axis.plot(
            [int(row["layer"]) for row in selected],
            values,
            linewidth=1.5,
            markersize=3.0,
            markeredgewidth=0.0,
            label=f"{labels[other]} (mean {np.mean(values):.3f})",
            **styles[other],
        )
    axis.set_xlabel("Transformer block")
    axis.set_ylabel("Linear CKA to pretrained")
    axis.set_xticks(range(1, 13))
    axis.set_ylim(0.0, 1.02)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
    axis.legend(
        loc="upper right",
        fontsize=6,
        handlelength=2.2,
        borderaxespad=0.3,
    )
    fig.tight_layout(pad=0.5)
    stem = output_dir / "cka_pretrained_reference"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cifar-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model-names",
        nargs="+",
        default=["pretrained", "full", "lora", "saft"],
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-tolerance-pp", type=float, default=0.10)
    parser.add_argument("--checkpoint-sha256", action="store_true")
    args = parser.parse_args()

    common.set_seed(args.seed)
    source_dir, all_specs, manifest_payload = common.load_manifest(args.manifest)
    by_name = {spec.name: spec for spec in all_specs}
    specs = [by_name[name] for name in args.model_names]
    protocol = common.require_shared_input_protocol(specs)
    if protocol.dataset != "cifar10":
        raise ValueError("E4 is defined on CIFAR-10 test inputs")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = make_loader(
        args.cifar_root,
        protocol.image_size,
        protocol.mean,
        protocol.std,
        args.batch_size,
        args.workers,
    )
    device = torch.device("cuda")
    caches: dict[str, Path] = {}
    metadata: dict[str, dict] = {}
    for spec in specs:
        path, item = cache_features(
            source_dir,
            spec,
            loader,
            output_dir,
            device,
            args.clean_tolerance_pp,
            args.checkpoint_sha256,
        )
        caches[spec.name] = path
        metadata[spec.name] = item

    arrays = {
        name: np.load(path, mmap_mode="r") for name, path in caches.items()
    }
    pairs = list(itertools.combinations(args.model_names, 2))
    rows: list[dict] = []
    started = time.monotonic()
    for layer_index in range(12):
        layer_tensors = {
            name: torch.from_numpy(
                np.asarray(arrays[name][:, layer_index, :], dtype=np.float32)
            ).to(device)
            for name in args.model_names
        }
        for first, second in pairs:
            score = linear_cka(layer_tensors[first], layer_tensors[second])
            rows.append(
                {
                    "model_a": first,
                    "model_b": second,
                    "layer": layer_index + 1,
                    "cka": f"{score:.9f}",
                }
            )
            print(
                f"layer={layer_index + 1} pair={first}:{second} cka={score:.6f}",
                flush=True,
            )
        del layer_tensors
        torch.cuda.empty_cache()
        write_csv(output_dir / "cka_layerwise.csv", rows)

    summary: dict[str, dict] = {}
    for first, second in pairs:
        values = [
            float(row["cka"])
            for row in rows
            if row["model_a"] == first and row["model_b"] == second
        ]
        summary[f"{first}__{second}"] = {
            "model_a": first,
            "model_b": second,
            "mean_cka": float(np.mean(values)),
            "min_cka": float(np.min(values)),
            "max_cka": float(np.max(values)),
            "layers": values,
        }
    payload = {
        "status": "complete",
        "experiment": "E4_layerwise_CKA",
        "definition": (
            "linear CKA of CLS-token representations immediately after each "
            "of 12 transformer blocks, on ordered CIFAR-10 test examples"
        ),
        "manifest": manifest_payload,
        "feature_metadata": metadata,
        "pair_summaries": summary,
        "seconds_for_cka": time.monotonic() - started,
    }
    common.atomic_json(output_dir / "cka_summary.json", payload)
    write_csv(output_dir / "cka_layerwise.csv", rows)
    make_plot(
        rows,
        {spec.name: spec.label for spec in specs},
        output_dir,
    )

    lines = [
        "# E4 layer-wise CKA",
        "",
        "| Pair | Mean CKA over 12 blocks | Min | Max |",
        "|---|---:|---:|---:|",
    ]
    labels = {spec.name: spec.label for spec in specs}
    for item in summary.values():
        lines.append(
            f"| {labels[item['model_a']]} vs {labels[item['model_b']]} | "
            f"{item['mean_cka']:.4f} | {item['min_cka']:.4f} | "
            f"{item['max_cka']:.4f} |"
        )
    (output_dir / "cka_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
