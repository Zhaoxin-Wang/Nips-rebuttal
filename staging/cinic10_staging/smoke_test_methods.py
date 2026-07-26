#!/usr/bin/env python3
"""Check wrapper initialization and dense merging before consuming GPU hours."""

from __future__ import annotations

import argparse
import math

import torch

from cinic_common import (
    build_vit,
    configure_method,
    load_dense_checkpoint,
    merged_dense_model,
    target_linears,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = torch.randn(2, 3, 32, 32, device=device)
    results = {}
    for method in ("full", "lora", "saft"):
        model = build_vit(args.source_dir)
        load_dense_checkpoint(model, args.checkpoint, strict=True)
        model.to(device).eval()
        with torch.no_grad():
            reference = model(inputs)
        mask = None
        if method == "saft":
            mask = {
                name: list(range(math.ceil(0.05 * module.out_features)))
                for name, module in target_linears(model).items()
            }
        report = configure_method(model, method, mask=mask)
        with torch.no_grad():
            configured = model(inputs)
        initial_error = float((reference - configured).abs().max())
        dense = merged_dense_model(model, args.source_dir).to(device).eval()
        with torch.no_grad():
            merge_error = float((configured - dense(inputs)).abs().max())
        if initial_error > 1e-5 or merge_error > 2e-4:
            raise RuntimeError(
                f"{method}: initial_error={initial_error}, merge_error={merge_error}"
            )
        results[method] = {
            **report,
            "initial_error": initial_error,
            "merge_error": merge_error,
        }
        del model, dense, reference, configured
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(results)


if __name__ == "__main__":
    main()

