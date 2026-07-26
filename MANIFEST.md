# NeurIPS #23359 Hangzhou code-only bundle

Prepared on 2026-07-26 for isolated rebuttal experiments.

## Included

- `main_source/When-Adversarial-Training-Meets-Vision-Transformers-main`
  - Source copied read-only from
    `/mnt/data/dzh/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main`
    on `Jump4090`.
- `staging/cifar_multiseed_staging`
- `staging/cost_benchmark_staging`
- `staging/rcp_cost_staging`
- `staging/shift_repr_staging`
- `staging/shift_adv_staging`
- `staging/cinic10_staging`
- `staging/rebuttal_remote_staging`

## Explicitly excluded

- Git metadata and Python caches.
- Datasets and directories named `data` or `dataset`.
- Checkpoints and directories named `checkpoints`.
- Result and log directories.
- Files ending in `.pth`, `.pt`, `.ckpt`, `.safetensors`, or `.bin`.

This package is code only. It cannot reproduce paper results without the exact
dataset roots, clean initialization checkpoint, SAFT mask, and evaluation
configuration.

## Evidence boundary

Numbers already present in manuscript drafts or logs from another machine must
not be presented as results reproduced on Hangzhou. New Hangzhou values are
valid only after a successful run with preserved config, stdout/stderr log,
checkpoint provenance, and result JSON/CSV.
