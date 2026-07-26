# NeurIPS #23359 rebuttal experiments

Code-only bundle for the SAFT rebuttal experiments. Model weights, datasets,
logs, and measured results are intentionally excluded.

## Layout

- `main_source/When-Adversarial-Training-Meets-Vision-Transformers-main/`:
  original ViT training source copied from `Jump4090`.
- `staging/cifar_multiseed_staging/`: Full-AT/LoRA/SAFT training-seed and RCP
  drift experiments.
- `staging/cost_benchmark_staging/` and `staging/rcp_cost_staging/`: cost
  measurements.
- `staging/shift_repr_staging/` and `staging/shift_adv_staging/`: distribution
  shift, corruption, representation, and PGD evaluation.
- `staging/cinic10_staging/`: CINIC-10 training and evaluation.
- `staging/rebuttal_remote_staging/`: matched-mask rebuttal controls.

Read [MANIFEST.md](MANIFEST.md) for provenance and exclusions, and
[HANGZHOU_DEPLOYMENT_PLAN.md](HANGZHOU_DEPLOYMENT_PLAN.md) before scheduling
jobs.

## Safety

Do not start a Hangzhou CUDA experiment until `nvidia-smi` succeeds, PyTorch
detects all eight GPUs, and GPU ownership/occupancy is visible. Every
experiment must use a new isolated run directory and preserve its config,
stdout/stderr log, source hash, checkpoint provenance, and result files.
