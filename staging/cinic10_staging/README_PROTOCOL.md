# CINIC-10 Full-AT / LoRA-AT / SAFT experiment

This directory is a new, isolated experiment package. It does not modify any
historical checkpoints or result files.

## Fixed comparison

- Dataset: official CINIC-10, 270,000 32x32 images.
- Splits: train=90,000 for all optimization; valid=90,000 only for selecting the
  shared clean initialization; test=90,000 only for final reporting.
- Model: the paper's ViT-B/4 implementation (12 layers, width 768, MLP 3072).
- Shared AT initialization: a CINIC clean checkpoint selected on `valid`.
- Methods: Full-AT, LoRA-AT (rank 32, scaling 1/32), SAFT (per-layer top 5%).
- AT schedule: 40 epochs, SGD, batch 128, LR 0.04, momentum 0.9, weight decay
  1e-4, gradient clipping 1.0.
- Training adversary: PGD-10, Linf 8/255, step 2/255, random start.
- Final metrics: clean and PGD-20 (one restart), both on the complete
  90,000-image test split. AutoAttack was explicitly cancelled to avoid the
  disproportionate cost of attacking all 90,000 test images.

SAFT's mask is recomputed on CINIC-10. For each of the 60 q/k/v and MLP linear
layers, it ranks the mean absolute output gradient on adversarial CINIC training
examples and selects `ceil(0.05 * output_width)` rows. The resulting additive
parameterization is checked to be exactly prediction-equivalent before training,
and it is merged back to a dense checkpoint for method-independent evaluation.

Every reported number must come from `final_metrics.json` or
`*_autoattack.json`; no placeholder or historical CIFAR-10 number belongs in
the CINIC table.
