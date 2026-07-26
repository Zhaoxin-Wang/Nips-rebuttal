# ViT-B/4 CIFAR-10 RCP drift and multi-seed experiment

This isolated experiment does not overwrite historical paper artifacts.

## Multi-seed comparison

- Methods: Full-AT, LoRA-AT, and the main-table SAFT parameterization.
- Seeds: 42, 113, and 456.
- Shared initialization: the exact historical clean checkpoint (SHA-256
  `2de0aba17c2bfa6f7d2ec51a49e7e4f2258d825d6423ba6f5c5dfde6bd1f88ef`).
- Training: 40 epochs, SGD, LR 0.04, momentum 0.9, weight decay 1e-4,
  batch 128, gradient clip 1.0.
- Adversarial training: PGD-10, Linf 8/255, step 2/255, random start.
- Reporting: full 10,000-image CIFAR-10 test set, Clean and PGD-20 only.
- Aggregation: arithmetic mean and sample standard deviation (`ddof=1`).

Every one of the nine entries is trained and evaluated by the same new script.
The earlier strict-sparse diagnostic runs are excluded because they are not the
main-table SAFT implementation.

For reproducibility of the reported main-table implementation, the script also
records and preserves its method-specific normalization detail: Full-AT and
LoRA-AT form training perturbations with CIFAR-10 constants, whereas the
historical SAFT training script uses ImageNet constants. Final Clean/PGD-20
evaluation uses CIFAR-10 constants for every method. This is explicit in every
run config rather than silently hidden.

## RCP drift

The primary trajectory is seed-42 Full-AT; the seed-42 SAFT trajectory is
reported as a supplementary diagnostic. At epochs 0, 10, 20, 30, and 40, the
same complete pre-generated PGD-20 adversarial CIFAR-10 training set and the
same calibration seed are used to accumulate mean absolute output gradients
over all 60 q/k/v and MLP target linears. Per-layer top-5% masks are compared
with:

1. the original paper mask file; and
2. the mask recomputed at epoch 0 under this controlled calibration.

Both retention (`intersection / reference_size`) and Jaccard overlap are
reported. The epoch-0 replication overlap must be shown alongside later drift
to separate true training drift from calibration stochasticity.
