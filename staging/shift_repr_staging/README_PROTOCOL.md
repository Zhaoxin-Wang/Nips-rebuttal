# Shift and representation supplemental experiments

This directory implements rebuttal experiments E1, E2, E4, E5, and E8 in a
new run root. Existing checkpoints are read-only inputs.

## Scientific protocol

- Every result records the checkpoint path, file size, modification time, data
  protocol, sample count, and exact hyperparameters.
- CIFAR-10 checkpoint loading is rejected if the re-evaluated clean accuracy
  differs from the known main-table value by more than 0.10 percentage points.
- LoRA checkpoints are merged into a dense model with `alpha / rank`; the
  current main-table checkpoint uses `alpha=1`, `rank=32`.
- E1 reports mean corruption accuracy (mCA), not normalized mCE. The primary
  value averages the standard 15 test corruptions and all five severities.
  The four validation corruptions are retained separately when present.
- E2 reports both absolute accuracy, absolute drop in percentage points, and
  relative clean degradation. The CINIC-10 subset must contain exactly 70,000
  ImageNet-origin test images, identified from the official filename scheme.
- E4 uses the CLS-token output after each of the 12 transformer blocks and
  linear CKA on the same ordered CIFAR-10 test examples.
- E5/E8 freeze every backbone, cache deterministic CIFAR-100 features, and use
  the identical linear-head optimizer, learning rate, epoch count, seed, and
  data order for all checkpoints.

## Dataset provenance and integrity

- CIFAR-10-C: official Zenodo record `2535967`, archive MD5
  `56bf5dcef84df0e2308c6dcbcbbd8499`.
- CIFAR-100-C: official Zenodo record `3555552`, archive MD5
  `11f0ed0f1191edbf9fa23466ae6021d3`.
- Tiny-ImageNet-C: official Zenodo record `2536630`, archive MD5
  `f9c9a9dbdc11469f0b850190f7ad8be1`.
- CIFAR-10.1 v6: official `modestyachts/CIFAR-10.1` files, SHA-256
  `2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6`
  for images and
  `ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448`
  for labels.
- CINIC-10: official test split; the ImageNet-origin subset is selected by the
  published filename convention and asserted to contain exactly 70,000 images.

## Execution priority

1. E2 natural shifts.
2. E4 CKA.
3. E5 four-backbone linear probe.
4. E8 S1/S2 probes if both checkpoint paths are resolved.
5. E1 corruption evaluation as each official dataset finishes downloading.

All outputs are written below the new remote root
`/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001`.
