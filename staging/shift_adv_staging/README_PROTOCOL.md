# Distribution-shift PGD-20 pilot

This is a new isolated evaluation package. It reuses checkpoints and read-only
datasets but does not modify prior experiment directories.

## Attack

- PGD-20, L-infinity epsilon 8/255, step 2/255.
- One random start, seed 42.
- Perturbations are constrained in pixel space and clipped to [0,1] before
  normalization.
- The attack is applied around the already shifted/corrupted image. Thus this
  measures joint distribution shift plus adversarial perturbation, not clean
  in-domain robustness.

## Natural-shift protocol

- CIFAR-10.1 v6: all 2,000 examples.
- CINIC-10 test, ImageNet-origin subset: deterministic class-balanced sample of
  10,000 from the verified 70,000 source images (1,000 per class).
- Models: CIFAR-10 Full-AT, LoRA-AT, and SAFT checkpoints used in E2.

## Corruption protocol

- CIFAR-10-C, CIFAR-100-C, and Tiny-ImageNet-C.
- Standard 15 corruptions, severity 5.
- Deterministic class-balanced 1,000-example sample per corruption.
- Models: Pretrained, Full-AT, LoRA-AT, and SAFT for the corresponding dataset.
- Report the clean-on-corruption and PGD-20 accuracy on exactly the same
  examples, per corruption and averaged over the 15 corruptions.

This pilot was chosen because full 15-corruption by 5-severity PGD-20 on every
image would require roughly 9 million attacked examples. The pilot requires
216,000 attacked examples and can be expanded to all severities only if the
observed differences justify the additional cost.
