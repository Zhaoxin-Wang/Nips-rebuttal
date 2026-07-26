# Hangzhou deployment plan

## Mandatory readiness gate

Do not start a CUDA job until all of the following hold:

1. `nvidia-smi` succeeds.
2. The selected Python environment reports
   `torch.cuda.is_available() == True` and `torch.cuda.device_count() == 8`.
3. GPU process ownership and memory use are visible and the assigned GPUs are
   confirmed free.
4. All runs use a new root:
   `/mnt/disk1/xuanhui/neurips_23359_rebuttal_20260726`.
5. The exact CIFAR-10 root, natural initialization checkpoint, original RCP
   mask, and PGD-20 calibration set are resolved and hashed.

At the 2026-07-26 audit, the readiness gate failed because the loaded NVIDIA
kernel module was 580.159.03 while the installed userspace/NVML library was
580.173.02. All inspected PyTorch environments reported zero CUDA devices.

## Priority order

### P0: reviewer-decisive missing controls

1. True clean-loss-gradient top-5% mask:
   - identity overlap with the adversarial RCP mask;
   - matched-budget 40-epoch PGD-10 training;
   - full CIFAR-10 clean and PGD-20 evaluation.
2. RCP drift:
   - Full-AT seed-42 trajectory at epochs 0/10/20/30/40;
   - SAFT seed-42 trajectory as a supplementary diagnostic;
   - overlap with both the original mask and controlled epoch-0
     recalibration.
3. Main-table training-seed replication:
   - Full-AT, LoRA-AT, and SAFT;
   - seeds 42, 113, and 456;
   - identical 40-epoch schedule and full 10,000-image clean/PGD-20
     evaluation;
   - report arithmetic mean and sample standard deviation.

### P1: efficiency claims still missing from the current evidence

4. Short-step AdamW benchmark for Full-AT, LoRA-AT, and SAFT, preserving peak
   allocated/reserved memory, per-step wall time, optimizer-state bytes, and
   updated-coordinate counts.
5. Larger-backbone capacity/OOM sweep only if an exact supported backbone and
   initialization are available. Do not claim larger-model feasibility from
   ViT-B measurements alone.

### P2: optional breadth

6. E8 linear probes only after exact `ckpt_S1` and `ckpt_S2` paths are
   supplied; never infer them from similar filenames.
7. Non-Transformer generalization, preferably ResNet-18/CIFAR-10, after the
   reviewer-decisive P0 controls.

Do not repeat completed CIFAR-C clean mCA, natural-shift evaluation, CKA,
baseline linear probes, attack-seed evaluation, or the CINIC-10 training
already running on Jump4090. DoRA accuracy and AutoAttack were canceled by the
author.

## Initial eight-GPU queue

After a smoke test on one GPU, use isolated one-process-per-GPU queues:

| GPU | Initial job | Follow-up |
|---:|---|---|
| 0 | Full-AT seed 42 | Full trajectory RCP drift |
| 1 | Full-AT seed 113 | Full-AT seed 456 |
| 2 | LoRA-AT seed 42 | LoRA-AT seed 456 |
| 3 | LoRA-AT seed 113 | AdamW short-step benchmark |
| 4 | SAFT seed 42 | SAFT trajectory RCP drift |
| 5 | SAFT seed 113 | SAFT seed 456 |
| 6 | clean-loss-gradient calibration | clean-gradient matched-mask training |
| 7 | dependency and one-batch smoke tests | first queued P0 job that becomes ready |

The queue must be adjusted if any GPU is occupied by another user. Every
launcher must record PID, GPU, hostname, git/source hash, arguments, start/end
time, and exit status, and must resume only from its own isolated directory.
