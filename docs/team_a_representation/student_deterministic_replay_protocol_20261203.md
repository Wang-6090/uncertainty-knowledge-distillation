# Deterministic student replay control (2026-12-03)

## Motivation

The two CE-only replays in the 2026-12-02 loader audit had identical
initialization, sample order, and first augmented batch, but diverged during
training. That run used CUDA with PyTorch deterministic algorithms and cuDNN
deterministic mode disabled. This follow-up changes only kernel determinism
settings to test whether that control closes the replay gap.

## Registered procedure

- Reuse the same seed-2189 semantic-hard split, source recipe, known-only
  ResNet-18 CE objective (`alpha_kd=0`), four epochs, initialization seed,
  dedicated loader generator, optimizer, augmentations, and checkpoint rule.
- Run exactly two fresh fits in new, non-overwriting output directories.
- Enable `torch.use_deterministic_algorithms(True)`, cuDNN deterministic mode,
  disable cuDNN benchmarking and TF32; set `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  before Python starts. Unsupported nondeterministic operations should fail
  loudly rather than be silently accepted.
- Compare epoch known-validation accuracy and train CE/KD diagnostics at
  absolute tolerance `1e-6`, and require exact equality of saved checkpoint
  tensors. The train-KD value is an unweighted diagnostic only; KD is off.
- Do not construct or evaluate unknown/test data. Do not scan seeds, budgets,
  or objectives if this control fails. A pass would show that deterministic
  settings are sufficient for replay on this device/config, not that CUDA
  nondeterminism was the sole cause of the previous divergence.

Runner: `scripts/run_student_loader_replay.py` with
`--deterministic-kernels` and tag
`team_a_student_deterministic_replay_20261203`. The source/split/teacher hashes,
output paths, and isolation flags are validated by the runner and recorded in
its protocol JSON before either fit begins. First execute a dry run with the
same `CUBLAS_WORKSPACE_CONFIG` environment; only proceed if it matches this
registration.

## Result

Pending execution.
