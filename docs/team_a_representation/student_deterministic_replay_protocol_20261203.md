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

Both fresh four-epoch known-only CE fits completed without unsupported
nondeterministic-op errors. The registered replay gate **passed**:

- Per-epoch known-validation accuracy, train CE, and the unweighted train-KD
  diagnostic matched exactly (all differences `0.0`; KD remained disabled in
  the objective).
- Every saved student checkpoint tensor was exactly equal; maximum absolute
  difference was `0.0`.
- Both runs selected epoch 4 at known-validation accuracy `72.70%`.
- No teacher was fitted and no unknown/test data was constructed or iterated.

This demonstrates end-to-end replay for this device/config when deterministic
kernel settings are enabled. Compared with the prior same-config loader-only
replay, it supports deterministic kernel controls as sufficient to eliminate
the observed divergence in this specific experiment; it does not isolate a
single CUDA op as the sole root cause, and it does not retroactively make the
old 15-epoch budget result interpretable. Before a fresh budget comparison,
keep deterministic replay enabled and register its own split/continuation
protocol.

Machine report (git-ignored):
`analysis/team_a_student_deterministic_replay_20261203_s2189.json`. Both run
histories and checkpoints are retained under
`runs/team_a_student_deterministic_replay_20261203_s2189_replay_{a,b}`.
