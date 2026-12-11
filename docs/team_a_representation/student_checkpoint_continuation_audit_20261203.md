# Student checkpoint-continuation feasibility audit (2026-12-03)

## Motivation

The deterministic replay control passed for two fresh four-epoch CE-only fits
on the registered seed-2189 known-only configuration. The earlier 15-epoch
budget screen remains uninterpretable as an extension of its four-epoch
baseline because their first-four-epoch histories did not match. Before
registering another budget experiment, inspect whether the current training
artifacts support a genuine continuation from an epoch checkpoint. Repeating
the prior fresh-fit budget screen would not answer that question.

## Read-only implementation audit

`train.py::fit_student` creates an `AdamW` optimizer locally, then iterates
from epoch zero to `args.epochs`. With `--save-epoch-checkpoints`, it writes
`student_epoch_N.pt` after each epoch. Those files contain the evaluated
student model state, class lists, epoch number, and optional auxiliary-head
state. The final `student.pt` contains the selected best model and derived
prototype/Gaussian statistics. The training history and config are written
separately.

The epoch and final checkpoints do **not** serialize the optimizer state,
DataLoader generator state, sampler position, or Python/NumPy/CPU/CUDA RNG
states. The standard student path has no persisted learning-rate scheduler;
epoch-indexed auxiliary-loss schedules are recomputed from the loop index.
`fit_student` also has no resume input or start-epoch path; it constructs a
new optimizer and begins the loop at epoch zero. The epoch checkpoint stores
the evaluation model (which is the EMA model instead of the online training
model when student EMA is enabled), not a complete training snapshot. For the
registered CE/KD budget recipe EMA is disabled, but the optimizer, loader
generator and stochastic-operation RNG state are still absent. Consequently,
loading `student_epoch_4.pt` as an initialization for another `fit_student`
call would be fine-tuning with a reset optimizer and data stream, not a faithful
continuation of the same 15-epoch trajectory.

The deterministic replay runner does establish repeatability for the fixed
device/config when deterministic kernels and the dedicated loader generator
are enabled. That result does not add missing optimizer/RNG state to existing
checkpoints and does not retroactively validate the earlier 15-epoch run.

## Decision and next-step boundary

- Do not label model-only epoch-4 initialization as checkpoint continuation.
- Do not rerun the old budget screen or scan epoch count, learning rate, KD
  weight, or temperature; its preregistered stop decision remains in force.
- A genuine continuation study would first need a separately reviewed,
  tested resume format that captures the online model, optimizer, loader
  generator/sampler state and relevant RNG state (plus EMA and auxiliary
  training state when those options are enabled), and resumes at the correct
  epoch with epoch-indexed schedules intact. Validate it first with a
  resume-vs-uninterrupted equivalence test under deterministic settings. That
  infrastructure change is not necessary for a matched fixed-horizon CE-vs-KD
  comparison, but such a comparison would answer a different question and must
  be registered as such rather than called a budget-extension result.
- No training, new split generation, unknown/test construction, or method
  tuning was performed during this feasibility audit.

## Evidence reviewed

- `docs/team_a_representation/student_budget_extension_protocol_20261202.md`
- `docs/team_a_representation/student_loader_replay_protocol_20261202.md`
- `docs/team_a_representation/student_deterministic_replay_protocol_20261203.md`
- `scripts/run_student_loader_replay.py`
- `scripts/run_student_budget_extension.py`
- `train.py::fit_student` and `--save-epoch-checkpoints`
