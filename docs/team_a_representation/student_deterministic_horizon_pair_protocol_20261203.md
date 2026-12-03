# Deterministic fixed-horizon student CE/KD comparison (2026-12-03)

## Question and motivation

The 2026-12-02 15-epoch CE/KD screen did not reproduce its original four-epoch
histories and therefore cannot attribute its outcome to the longer horizon.
The 2026-12-03 deterministic replay control subsequently showed exact
four-epoch CE replay on the same seed-2189 known-only recipe when deterministic
CUDA kernels and a dedicated student-loader generator are enabled. Rather than
repeat the failed screen against its non-deterministic references, this
protocol asks a narrower, separately registered question: under deterministic
settings and a fixed fresh-fit 15-epoch budget, how do CE-only and standard
online-teacher KD compare on the registered known validation set?

This is **not** checkpoint continuation. Both 15-epoch arms start as new fits;
their first four epochs must match deterministic four-epoch anchors before the
15-epoch contrast is interpreted. The earlier failed screen remains failed.

## Registered inputs and arms

- Seed: `2189`; semantic-hard CIFAR-100 split:
  `splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json`, expected
  SHA-256 `28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67`.
- Frozen online teacher: the existing 15-epoch, known-only seed-2189 run at
  `runs/team_a_teacher_ema_20261201_s2189_confirmation`; no teacher fitting.
- Student source recipe: the established CIFAR-100 ResNet-18 four-epoch
  recipe. Keep its optimizer, initialization, transforms, batch size,
  checkpoint rule, and all non-KD loss weights fixed. Enable
  `--known-only-student-data`, `--dedicated-student-loader-rng`, and the
  already-tested deterministic kernel controls.
- Reuse the existing passing deterministic CE four-epoch replay as the CE
  anchor. Fit one fresh four-epoch standard-KD anchor, then fresh 15-epoch
  CE-only and standard-KD arms. Within the pair, only `alpha_kd` differs;
  the KD arm uses standard logits KD with the same frozen teacher.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before Python starts; enable
  `torch.use_deterministic_algorithms(True)` and cuDNN deterministic mode;
  disable cuDNN benchmark and TF32.

Each arm uses 27,000 known training rows and the same 3,000 known-validation
rows. Validation labels are used only by the existing `known_acc` checkpoint
selection and registered final audit. Do not construct or iterate unknown or
test data. No discovery, calibration, teacher fitting, auxiliary losses, or
hyperparameter scan is part of this protocol.

## Preflight and interpretation gates

Before fitting, the runner must verify the split, source configuration,
teacher configuration/checkpoint/classes, and hashes; validate the existing
two-run CE replay report and its identical histories/configuration; construct
the known-only data bundle and confirm the 27,000/3,000 counts; print a dry
run; and refuse any existing output path. The machine protocol record is
written before the first fit. No automatic partial-run resume is allowed.

Compare epochs 1–4 of each 15-epoch arm against its corresponding four-epoch
anchor for known-validation accuracy, train CE, and train KD diagnostics, with
absolute tolerance `1e-6`. Require nonzero KD loss, KD gradient norm, and
classifier-update norm in every KD epoch. These are validity gates, not
performance success criteria. If either early-history gate fails, the
15-epoch differences are descriptive only and must not be attributed to
horizon or KD.

The primary endpoint is paired known-validation accuracy of each arm's best
`known_acc` checkpoint. NLL and representation geometry are secondary. Report
both directions and the exact values; one split is exploratory and does not
establish a population effect. Do not run discovery/unknown/test evaluation
from this split even if the comparison looks favorable. Any follow-up requires
a separate protocol on a fresh registered split.

## Implementation and artifacts

Runner: `scripts/run_student_deterministic_horizon_pair.py`.
The existing CE anchors are under
`runs/team_a_student_deterministic_replay_20261203_s2189_replay_{a,b}`.
New run directories and the git-ignored machine report use the tag
`team_a_student_deterministic_horizon_20261203_s2189`. The result must record
all input hashes, deterministic settings, four-epoch gates, paired validation
metrics, and the explicit fixed-horizon/not-continuation interpretation.
