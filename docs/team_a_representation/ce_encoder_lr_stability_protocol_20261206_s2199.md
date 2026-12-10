# CE encoder learning-rate stability screen (seed 2199, 2026-12-06)

## Registration and scope

This protocol is frozen before generating the seed-2199 split or fitting any
model. It tests one optimizer-stability hypothesis raised by the invalid
Born-Again seed-2198 run: does scaling encoder LR from `1.0` to `0.1` prevent
known-representation collapse in the current ResNet-18 teacher and student CE
entry points? It is not a KD efficacy or new-class-discovery experiment.

The motivating evidence is a confounded cross-run contrast: seed 2198's
pretrained ResNet-18 G0 and G1-CE at encoder scale `1.0` collapsed, while a
successful seed-2197 student used scale `0.1`. The comparison below tests the
LR setting within one new split and command; it does not prove the earlier
collapse was caused solely by LR.

## Split and role isolation

- CIFAR-100 semantic-hard 60/40 split generated deterministically with seed
  `2199`. Require 60/40 disjoint classes, exactly 3 known and 2 novel classes
  per coarse superclass, and a known-class set unique against all existing
  semantic-hard splits. Do not search other seeds if this candidate duplicates
  an existing set; stop and report the collision.
- Fit only known-class CIFAR-100 **training-source** images. Split known data
  class-wise into 27,000 train, 1,500 selection, and 1,500 sealed monitor rows
  (450/25/25 per known class). All four arms must have identical ordered
  source-key hashes for each role.
- Selection accuracy is the only checkpoint-selection metric. The monitor is
  not read unless every arm completes, all four selected checkpoints/configs
  are hashed/frozen, and all role hashes match. If any arm aborts or fails
  provenance, do not access monitor images/labels. Never instantiate unknown,
  CIFAR test, discovery-pool, or clustering datasets.

## Fixed arms and pairing

Run four known-only hard-label CE arms, all ResNet-18, ImageNet-1K pretrained
initialization, input size 64, CIFAR transforms, batch 64, `num_workers=0`,
AdamW head/base LR `0.001`, weight decay `0.0001`, 4 epochs, frozen BN running
statistics, and all numeric auxiliary `alpha_*` coefficients zero:

| Entry point | Arm | Encoder LR scale | Purpose |
|---|---|---:|---|
| `train_teacher` | `teacher_lr1` | 1.0 | Same-command reference |
| `train_teacher` | `teacher_lr01` | 0.1 | Candidate stable update |
| `train_student` | `student_lr1` | 1.0 | Same-command reference |
| `train_student` | `student_lr01` | 0.1 | Candidate stable update |

Within each pair, reset the same model seed before fitting, use a dedicated
seeded loader generator and `num_workers=0`, and require identical model
initialization, train source-key order, transforms, and effective config except
for output location and `encoder_lr_scale`. For students, both arms load the
same frozen `teacher_lr01` checkpoint because the existing student trainer
requires a teacher checkpoint even when KD is disabled. Set every student KD,
feature/relation KD, uncertainty, discovery, and auxiliary coefficient to zero;
assert no teacher parameter has gradients or updates. The teacher checkpoint
is an inert API input, not a treatment. Teacher-vs-student values are not
interpreted causally.

Run order: `teacher_lr01`, `teacher_lr1`, then `student_lr01`, `student_lr1`.
The scale-0.1 teacher is produced first for the fixed inert student input. A
failed arm is retained as a failed arm; do not rerun it or change its recipe.
Other arms may finish for diagnostic completeness, but any failure keeps the
sealed monitor closed.

## Predeclared endpoints and stop rules

### Primary engineering-health endpoint

At each epoch, on the 1,500 known selection rows, record raw encoder feature
norm and mean across-row feature standard deviation. The existing opt-in guard
stops training if outputs are non-finite, the maximum row norm is at most
`1e-8`, or mean across-row standard deviation is at most `1e-8`. At the first
training minibatch, compute the hard-label CE gradient norm over trainable
encoder parameters using `autograd.grad`; require it to be finite and strictly
positive. These cutoffs only identify numerical zero/constant collapse; they
are not accuracy or representation-quality thresholds. A guard failure saves
the config, failed epoch, selection statistics, gradient norm, and completed
history without overwriting a prior failure record, then stops that arm.

Compare each encoder scale within the same entry point. A result supports the
narrow claim “scale 0.1 prevented the detected collapse on this split” only if
the scale-1.0 arm triggers the registered guard and scale-0.1 completes all
four epochs with finite/non-collapsed features and positive first-minibatch CE
encoder gradients. Other patterns are inconclusive. Report selection accuracy
and geometry descriptively; do not choose LR from post-hoc accuracy/NLL or
claim a general optimal LR.

### Sealed monitor (conditional)

Only if all four arms complete and freeze successfully, evaluate each exactly
once on the same 1,500 monitor rows. Report accuracy, NLL, multiclass Brier,
fixed 15-bin ECE, and the existing representation geometry. These are
descriptive only and cannot change the interpretation, recipe, or any later
run. If any arm fails, leave monitor unopened and report only fit/selection
health evidence.

No arm includes KD; no unknown/test/discovery evaluation follows. Any future
Born-Again retry requires a separate protocol and fresh data roles.

## Artifacts, preflight, and non-overwrite rules

- Split: `splits/semantic_hard/seed2199/cifar100_60_40_semantic_hard.json`.
- Run root: `runs/team_a_ce_encoder_lr_stability_20261206_s2199/` with one
  subdirectory per arm.
- Protocol and machine report: git-ignored `analysis/` paths with the same
  experiment tag. Preserve all failure logs/checkpoints; no deletion or
  overwrite is authorized.
- Before split generation, run focused tests, compile the runner, verify CIFAR
  train/meta and cached pretrained ResNet-18 weights/hash, CUDA/runtime, empty
  split/run/report outputs, recipe equality, optimizer-group coverage and
  rates, synthetic strict teacher/student load, and candidate split uniqueness.
- Before training, materialize the split and known-only source roles, verify
  class counts, role disjointness and ordered source-key hashes, then persist
  those hashes. The runner must enforce that no monitor rows are indexed by a
  loader before all checkpoints/configs are frozen.

## Stop boundary

This is a single-split engineering screen. No confidence interval or broad
generalization claim is made. If the registered guard itself is found buggy,
stop before training and correct it only under a newly reviewed protocol; do
not silently alter this registration after the split is generated.

## Execution log

Protocol registered before seed-2199 generation. Before execution, runner audit found and fixed a role-key mismatch (`selection` in the local manifest versus `val` in the training config) that otherwise would have caused false provenance failure. Removed a redundant self-import and added regression tests for pair equality, loss coefficients, and role hashes. Full suite: 536 passed, one pre-existing PyTorch scalar-conversion warning; focused suite: 33 passed; compilation and `git diff --check` passed. Preflight verified the candidate split was unique, pretrained weights matched torchvision SHA prefix, CUDA was available, and optimizer groups kept the head LR at 0.001 while encoder LR was 0.001 or 0.0001.

Execution used CUDA (`torch 2.14.0+cu126`). Seed-2199 split SHA-256:
`09A1E66E0F16B490B4D96FF07263A5209A9563C09A623FCC9FD23524AEF9FF31`.
Role counts were 27,000 train / 1,500 selection / 1,500 sealed monitor; ordered
source-key SHA-256s were train
`6379063A91921D0E527CF75FD178EB9F4BF94A777EE7E7B8F7EEBFB723E3DD17`, selection
(`val` in trainer config)
`F2411569731F44BEB6BE60B5FA0EFAC07BE84FC1DC125DB89460BD2285BDEC2B`, and monitor
`922CE2E076A144EFD57732FFFE2DC6B0ED291480FF253C864A1EB00981238DB7`.

| Entry point | Encoder LR scale | Result | Selection accuracy | Guard evidence |
|---|---:|---|---:|---|
| teacher | 0.1 | 4 epochs complete; best epoch 4 | 0.7167 | All epochs finite/non-collapsed; feature std mean 1.169–1.234; first-batch CE encoder grad norm 16.681 |
| teacher | 1.0 | Aborted at epoch 1 | — | Finite but exactly zero feature norm/std; collapse guard fired; first-batch grad norm 16.681 |
| student | 0.1 | 4 epochs complete; best epoch 4 | 0.7147 | All epochs finite/non-collapsed; feature std mean 1.133–1.180; first-batch CE encoder grad norm 16.770 |
| student | 1.0 | Aborted at epoch 1 | — | Finite but exactly zero feature norm/std; collapse guard fired; first-batch grad norm 16.770 |

Both within-entry-point pairs meet the predeclared narrow engineering criterion:
on this one split, scale 0.1 avoided the detected collapse while scale 1.0
collapsed. This is evidence for a stable LR candidate, not proof that LR alone
caused the earlier seed-2198 result, not an optimal-LR claim, and not a KD or
novel-class-discovery result. The positive first-batch gradients show that the
collapse followed a nonzero CE encoder gradient rather than a disconnected
encoder path. Both high-LR failures occurred at epoch 1 with raw feature mean/max
norm and across-sample std all exactly zero.

The sealed monitor was **not opened** because two arms aborted. There are no
monitor metrics. No unknown/test/discovery data were constructed or evaluated.
No failed arm was rerun and no recipe/seed was changed. Successful checkpoint
SHA-256s: teacher scale-0.1
`FD11806DF45E155A4E945C9BD553D3DE18DD5A7E0809120339DE20F6E811C299`, student
scale-0.1
`0CFECA054143C49DA925373DA71D50EEEA2D64BAA0D750A1D6E3C3DC9D036A66`.
Machine report SHA-256:
`27564AE0014DFD63F3855E106681E3A06D695054BAF0A5EEC1F6489DE164851D`;
protocol/run-status JSON SHA-256:
`C1CCAB056578DDF4FCFB71AA9613AA93F8A73F3B08C55B5FB3B313D84D23B210`.
