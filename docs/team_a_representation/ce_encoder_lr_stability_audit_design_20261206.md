# CE encoder learning-rate stability audit (design draft, 2026-12-06)

## Status and question

**Draft only. No split, model, or training run is authorized by this document.**
The invalid seed-2198 Born-Again attempt exposed a training-path failure before
it could answer its KD question: the pretrained ResNet-18 encoder collapsed
under the default encoder learning-rate scale `1.0`, with frozen BatchNorm
statistics. The matched G1 CE arm also collapsed. In contrast, the successful
known-only ResNet-18 student run on seed 2197 used encoder scale `0.1`. This
is a useful diagnostic contrast, but it is confounded by split/run differences
and does not establish that the LR scale caused the collapse.

The next narrow question is: **on one new semantic-hard known-only split, does
reducing the encoder LR scale from `1.0` to `0.1` prevent catastrophic feature
collapse in both the teacher and student CE training entry points, with all
other registered settings held fixed?** This is an optimizer-stability audit,
not a KD or discovery experiment.

## Why test this before returning to Born-Again KD

The seed-2198 model checkpoints had zero features, constant logits, chance
selection accuracy, and zero CE encoder gradient after the first epoch. The
layerwise trace localized the failure to the final ResNet block; frozen BN
running statistics were unchanged, while late-block convolution weights had
large relative updates. This is consistent with excessive full-encoder
updates under the fixed BN statistics, but is not a causal demonstration.
Retrying Born-Again KD before fixing this would confound teacher quality and
student-target effects with a potentially invalid optimizer trajectory.

The local optimizer implementation now uses one shared `--encoder-lr-scale`
argument for `train_teacher` and `train_student`: it scales encoder parameter
groups while keeping classifier/other heads at `--lr`. The default remains
`1.0`. A duplicate teacher-specific registration of that CLI option caused
`argparse` to reject all training commands; that bug has been removed. The
existing focused teacher optimizer tests and the complete core-behavior suite
pass after the repair. This resolves the interface bug, not the experimental
question.

## Proposed paired design (not yet registered)

- Use one new semantic-hard CIFAR-100 60/40 split, with the fixed known-class
  training source divided class-wise into 27,000 fit, 1,500 checkpoint
  selection, and 1,500 sealed monitor images (450/25/25 per known class).
  Teacher and student runs must use identical ordered source-key role hashes.
  A candidate seed such as 2199 must first pass the existing split-uniqueness
  and class-balance checks; it is not reserved yet.
- Train four CE-only arms: `train_teacher` at encoder scales `1.0` and `0.1`,
  and `train_student` at scales `1.0` and `0.1`. Within each command pair,
  hold initialization/model seed, data order, augmentation, optimizer/head LR,
  weight decay, batch size, epoch budget, pretrained weights, and frozen-BN
  policy fixed. Use `num_workers=0` and the dedicated loader-RNG options.
- Use the scale-`0.1` teacher checkpoint as the same frozen, inert input to both
  student CE arms because the current student entry point requires a teacher
  checkpoint even when `alpha_kd=0`. Assert from effective configs and
  mechanism diagnostics that every KD coefficient is zero and no teacher
  gradient/update occurs. The teacher input must not differ between the two
  student LR arms.
- Select checkpoints only on the 1,500-row known selection role by the current
  known-accuracy rule. Do not construct unknown, test, or discovery datasets.
  Freeze all four selected checkpoints/configs/hashes before opening the sealed
  monitor; evaluate all arms once on the same monitor rows.
- Record selection accuracy and existing representation geometry each epoch.
  Add an epoch-wise fail-fast check for non-finite or collapsed raw encoder
  features and a first-minibatch CE encoder-gradient check. Both use fitting or
  selection data only, never the sealed monitor. A failed arm stops immediately
  and saves its failure status plus completed epoch history; do not continue a
  broken trajectory, and do not open the monitor unless all planned arms
  complete and are frozen.

## Endpoints and interpretation boundary

Primary endpoint: whether each evaluated epoch and the final selected model
have a finite, non-collapsed encoder representation. The implementation uses
the raw per-example feature norm and mean across-example feature standard
deviation; non-finite values or either statistic at/below `1e-8` trigger the
guard. This is a numerical all-zero/constant-feature detector, not a learned
performance threshold. The first training minibatch must also have a finite,
strictly positive CE gradient norm over trainable encoder parameters; this is
measured with `autograd.grad` before the regular backward pass and does not
change optimizer gradients.
Secondary known-only endpoints are
accuracy, NLL, Brier, fixed 15-bin ECE, and the existing normalized feature
geometry on selection and sealed monitor. The scale comparison is paired
within each training command; teacher-vs-student values are not interpreted as
a causal comparison because their heads/training loops differ.

This is a one-split engineering screen, not a population estimate. If scale
`1.0` collapses and `0.1` remains healthy in a command pair, the result supports
only that `0.1` prevented the observed catastrophic failure on this split. If
both scales remain healthy, or both collapse, the result is inconclusive for
the proposed correction and does not justify choosing a scale by post-hoc
monitor metric. Brier/ECE and monitor values cannot be used to retune this
split. No KD arm, teacher-eligibility claim, unknown/test evaluation, or
discovery result follows from this audit. A corrected Born-Again experiment
would require a separate registration and fresh data roles.

## Required implementation/preflight before registration

1. Review the `1e-8` raw-norm/across-example-variation collapse definition and
   the epoch-wise stop point before registration.
2. Verify the opt-in fail-fast path and first-minibatch gradient audit; test
   healthy, collapsed, non-finite, and zero-gradient cases for both training
   CLI entry points. Confirm failure records cannot be overwritten. Keep it
   disabled by default.
3. Test that the shared LR argument reaches the encoder parameter groups at
   `0.1 * --lr` while every trainable head stays at `--lr`; reject negative,
   non-finite values. Confirm the optimizer groups cover each trainable
   parameter exactly once for the configured model.
4. Dry-run both CE command profiles, role hashes, initialization/data-order
   pairing, no-unknown/test construction, and the inert student teacher input.
   Check the output paths and cached pretrained weights before any split is
   materialized.
5. Freeze the exact collapse threshold, first-epoch gradient criterion,
   monitor procedure, artifacts, and stop rules in a reviewed protocol. Only
   then generate a fresh split and decide whether to run.

## Current progress

The duplicate CLI argument was fixed locally. The geometry audit now reports
raw feature norm, across-example variation, and finite/collapse flags; an
opt-in teacher/student guard also checks the first minibatch's CE encoder
gradient and records the first failed epoch without opening a monitor or
overwriting an existing failure record. The focused guard and optimizer tests
pass (`18 passed`); the combined core-behavior, optimizer, and guard suites
pass (`356 passed`, one pre-existing PyTorch scalar-conversion warning).
`train.py` and `novel_discovery/pipeline.py` compile and `git diff --check`
passes. No split
was generated and no model was loaded or trained for this follow-up. This
draft is not yet a registered protocol; the `1e-8` collapse rule, exact role
hash dry-run, and paired-configuration preflight still need review.
