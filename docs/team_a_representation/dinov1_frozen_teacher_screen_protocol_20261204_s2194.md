# DINO-v1 frozen-feature teacher screen: independent restart (seed 2194)

## Purpose and separation from the interrupted run

This is a separately registered known-only screen of the same fixed DINO-v1
ViT-S/16 frozen-feature linear-head package against the existing ImageNet-1K
ResNet-34 teacher recipe. It uses fresh semantic-hard CIFAR-100 60/40 class
split seed `2194`. The interrupted seed-2193 run is excluded from all metrics,
checkpoint selection, aggregation, and promotion decisions; its incomplete
validation history is not a result. This restart is a single-split screen, not
a multi-seed confirmation or evidence of novel-class transfer.

The model package and thresholds are unchanged from
[`dinov1_frozen_teacher_screen_protocol_20261204.md`](dinov1_frozen_teacher_screen_protocol_20261204.md).
No hyperparameter changes are permitted after examining seed-2194 outcomes.
The only run-specific treatment remains the full package comparison, not an
isolated backbone effect or a reproduction of CloSeR adapters.

## Fixed procedure

- Generate seed `2194` using the existing CIFAR-100 taxonomy and semantic-hard
  split generator only after this protocol and runner change are committed.
- Use 27,000 known-train and 3,000 known-validation rows from the CIFAR-100
  training partition, exactly as the runner defines. Do not instantiate any
  test/unknown dataset or loader; do not train students or run detection,
  calibration, discovery, or clustering.
- Control: torchvision ImageNet-1K ResNet-34 full fine-tune, 64x64 CIFAR
  transforms, batch 64, 15 epochs, AdamW (`lr=0.001`, `weight_decay=0.0001`),
  `alpha_unc=0.1`, teacher EMA off, paired teacher loader RNG.
- Candidate: official DINO-v1 ViT-S/16 frozen backbone and linear 384-to-60
  head; official linear-evaluation transforms at 224x224; batch 64, 100 epochs,
  SGD (`lr=0.025`, momentum `0.9`, no weight decay), cosine schedule. Select
  the checkpoint by known-validation accuracy.
- Reuse the same deterministic known-train retrieval bank and known-validation
  query identities across arms. Evaluate accuracy, NLL, normalized within-class
  cosine distance, between/total scatter, macro same-label purity@5, and
  same-label hit@5.

## Decision gate

Apply the same predeclared thresholds as seed 2193: accuracy improves by at
least 1 percentage point; NLL is no more than 0.02 worse; normalized within
distance and between/total scatter regress by no more than 0.02; macro
purity@5 and hit@5 each regress by no more than 0.02. All must pass for the
candidate to qualify for a separately registered student-transfer study on a
later fresh split. Any failed gate stops this candidate package. A pass is
only a single-split screen and does not establish robust teacher superiority,
KD benefit, or GCD benefit.

## Recovery and provenance

Runner: `scripts/run_dinov1_frozen_teacher_screen.py --seed 2194`. Register the
machine-readable protocol before generating the split. After each full DINO
epoch the runner saves model, optimizer, scheduler, best-checkpoint, history,
and RNG/DataLoader generator state. It resumes only if the full state signature
(including split digest, class ordering, weights, config, runtime, and device)
matches. The existing seed-2193 output has no such state and must not be
resumed or overwritten.

Machine protocol and report belong in ignored `analysis/`; checkpoints and
history belong in ignored `runs/`. Record split, weight, checkpoint, source,
and protocol hashes in the final report. The dataset boundary and held-out
unknown/test exclusion must be verified before training and again in the
frozen audit.

The split was generated from the pinned local CIFAR-100 taxonomy after this
protocol was registered. Its known/novel class sets exactly match deterministic
seed-2194 `semantic_hard` generation (3 known / 2 novel per coarse superclass),
and the runner's full partition validator passed. Split SHA-256:
`3AE4C63C6A44FEB252E6D847E17A6BBD6F86CE23B66337762F21D8A910756A8F`.
The first generated file had an invalid literal `\\n` suffix; byte-for-byte
comparison against deterministic generator output showed the JSON payload was
otherwise exact. Only that suffix was corrected before training; no class
assignment changed.

## Checkpointed pause (2026-12-05)

The registered ResNet-34 control completed all 15 epochs; its best checkpoint
is epoch 13 with known-validation accuracy `0.6123`. The DINO linear head was
paused on user request after 55 complete epochs. The epoch-55 history and
atomic resume state agree; the complete runtime/split/weight signature
validates, and the best checkpoint agrees with the resume state: epoch 45,
known-validation accuracy `0.8113333`. An in-progress later epoch was
interrupted and is intentionally discarded. The saved optimizer, scheduler,
RNG/DataLoader state, latest head, best head, and 55-epoch history remain in
the ignored `runs/` directory and are resumable with the same command and
runtime. This is an incomplete screen: no frozen geometry/neighbor audit or
six-gate decision has been run, and the epoch-45 validation accuracy is not a
promotion result. No unknown/test data, student, KD, or discovery phase was
instantiated or run.
