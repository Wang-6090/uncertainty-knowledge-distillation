# Fresh split-matched EMA teacher input (seed 2195, 2026-12-05)

## Question and purpose

Can the already-fixed known-only ResNet-34 EMA teacher recipe produce a
provenance-valid teacher checkpoint on one new semantic-hard CIFAR-100 split,
so that a later student-transfer comparison can use a fresh split-matched
input? This is an independent-split teacher-quality replication, not a new
teacher method and not evidence of KD or novel-class discovery benefit.

The latest input inventory found no unused split/teacher pair after seed 2194.
Seed 2195 is allocated as the next unused split. Do not substitute a prior
split, change the recipe, search seeds, or inspect unknown/test results.

## Registered protocol

- Split: generate CIFAR-100 semantic-hard 60/40 with
  `scripts/make_cifar100_splits.py`, seed `2195`, output under
  `splits/semantic_hard/seed2195/`. Verify the split file hash, 60/40 class
  counts, disjoint class lists, semantic-hard 3-known/2-novel-per-coarse
  construction, and that its known-class list differs from every previously
  used semantic-hard split. Preserve the generated split and source-data
  provenance.
- Dataset and allowed data: CIFAR-100 only. Training and validation use only
  known classes from the CIFAR-100 training set; fixed 90/10 known partition
  must contain 27,000 train and 3,000 validation examples. Do not construct,
  iterate, or evaluate unknown/test datasets in this protocol.
- Teacher: ResNet-34, ImageNet pretrained initialization, image size 64, CIFAR
  transform, batch size 64, 4 workers, 15 epochs, AdamW (`lr=0.001`,
  `weight_decay=0.0001`), `alpha_unc=0.1`, paired teacher-loader RNG, all other
  auxiliary loss weights zero, and teacher EMA decay `0.99`. Keep the online
  and EMA checkpoints from the same optimizer trajectory; select each using
  known-validation top-1 only. Do not tune EMA decay or any other setting.
- Outputs: teacher run at
  `runs/team_a_teacher_ema_20261205_s2195/`; read-only known-only audit at
  `analysis/team_a_teacher_ema_20261205_s2195_known_only.json`. Refuse to
  overwrite either path. Record command, package/runtime, split SHA-256,
  pretrained weight provenance, checkpoint hashes, histories, and audit.

## Preflight and gates

Before training, verify the newly generated split and its independent class
assignment; known-only row counts; dataset files; pretrained-weight source and
hash; CUDA availability; clean output paths; effective config/CLI agreement;
EMA finalization; and that no test/unknown dataset is instantiated by teacher
training or the audit. Run a dry-run/validation check before allocating a
training job.

The EMA checkpoint passes only if provenance is valid and, against the paired
online checkpoint on the same known-validation examples, all fixed gates hold:

1. known-validation accuracy improves by at least `1.0` percentage point;
2. NLL is no more than `0.02` worse;
3. normalized within-class cosine-distance regression is no more than `0.02`;
4. between/total scatter regression is no worse than `-0.02`.

Calibration metrics are descriptive only. If a gate or provenance check fails,
stop EMA promotion and do not tune or repeat on another seed under this
protocol. Do not train students or inspect unknown/test labels. If all gates
pass, freeze and hash the EMA checkpoint; this makes it an eligible fresh
teacher input for a separately registered paired CE/standard-KD student
transfer pilot on this same split. It still does not prove transfer or
discovery benefit.

## Execution record

Protocol registered before generating the split or training. The new
semantic-hard split was generated with 60 known / 40 novel classes, 3 known
and 2 novel classes per coarse superclass, and no duplicate known-class set
among the 141 prior semantic-hard split files. Split SHA-256:
`B73B9A7E78BF1E1CD9841C4F7CF97361592945B73FCAAB82FAD83593CAE80700`.

Preflight used the actual `build_known_only_teacher_bundle` path: exactly
27,000 known-train and 3,000 known-validation rows were constructed, with no
unknown, test, or discovery dataset. The cached ResNet-34 pretrained weights
loaded; CUDA was available; the exact CLI parsed and teacher EMA validation
passed; only `alpha_unc=0.1` is nonzero among numeric `alpha_*` settings. Both
registered output paths were absent at preflight.

Execution completed with the registered command and no deviations. All 15
epochs finished; online best epoch was 15 and EMA best epoch was 13. The
read-only audit reloaded both checkpoints and evaluated the same 3,000 known
validation rows. Results (online → EMA): accuracy `61.60% → 65.63%` (delta
`+4.03 pp`), NLL `1.8664 → 1.4858` (delta `-0.3806`), normalized within-class
cosine distance `0.21478 → 0.19563` (delta `-0.01915`), and between/total
scatter `0.37249 → 0.40914` (delta `+0.03665`). All four registered gates
passed. The machine audit records `unknown_test_dataset_constructed=false`,
`unknown_test_examples_iterated=false`, and `student_trained=false`.

Artifact hashes (SHA-256): split
`B73B9A7E78BF1E1CD9841C4F7CF97361592945B73FCAAB82FAD83593CAE80700`, online
teacher `83D6C49B5A2F3B900B4A889FAE5C44DD507562F8332E6C9980B8ABC2DC81A533`,
EMA teacher
`384B7B27685BB343CE0EDED78497BF4CC9125DD72CE09CC9BB99D5EC27BC845F`, config
`45A66521E808639BBFB604D634EBB8D4B6AD10F860410AB92ECAA0E776D0B4DD`.
Audit JSON is git-ignored at
`analysis/team_a_teacher_ema_20261205_s2195_known_only.json`; run checkpoints
remain local. The EMA checkpoint is now an eligible fresh teacher input for a
separately registered paired CE/standard-KD student-transfer pilot on this
same split. This protocol did not train students and does not establish
student-transfer or discovery benefit.
