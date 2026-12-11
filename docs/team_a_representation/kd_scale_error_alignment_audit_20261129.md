# KD scale error-alignment audit (2026-11-29)

## Purpose and scope

The fixed `alpha_kd=0.5` point improved over standard-KD on both seed 2184
and seed 2185, but it remained below CE-only. This read-only audit asks where
that recovery comes from: reduced following of incorrect teacher targets,
reduced following of high-uncertainty targets, or a general change unrelated
to teacher quality.

The audit uses the already trained seed-2185 CE-only, standard-KD, and
scaled-KD checkpoints and the same 3,000 known-validation rows. It groups
frozen predictions by detached teacher correctness and teacher-uncertainty
quintile, and reports known-label accuracy/NLL, teacher-student KL, and
teacher-student top-1 agreement. Unknown/test data and labels are not used.
No checkpoint, coefficient, or method is selected from this audit.

The implementation is `scripts/audit_kd_scale_error_alignment.py`; the
machine-readable output is the local ignored file
`analysis/team_a_kd_scale_error_alignment_20261129_s2185.json`.

## Protocol correction

The first invocation stopped before evaluation because a generic protocol
checker required the teacher and student `open_val_ratio` metadata to match.
The teacher has `open_val_ratio=null` while the known-only students have
`open_val_ratio=0.0`; this is an expected role difference, not a data mismatch.
The audit was corrected to validate the shared data contract instead:
seed, split, data root, number of known classes, image size, transform
profile, and known split mode. It also verifies validation sample order and
labels across all frozen models. The corrected run completed successfully.

## Seed-2185 result

| Group | Arm | Accuracy | NLL | Teacher-student KL |
|---|---|---:|---:|---:|
| All | CE-only | 73.80% | 0.9481 | 3.8251 |
| All | Standard-KD (`alpha=1.0`) | 70.07% | 1.0676 | 2.0021 |
| All | Scaled-KD (`alpha=0.5`) | 72.07% | 0.9935 | 2.1491 |
| Teacher-correct | CE-only | 86.88% | 0.4370 | 2.3347 |
| Teacher-correct | Standard-KD | 87.64% | 0.3762 | 1.3039 |
| Teacher-correct | Scaled-KD | 88.13% | 0.3664 | 1.3704 |
| Teacher-error | CE-only | 53.14% | 1.7555 | 6.1793 |
| Teacher-error | Standard-KD | 42.30% | 2.1597 | 3.1049 |
| Teacher-error | Scaled-KD | 46.69% | 1.9841 | 3.3793 |

The teacher-error group is the decisive diagnostic. Relative to standard-KD,
scaled-KD improves accuracy by `+4.39 pp`, reduces NLL by `0.1756`, and moves
the true-class margin in the positive direction. The teacher-correct group
also improves modestly (`+0.49 pp` accuracy and `-0.0098` NLL), so the
recovery is not exclusively an error-row effect, but the larger change is on
teacher-error rows.

The uncertainty split gives the same direction. Relative to standard-KD,
scaled-KD accuracy improves by `+2.33/+0.00/+3.00/+1.33/+3.33 pp` from Q1 to
Q5. Q5 has a teacher error rate of `64.50%`, and its NLL decreases by `0.0818`.
Thus lowering the KD coefficient reduces the damage from unreliable and
high-uncertainty teacher targets. It does not make the target correct: the
scaled-KD teacher-error accuracy remains `6.45 pp` below CE-only.

## Decision

This confirms the mechanism interpretation of the two-seed scale result:
standard-KD over-follows a weak teacher, while `alpha_kd=0.5` partially
restores the CE signal. The remaining gap to CE is evidence that coefficient
scaling alone cannot solve target misalignment.

No additional coefficient scan is justified. Existing selective KD,
uncertainty error-repair, and confidence target-repair experiments already
tested teacher-correct gating and explicit known-label repair; their gains did
not transfer stably through candidate purity and Auto-K. This audit therefore
does not trigger another repeat of those methods and does not change any
default. The next useful Team A step is a known-only audit of whether the
teacher contributes ranking information that CE does not already learn, before
designing another KD target. Unknown detection, candidate selection, Auto-K,
and clustering remain outside this stage.

