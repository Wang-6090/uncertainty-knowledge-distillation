# EMA teacher/student known-neighborhood attribution audit (2026-12-05)

## Question and scope

The EMA teacher passed its registered paired known-only checkpoint-quality
gate on semantic-hard seeds 2188 and 2189, but its seed-2189 standard-KD
student failed to improve over the online-teacher KD student and both KD
students were below the CE-only student. This retrospective audit asks whether
that transfer outcome is accompanied by differences in fine-class local
neighborhood quality or global known-class geometry.

This is read-only descriptive analysis of existing checkpoints on the already
used seed-2189 known-training partition. It is not a new performance
confirmation, training experiment, checkpoint-selection exercise, or GCD
evaluation. It cannot change the registered stop decision for EMA-to-student
transfer.

## Fixed inputs and measures

Use the seed-2189 semantic-hard CIFAR-100 split and the exact existing
checkpoints/configurations:

| Role | Run directory | Checkpoint |
|---|---|---|
| Online teacher | `runs/team_a_teacher_ema_20261201_s2189_confirmation` | `teacher.pt` |
| EMA teacher | `runs/team_a_teacher_ema_20261201_s2189_confirmation` | `teacher_ema.pt` |
| CE-only student | `runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only` | `student.pt` |
| Online-KD student | `runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_online` | `student.pt` |
| EMA-KD student | `runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_ema` | `student.pt` |

Validate each checkpoint against its saved config, seed, split path, class
mapping, known-only flag, and selected epoch/history before constructing the
audit data. Construct only CIFAR-100's training partition filtered to the 60
known classes; derive the already registered 27,000 known-train bank and 3,000
known-validation query identities with the existing `split_known_indices`
protocol (`seed=2189`, validation ratio 0.1). All five models use the same
deterministic evaluation transform and identical rows. For each model, report
known-validation accuracy and NLL, normalized within-class cosine distance,
between/total scatter, macro same-label purity@5, and same-label hit@5 using
the known-train bank. Report pairwise deltas descriptively; do not apply a new
promotion threshold or choose a follow-up treatment from these metrics.

The audit must reject missing/partial checkpoints, any run that did not finish
its registered training horizon, mismatched split or sample IDs, non-known
rows, and an existing output path. Unknown/test datasets must not be
constructed or iterated. Validation labels may only be used after inference
for the stated classification and geometry/neighborhood summaries. No model
is trained, recalibrated, or reselected.

## Interpretation boundary

If the EMA teacher has stronger known-class neighborhoods than the online
teacher but the EMA-KD student does not, this points to a transfer/optimization
gap, not proof that the representation contains useful novel-class structure.
If the teacher's neighborhood metrics do not improve, the teacher-level
accuracy/NLL gain may not correspond to the local feature geometry used by
instance/neighborhood transfer. Student-neighborhood results remain
descriptive and cannot establish a causal mechanism from a single split.
Regardless of outcome, do not resume EMA-KD, tune KD coefficients, evaluate
unknown/test rows, or modify defaults under this audit.

## Result

Pending execution after the protocol and audit implementation are committed.
