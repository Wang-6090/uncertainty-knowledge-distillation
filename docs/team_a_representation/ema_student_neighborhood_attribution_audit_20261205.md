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

The frozen-checkpoint audit completed on CUDA. All five models were evaluated
on exactly 3,000 known-validation queries against the same 27,000 known-train
retrieval bank. The runner validated the seed/split/configuration/horizon,
sample IDs, and known-label alignment before comparing models. The online
teacher checkpoint does not serialize a selected-epoch field; its selected
epoch is recoverable as epoch 13 from the saved config and validation history.
The EMA checkpoint does serialize `ema_best_epoch=15`, matching its saved
config/history. This is a provenance limitation of the older online artifact,
not an inferred epoch mismatch.

| Model | Known-val accuracy | NLL | Macro purity@5 | Hit@5 | Normalized within-class cosine distance | Between/total scatter |
|---|---:|---:|---:|---:|---:|---:|
| Online teacher | 61.30% | 1.8120 | 64.37% | 79.73% | 0.1857 | 0.4126 |
| EMA teacher | 63.77% | 1.7195 | 65.98% | 80.63% | 0.1821 | 0.4147 |
| CE-only student | 73.37% | 0.9422 | 69.56% | 85.93% | 0.2310 | 0.4404 |
| Online-KD student | 71.70% | 1.0236 | 68.93% | 85.90% | 0.2303 | 0.4332 |
| EMA-KD student | 71.67% | 1.0152 | 69.11% | 85.93% | 0.2252 | 0.4399 |

EMA teacher versus online teacher has descriptive changes of `+2.47 pp`
accuracy, `−0.0925` NLL, `+1.61 pp` macro purity@5, and `+0.90 pp` hit@5.
Its normalized within-class distance decreases by `0.0036` and scatter rises
by `0.0021`. EMA-KD versus online-KD has nearly unchanged accuracy
(`−0.03 pp`), NLL improves by `0.0084`, macro purity@5 rises by `0.18 pp`,
and hit@5 is unchanged. EMA-KD has lower within-class distance than
online-KD (`−0.0051`) but higher scatter (`+0.0067`). Relative to CE-only,
EMA-KD remains `1.70 pp` lower in accuracy with `0.0730` higher NLL; its
purity@5 is `0.45 pp` lower and hit@5 is tied.

This is consistent with modestly better local known-class neighborhoods for
the EMA teacher, but it does not show that this information transfers to a
better student: the two KD students are practically tied on this one split,
and both lag the CE-only student on accuracy. Geometry and neighborhood
summaries are descriptive, not causal evidence or novel-class/GCD evidence.
The registered stop decision is unchanged: no EMA-KD continuation, coefficient
search, unknown/test evaluation, or default change follows from this audit.
Machine-readable output is local/gitignored at
`analysis/team_a_ema_student_neighborhood_attribution_20261205_s2189.json`
(SHA-256 `7858C7EAC9870F1B7208087CCFFA95CF1741697C9ECC60077E400F42DB185FA6`).
The audit script compiled cleanly; its focused unit tests passed (`2 passed`),
and the audit plus neighborhood/geometry helper test set passed (`8 passed`).
