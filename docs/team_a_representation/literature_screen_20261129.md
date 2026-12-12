# Team A literature screen: relation-aware distillation for novel class discovery (2026-11-29)

## Question and scope

After the fixed KD-scale confirmation, scaled KD still trails CE-only on known
validation. The error-alignment audit attributes part of the recovery to
reduced imitation of teacher-error rows, but those rows remain worse than CE.
Existing selective KD and target-repair variants have already tested teacher
correctness/confidence gating. This screen asks whether recent NCD literature
offers a genuinely different source of transfer signal before proposing more
Team A training.

This is a literature and repository review only. No source code was copied,
no local training/configuration was changed, and no new experiment was run.

## Source reviewed

Gu et al., “Class-relation Knowledge Distillation for Novel Class Discovery,”
ICCV 2023. The paper metadata and abstract were checked through arXiv
(`https://arxiv.org/abs/2307.09158`); the authors' implementation was checked
at `https://github.com/kleinzcy/Cr-KD-NCD` and its README / training entry
point.

The paper models novel samples by their predicted class distributions over
known categories, and regularizes discovery training to preserve these class
relations. It also learns a sample-specific transfer weight based on semantic
similarity between novel and known classes. The abstract reports CIFAR-100,
Cars, CUB, and Aircraft experiments. The official README describes a separate
supervised pretraining stage followed by discovery training; the training code
builds a discovery model and an old-model copy and applies the method in that
stage. This is materially different from multiplying or repairing the
teacher's logits-KD contribution on known labeled rows.

## Relation to our current code and division of work

Our Team A experiments have already tested pointwise feature transfer,
class-center transfer, batch-distance relational transfer, selective KD,
uncertainty weighting, and known-label target repair. CR-KD's novel-sample
class-relation target is not the same as those losses, but its training signal
depends on the unlabeled discovery examples and their evolving assignments.
That makes it a discovery-stage intervention, not a clean Team A
known-classification/KD change. Implementing it here would also risk duplicating
the discovery work owned by the other parallel workstream.

The open-source repository metadata did not identify a license. Do not copy or
vendor its implementation without first checking the repository's license and
the project's attribution requirements. The paper's high-level idea can still
inform a cross-team discussion.

## Decision

Do not implement CR-KD or start a CR-KD-style training run in Team A. Record it
as a candidate for coordination with the discovery owner, who can check
whether the current discovery pipeline already preserves known-to-novel class
relations. Keep Team A's present evidence unchanged: fixed `alpha_kd=0.5`
recovers part of standard KD's known-class loss but does not beat CE; the
teacher-error subgroup remains below CE; and prior teacher-correctness and
target-repair treatments did not establish stable end-to-end discovery gains.
Further teacher-target variants on these same checkpoints are therefore not
justified.

If Team A continues independently, the next work should first address the
teacher-quality/representation limitation with a distinct, known-only gate,
not another coefficient, temperature, uncertainty, or target-repair scan.
Any teacher-recipe change must be evaluated as a separate factor with matched
CE and KD students; a single known-validation improvement is not sufficient
to claim that it transfers to discovery.

## Reproducibility and limitations

- Paper record: `https://doi.org/10.1109/ICCV51070.2023.01510`.
- arXiv version and abstract: `https://arxiv.org/abs/2307.09158`.
- Official code: `https://github.com/kleinzcy/Cr-KD-NCD`.
- Local comparisons: `kd_scale_confirmation_20261128.md`,
  `kd_scale_error_alignment_audit_20261129.md`, and
  `teacher_ce_rank_complementarity_protocol_20261127.md`.
- The abstract/README support the mechanism and benchmark scope above; this
  screen did not reproduce the published results or conduct a line-by-line
  audit of the full paper's experimental protocol.
