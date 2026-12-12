# Team A literature screen: ReLKD and coarse-grained class relations (2026-11-30)

## Question and scope

After the known-only MixUp teacher pilot failed its predeclared accuracy and
geometry gates, this screen checks whether ReLKD provides a distinct,
actionable Team A training signal. The decision must account for already-tested
logits, sample-/center-feature, batch-distance relational, superclass and
prototype objectives, and the division between Team A representation/KD work
and the parallel discovery workstream.

This is a read-only paper/repository/local-code review. No repository was
cloned or vendored, no code/config/checkpoint was modified, and no experiment
was run.

## Sources reviewed

Zhou et al., “ReLKD: Inter-Class Relation Learning with Knowledge Distillation
for Generalized Category Discovery,” ECAI 2025; arXiv:2512.07229. The arXiv
abstract and authors' GitHub README/tree were checked:

- Paper: https://arxiv.org/abs/2512.07229
- Authors' code: https://github.com/ZhouF-ECNU/ReLKD

The abstract describes three parts: a target-grained representation module, a
coarse-grained module for hierarchical class relations, and distillation from
the coarse-grained module to refine target-grained representation learning.
The README frames this as end-to-end GCD over labeled known and unlabeled
mixed known/novel data, with experiments on CIFAR-100, ImageNet-100, Aircraft,
and Cars. The public tree contains `train_with_coarse.py`, a separate coarse
training entry point alongside `model.py` and `train` utilities. This screen
did not line-audit the complete paper/source or reproduce the method.

## De-duplication against this repository

Local work has already covered logits KD, uncertainty/selective/error-repair
KD, sample and class-center feature KD, batch-distance relational KD, and
known-label superclass/prototype objectives. In particular,
`novel_discovery/losses.py::relational_distance_distillation_loss` transfers
within-batch pairwise feature distances; it does not build a coarse hierarchy
or distill coarse-model assignments. ReLKD is therefore not mathematically
identical to ordinary relational KD. The repository also has an opt-in
known-label superclass SupCon term on the rejection branch, but that is not
ReLKD's coarse-to-target representation distillation.

The distinction does not make it a justified Team A experiment. ReLKD's
coarse relation is used in the GCD discovery setting to improve novel-class
classification; the public abstract/README and separate coarse entry point
place the intended intervention in the mixed unlabeled discovery pipeline.
Moving its assignment-dependent coarse relation into the current known-only
teacher/student training would require inventing a new relation source and
would no longer be a faithful reproduction. Implementing it in discovery
training risks overlap with the parallel workstream and needs coordination.

The GitHub API returned no license file (404 for the repository license
endpoint), and the listed repository tree contains no `LICENSE`. Do not copy,
vendor, or adapt source code without confirming licensing and attribution
requirements. The paper-level idea may be discussed cross-team.

## Decision

Do not implement or train ReLKD in Team A now. Record it as a discovery-stage
candidate for the discovery owner to compare against their current coarse or
hierarchical assignment mechanisms. Team A should not create a synthetic
known-only version merely to keep training: existing evidence says the current
teacher/KD line has not beaten CE, teacher-ranking complementarity failed its
top-5 gate, and MixUp improved calibration metrics but failed accuracy and
geometry gates. No additional teacher-target variant is justified by ReLKD.

Revisit only if the discovery owner confirms the mechanism is not already
covered and identifies a clean interface. Any follow-up should first define
the exact source of coarse relations, detach/gradient behavior, data scope,
and comparison against existing discovery controls; then register a protocol
before implementation or training. Unknown/test labels must remain outside
training, model selection, calibration and method selection.

## Limitations and reproducibility

- This is a targeted abstract/README/repository-tree review, not full-paper
  protocol extraction, source-code line audit, or reproduction.
- Local overlaps were checked in `train.py`, `novel_discovery/losses.py`,
  `novel_discovery/pipeline.py`, and the Team A protocol documents.
- Relevant records: `literature_screen_20261129.md`,
  `teacher_ce_rank_complementarity_protocol_20261127.md`,
  `teacher_mixup_known_only_pilot_protocol_20261129.md`,
  `centered_feature_kd_protocol.md`, and
  `confidence_gated_relational_kd_protocol.md`.
