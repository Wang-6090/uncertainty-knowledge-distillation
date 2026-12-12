# Representational Difference Distillation candidate screen (2026-12-05)

## Question and source

This screen asks whether Representational Difference Distillation (RDD) is a
meaningfully new teacher/student representation objective for Team A, and
whether it clears the current teacher-quality and input gates. This is a
paper/code-availability and local de-duplication review only: no code, split,
model, or data was changed; there was no training or unknown/test access.

Mugisha and Irakiza, “Representational Difference Distillation,” arXiv:
2610.15997v1 (2026-10-11), <https://arxiv.org/abs/2610.15997>. The paper
computes periodic pairwise feature-distance ranks for teacher and student,
forms asymmetric representational-difference affinities, then uses them to
select and weight positives/negatives in a projected multi-negative
contrastive loss with a memory bank. This is more specific than ordinary
feature regression or uniform pairwise relational KD. The paper evaluates one
same-family CIFAR-100 pair (ResNet-32x4 teacher to ResNet-8x4 student) with a
240-epoch schedule; it reports one seed and explicitly notes that the RDD vs
CRD gap is smaller than typical seed variation. No official code link was
present in the paper HTML, and title search on GitHub found no matching
repository at screening time.

## Local de-duplication and prerequisite

The repo's relational KD matches within-batch pairwise feature distances and
does not explicitly emphasize asymmetric teacher/student rank disagreement.
CRD is also not identical: it aligns same-instance teacher/student embeddings
against cross-instance memory negatives, whereas RDD uses rank-difference
affinities to guide pair selection and per-sample loss weights. RDD is thus a
distinct variant, but not a wholly independent objective family; its contrastive
memory core overlaps CRD.

The prerequisite is unfavorable. The completed known-only neighborhood audit
found the available formal teachers below their CE students on macro same-label
purity@5 by `9.06–11.34 pp` and hit@5 by `6.33–7.97 pp` on all three audited
splits. The CRD candidate screen therefore stopped the available teacher as a
positive neighborhood anchor. RDD's asymmetry may usefully identify
disagreement, but its positive-pair construction still relies on teacher
relations being worth preserving. The paper's single-seed, 240-epoch CIFAR
compression result does not establish that this prerequisite holds for the
project's 60-class semantic-hard teacher/student pair or short training budget.
No fresh split–matched teacher input is available.

## Decision and boundary

Do not implement or train RDD now, and do not reinterpret the existing CRD
negative teacher audit as evidence in RDD's favor. Retain it as a distinct
candidate only if a future fresh-split teacher first passes a known-only
same-label neighborhood/geometry gate, and if the owner accepts an explicitly
registered student-memory experiment. A future exact implementation would
need unit tests for rank ties, self-neighbor exclusion, asymmetric affinity
orientation, memory-bank instance identity, periodic refresh boundaries,
and checkpoint/resume state before training. Any confirmation would need
multiple predeclared seeds; a single split is exploratory only.

This is not a reproduction and does not establish RDD is ineffective. It
records that current evidence and inputs do not justify its cost in this
workstream.
