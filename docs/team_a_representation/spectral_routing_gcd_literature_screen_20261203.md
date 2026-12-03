# Spectral routing for generalized category discovery: Team A screen (2026-12-03)

## Question and scope

The latest fixed-horizon CIFAR-100 comparison found that standard online KD
trailed CE-only known-validation accuracy by `1.27 pp`, even though some mean
representation-geometry summaries favored KD. After the CIFAR resume-replay
engineering gate passed, this screen looked for a distinct representation
hypothesis rather than another teacher-target coefficient or repair variant.

This was a paper-level full-text review and local de-duplication check. No
source code, model, configuration, checkpoint, or dataset was changed; no
training or unknown/test evaluation was run.

## Source reviewed

Liu et al., “When Recognition Meets Discovery: Learning Need Not Be Entangled
in One Representation Space,” arXiv:2611.28092v1, submitted 2026-11-17:
<https://arxiv.org/abs/2611.28092>.

The paper reports a spectral asymmetry: known-class discrimination concentrates
in leading singular directions, while novel structure is better retained in
the residual subspace. Its Dual-Space Spectral Routing uses a periodically
refreshed SVD of current features; supervised contrastive learning is routed
to the leading subspace and instance-level contrastive learning to the
residual. A novelty score then gates relation aggregation among unlabeled
candidates. Experiments use a DINO-pretrained ViT-B/16 and mixed labeled-known /
unlabeled-known-and-novel GCD data. The paper's own text says code will be
released; this screen did not reproduce its results or audit an implementation.

## Fit to Team A and de-duplication

The local Team A work already includes known-label SupCon, prototype and
class-center objectives, logits/feature/relational KD, and several teacher
target reliability treatments. The paper's leading-subspace supervised term
alone is therefore not a new loss for this repository. Its distinctive claim
and training signal depend on the residual subspace retaining novel structure,
the mixed unlabeled pool, novelty gating, and candidate-to-candidate relation
aggregation. Those are discovery-stage mechanisms owned by the parallel
workstream, not a clean known-only teacher/student intervention.

The spectral hypothesis may help explain why improving known classification
does not guarantee improved novel discovery, but a known-only audit cannot
establish that the residual contains novel-class structure. Reopening stopped
seed `2189` or adding post-hoc unknown analysis to the engineering-only seed
`2190` would violate their recorded boundaries. The CIFAR replay pass confirms
checkpoint-continuation correctness only; it creates no performance rationale
for this paper's method.

## Decision and follow-up boundary

Do not implement spectral routing, novelty gating, or SRA in Team A, and do
not start a training run from this screen. Record the paper as a cross-team
reference for the discovery owner. Revisit only after explicit coordination
confirms the mechanism is not already covered and defines ownership, data
access, labels, baseline, and an isolated pre-registered test. Any Team A
follow-up would need a narrower known-only claim and an independently justified
diagnostic; it must not claim preservation of novel structure without a
properly authorized discovery evaluation.

Relevant local decisions include
[`relkd_literature_screen_20261130.md`](relkd_literature_screen_20261130.md),
[`teacher_ce_rank_complementarity_protocol_20261127.md`](teacher_ce_rank_complementarity_protocol_20261127.md),
[`student_deterministic_horizon_pair_protocol_20261203.md`](student_deterministic_horizon_pair_protocol_20261203.md),
and [`student_resume_cifar_replay_protocol_20261203.md`](student_resume_cifar_replay_protocol_20261203.md).

