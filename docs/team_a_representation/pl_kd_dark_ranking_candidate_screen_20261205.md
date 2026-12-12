# PL-KD dark-ranking candidate screen (2026-12-05)

## Question and source

This literature screen asks whether a recent logit-ranking distillation loss
offers a distinct Team A teacher/student representation hypothesis after the
known-only input and teacher-quality gates blocked new training. No code,
split, data, or model was changed; there was no training or unknown/test access.

Denipitiyage et al., “Mining the Shadows: Distilling Dark Ranking Knowledge
for OOD Detection,” arXiv:2611.40337v1 (2026-11-30),
<https://arxiv.org/abs/2611.40337>. The full arXiv HTML was reviewed. PL-KD
combines teacher-probability information with Plackett–Luce/ListMLE-style
instance-level ordering over class logits. The authors report ResNet-18 runs
on CIFAR-10/100 and ImageNet-200, 100 epochs, SGD/cosine schedule, and three
runs; the principal gains are OOD AUROC/FPR95 with competitive or improved
closed-set accuracy. Experiments compare to RankOOD and use standard near/far
OOD benchmark datasets. An official implementation link was not present in
the inspected paper, and GitHub repository search by title/method returned no
matching repository at screening time.

## Local de-duplication and fit

Repository search found no Plackett–Luce, ListMLE, or RankOOD objective. The
mechanism is distinct from our scalar uncertainty weighting, selective KD,
teacher-target repair, and feature-distance relational KD. It is also distinct
from the recent LUD candidate's Spearman category/sample correlation terms:
PL-KD models a probability-weighted sequential ranking likelihood, while LUD
uses rank-correlation penalties and adaptive temperature factors.

The paper is not a ready known-only GCD recipe. Its reported OOD benefit is an
OOD endpoint, while Team A's present gate only permits a known-class teacher /
representation screen. The ranking objective could be trained on known
labels, but a known-only validation pass cannot test whether it improves
unknown rejection or novel-class discovery. Its 100-epoch ResNet-18 protocol
also differs materially from the short CIFAR semantic-hard training budget.
No matched fresh split/teacher pair is currently available. There is no
official implementation to audit, so an implementation would require
independent formula and numerical tests before any empirical run.

## Decision and boundary

Retain PL-KD as a cross-workstream candidate, but do not implement or train it
in Team A now. Do not create a split merely to produce a known-accuracy result
that cannot address the paper's main OOD claim. Reconsider only after the
workstream owner confirms that class-logit ranking is in scope and the
evaluation owner defines the permitted known-only proxy and later authorized
OOD endpoint. If authorized, first implement the exact paper loss in isolation
and test permutation invariance, finite gradients, target-class exclusion,
and teacher/student ranking edge cases; then preregister one treatment versus
CE and standard KD on a fresh split, with fixed training-budget and stop gates.

This screen is not a reproduction and does not establish that PL-KD helps
semantic-hard GCD. The paper's benchmark OOD data/labels were not used here.
