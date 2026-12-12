# SPRKD weak-teacher candidate screen (2026-12-05)

## Question and scope

After the EMA known-only rank audit found a modest improvement in teacher
top-1 correction but no stronger broad true-class ranking than the CE student,
this screen looked for a distinct alternative to logit-replication KD for
weak teachers. The candidate is Saddle Point Recruitment for Knowledge
Distillation (SPRKD), arXiv:2607.23346v1. This is a source/repository review
only; no code was copied or run, no data or checkpoint was loaded, and no
training or split generation was performed.

## Method and source verification

The paper reframes KD as transferring optimization-landscape information
rather than teacher logits. It tracks low-loss saddle points during one or
more teacher trajectories using Hessian eigenvalue/spectral estimates,
aggregates an Approximate Saddle Region, maps that region into student
parameters by Transfer Learning by Injection, then uses a decaying parameter
transformation and negative-Hessian/Gaussian perturbation steps. The paper's
main fully tabulated experiment is a malaria classification task. CIFAR-100
is only a supplementary result in v1.

Sources inspected on 2026-12-05:

- Dewan et al., [SPRKD arXiv paper, v1](https://arxiv.org/abs/2607.23346v1),
  including its [full HTML text](https://arxiv.org/html/2607.23346).
- The paper-linked [official implementation repository](https://github.com/thetechdude124/SADDLE-POINT-RECRUITMENT-FOR-KNOWLEDGE-DISTILLATION),
  pinned for this review to commit
  [`67f587907ace8a2e4373473ecdae648e04871a29`](https://github.com/thetechdude124/SADDLE-POINT-RECRUITMENT-FOR-KNOWLEDGE-DISTILLATION/tree/67f587907ace8a2e4373473ecdae648e04871a29).
- The repository README, `CHANGELOG.md`, and `docs/RECONCILIATION.md` at that
  commit. The repository includes an MIT `LICENSE`; the GitHub API's license
  metadata is `NOASSERTION`, so the file itself is the inspected license
  source. No repository content was copied or vendored.

## Reproducibility and local-fit findings

The official README contains substantive errata that directly affect the
paper's headline comparisons:

1. The v1 Response-KD baseline omitted the task-label term and applied KD to
   outputs that had already passed through a model Softmax. The repository
   states that this made the reported `24.7 pp` gap to SPRKD an invalid
   comparison; the baseline was subsequently corrected.
2. The original Negative Hessian Eigenstep implementation did not update
   parameters, due to Hessian utility side effects. The reported multi-teacher
   saddle-region aggregation also retained only one scaled snapshot because
   of an out-of-place addition bug; both issues were fixed later.
3. The README says the v1 supplementary CIFAR-100/MNIST numbers have no
   associated code or logs and should not be relied on. It also says the
   corrected five-seed, 500-epoch reproduction is still in progress, and that
   epoch-level bundled logs do not show SPRKD above the scratch-trained
   control. Therefore the v1 CIFAR claim is not sufficient evidence for a
   Team A experiment.

This mechanism is also a poor fit for the current Team A question. It is a
parameter-trajectory/initialization algorithm, not a teacher-target or
uncertainty-KD method, and does not directly address novel-class geometry. It
requires tracking Hessians and storing multiple teacher snapshots, plus
architecture-aware parameter injection; the paper states a same-depth,
narrower-student constraint, while the recent Team A transfer is ResNet-34 to
ResNet-18. A fair test would need a fresh split, multiple teacher trajectories,
an exactly budget-matched scratch CE student, a corrected KD control, and
substantial reproduction work before any GCD claim. No unused fresh
split-matched teacher pair is currently available. The apparent weak-teacher
motivation alone is not enough to justify that cost or to displace the
registered stop decisions.

## Decision

Do not implement or train SPRKD in Team A. The paper's v1 comparison and
supplementary CIFAR evidence are not reliable enough to establish an
advantage, and the corrected reproduction has not yet supplied complete
multi-seed evidence. Reconsider only if the corrected CIFAR results and code
are complete and auditable, and a separately registered fresh-split question
shows that parameter-trajectory transfer is relevant to the Team A objective.
This is a candidate rejection for current project fit/evidence, not a claim
that the corrected method is ineffective in its intended setting.

## Evidence limits

This screen inspected public sources and repository documentation, not the
full corrected five-seed reproduction. It did not verify any CIFAR result,
run repository tests, benchmark the method, or assess novel-class discovery.
No CIFAR image, label, unknown/test data, or local model artifact was used.
