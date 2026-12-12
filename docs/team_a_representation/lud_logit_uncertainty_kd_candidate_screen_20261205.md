# Logits Uncertainty Distillation candidate screen (2026-12-05)

## Question and source

This screen evaluates whether Logits Uncertainty Distillation (LUD) is a
non-duplicate candidate for the Team A teacher/student knowledge-transfer
workstream, after repeated failures of scalar uncertainty weighting and
teacher-target repair. This is a literature and local-code review only: no
implementation, split generation, model training, calibration, or unknown/test
access was performed.

Gao et al., “Leveraging logit uncertainty for better knowledge distillation,”
*Scientific Reports* (published 2024-12-28), DOI
[10.1038/s41598-024-82647-6](https://doi.org/10.1038/s41598-024-82647-6),
PMCID [PMC11682123](https://pmc.ncbi.nlm.nih.gov/articles/PMC11682123/).
The article and its stated implementation link were inspected. The link points
to an anonymous code host; the repository was not retrieved or run in this
screen.

## Mechanism and experimental fit

The paper proposes three related components: confidence-derived weighting and
masking of uncertain teacher categories, category- and sample-level Spearman
logit-correlation losses, and adaptive dynamic temperature factors. Its CIFAR-
100 experiments follow a closed-set compression protocol with 480 training
epochs, batch size 64, SGD, and comparisons across teacher/student pairs.
The paper explicitly lists dependence on teacher quality as a limitation.
Consequently, its results are not directly comparable to our short semantic-
hard GCD student protocol, and transferring the entire package would bundle
several treatments and a radically different training budget.

## Local de-duplication and prerequisite audit

The current implementation uses a detached per-sample teacher uncertainty
scalar to weight KL, with additional selective-KD and target/error-repair
variants. A repository search found no category/sample Spearman logit loss;
existing relational KD transfers feature distances and is not the same
objective. Thus the paper contains a technically distinct logit-ordering
mechanism, although its uncertainty mask overlaps conceptually with the
already-tested selective and uncertainty-weighted KD paths.

The necessary teacher-quality precondition is not met for a new student
experiment. Existing audits found the formal ResNet teacher materially weaker
than its CE student, teacher-error KD harms, and the known-class teacher/CE
rank-complementarity gate failed on all three audited splits. The latest DINO-v1
package had very high known accuracy and same-label retrieval, but failed its
registered NLL and global geometry gates and is explicitly stopped. There is
also no unused fresh split with a matched teacher in the current inventory.

## Decision

Do not implement or train LUD now. Its logit-rank components may be retained as
a future hypothesis, but they do not justify bypassing the teacher-quality
gate or reusing an existing split. Reconsider only if a future fresh-split
teacher first passes a known-only accuracy/probability/geometry screen and
shows complementary, non-degenerate logits against the matched CE control.
If reconsidered, test a single predeclared LUD component against CE and
standard KD before attempting the bundled method; keep its uncertainty mask,
rank terms, temperature policy, and training-budget changes separately
identifiable. Any resulting claim must be limited to known-only transfer until
the authorized discovery workstream evaluates downstream GCD.

## Limits

This screen did not reproduce LUD, inspect its anonymous repository contents,
or establish that its reported gains transfer to GCD. No component is promoted
or declared ineffective. No model outputs were evaluated and no existing
stop decision was changed.
