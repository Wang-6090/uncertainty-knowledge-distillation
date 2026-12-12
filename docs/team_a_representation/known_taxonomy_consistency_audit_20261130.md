# Known-only fine/coarse taxonomy consistency audit (2026-11-30)

## Question

The ReLKD screen established that coarse-to-target relation distillation is a
discovery-stage mechanism and should not be repackaged as a known-only KD loss.
Before closing the taxonomy idea entirely, this read-only audit asks whether
the current teacher has useful coarse-class information that the CE student
does not, and how much known-validation fine-class error is already within the
correct CIFAR-100 superclass. This distinguishes a possible coarse signal from
the semantic-hard fine-grained recognition bottleneck.

## Protocol and provenance

The audit reused frozen formal teacher and CE-only checkpoints for semantic-
hard CIFAR-100 60/40 seeds `42`, `123`, and `3407`, evaluating exactly 3,000
known-validation examples per split. For each row, fine logits were converted
to coarse-group log probabilities by log-sum-exp over the three known fine
classes in each superclass. Fine/coarse correctness and coarse NLL are
post-hoc diagnostics only. The dataset was constructed from known training
classes with `include_unknown=False`; no unknown/test dataset or examples were
constructed/iterated, and no result was used to train, calibrate, select a
checkpoint, or select a method. The three semantic-hard splits overlap, so the
seeds are descriptive paired checkpoints, not independent class-split
replications.

Runner: `scripts/audit_known_taxonomy_consistency.py`. Unit tests:
`tests/test_known_taxonomy_consistency.py`. Machine reports are in the
git-ignored `analysis/team_a_known_taxonomy_consistency_20261130_s{42,123,3407}.json`.

## Results

| Seed | Model | Fine acc. | Aggregated coarse acc. | Coarse correct among fine errors | Fine error but coarse correct (all rows) | Coarse NLL |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Teacher | 50.90% | 59.53% | 18.94% | 9.30% | 1.5865 |
| 42 | CE-only | 71.53% | 80.60% | 33.26% | 9.47% | 0.6330 |
| 123 | Teacher | 55.93% | 65.43% | 22.77% | 10.03% | 1.1998 |
| 123 | CE-only | 72.53% | 80.47% | 30.95% | 8.50% | 0.6321 |
| 3407 | Teacher | 51.60% | 61.07% | 20.87% | 10.10% | 1.4134 |
| 3407 | CE-only | 71.60% | 80.40% | 32.16% | 9.13% | 0.6298 |

Teacher coarse accuracy trails CE by about 15–21 percentage points, and its
coarse NLL is substantially worse. It therefore does not provide a stronger
coarse target for teacher-to-student transfer on these checkpoints. The CE
student has a stable ~80.4–80.6% coarse accuracy; around 31–33% of its fine
errors are still inside the correct superclass, corresponding to 8.5–9.5% of
all validation rows.

## Decision

Do not distill coarse predictions from the current teacher. Do not start a
standalone coarse-CE pilot from this diagnostic alone: an auxiliary superclass
loss would reinforce coarse grouping, but it does not directly distinguish
known fine classes from the two held-out novel siblings in each superclass.
The remaining within-superclass error fraction is measurable, but the proposed
loss has no clear causal route to resolving that fine-grained boundary and may
prioritize the wrong granularity for semantic-hard discovery. Taxonomy-aware
rejection SupCon was already tested and failed in a separate rejection-branch
setting; this read-only result does not justify repeating it or changing its
coefficient.

Any future taxonomy candidate must specifically define a known-only mechanism
that improves within-superclass fine-class separation without training on
unknown identities, and must have a falsifiable representation gate before a
downstream run is registered. This audit does not establish that coarse
supervision is generally ineffective; it rejects only the current weak-teacher
transfer and an unmotivated coarse-CE follow-up for this Team A stage.

## Implementation validation

The first unit-test run caught a boolean-index shape bug in coarse NLL
aggregation before the audit was accepted. The calculation was corrected to
sum known fine-class probabilities by coarse group, and the focused tests then
passed. No training code, model, default, or checkpoint was changed.
