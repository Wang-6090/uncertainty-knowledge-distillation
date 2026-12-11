# RandAugment teacher known-only pilot protocol (2026-11-30)

## Question and scope

Does one fixed, conventional CIFAR RandAugment recipe improve known-class
teacher quality enough to justify a separate student-transfer experiment?
This is a teacher-recipe pilot only. It does not change the KD loss, student,
discovery pipeline, or formal defaults. MixUp on seed 2186 has already failed
its promotion gate and will not be repeated or combined with this treatment.

RandAugment is motivated by Cubuk et al., “RandAugment: Practical automated
data augmentation with a reduced search space” (CVPR Workshops 2020). This
bounded check tests a single off-the-shelf-strength recipe; it is not an
augmentation search and does not assume closed-set gains transfer to semantic
hardness or new-class discovery.

## Matched arms

Use the newly fixed semantic-hard CIFAR-100 60/40 split, seed `2187`.
Both arms use the existing ResNet-34 pretrained initialization, 15 epochs,
batch size 64, image size 64, AdamW (`lr=0.001`, weight decay `0.0001`),
`alpha_unc=0.1`, the same 27,000 known-train / 3,000 known-validation rows,
and known-validation-accuracy checkpoint selection.

| Arm | Training transform | RandAugment |
|---|---|---|
| `cifar_control` | Existing resize, random crop, horizontal flip, tensor, CIFAR-100 normalization | off |
| `randaugment_n2_m9` | Same transform with RandAugment after crop/flip and before tensor/normalization | 2 ops, magnitude 9 |

RandAugment defaults to off. Validation transforms are unchanged. The
RandAugment option is restricted to known-only CIFAR-100 teacher fitting with
positive DataLoader workers and the explicit paired-loader-RNG option. The
dedicated DataLoader generator ensures shuffle/worker seeding does not consume
the model's initialization/dropout RNG stream; the same seed gives both arms
the same initial order and worker seeds. Augmentation draws remain worker-local.
This explicit mode is required because with `num_workers=0`, transforms and
dropout would consume the same process RNG and compromise the paired design.

All teacher losses, optimizer settings, and other transforms are held fixed.
No unknown-pool or test dataset is constructed. Only known-training examples
update weights; known-validation labels choose the checkpoint and report the
pre-registered quality gate. No unknown/test metric participates in selection.

## Preflight, promotion, and stop rules

Before training, verify the split file and SHA-256, class counts, known-only
row counts, CLI configuration, valid transform construction, existing output
paths absent, CUDA availability/free memory, compilation, and focused tests.
Retain each config, train history, checkpoint, and audit report. Training
history must show the control has zero RandAugment ops and the treatment has
exactly `(2, 9)` for all epochs.

The candidate advances only if all provenance checks pass and, on the same
known-validation rows:

1. accuracy improves by at least `1.0` percentage point;
2. NLL is no more than `0.02` worse;
3. normalized within-class cosine distance and between/total scatter do not
   regress by more than `0.02` each.

Calibration metrics are descriptive only. If any gate fails, stop this recipe:
do not tune magnitude/operations, train students, or inspect unknown/test
performance. A pass authorizes only a separately registered student-transfer
pilot; it does not establish representation or discovery benefit.

## Status

Protocol and opt-in transform support were registered before training. Both
known-only arms completed on split seed `2187`; the machine-readable audit is
`analysis/team_a_teacher_randaugment_20261130_s2187_known_only.json`.

| known-validation metric | control | RandAugment n=2,m=9 | treatment − control |
|---|---:|---:|---:|
| accuracy | 0.5977 | 0.6387 | +4.10 pp |
| NLL | 1.8213 | 1.9242 | +0.1030 |
| Brier | 0.5850 | 0.5157 | −0.0693 |
| ECE15 | 0.1908 | 0.1363 | −0.0545 |
| normalized within-class cosine distance | 0.1867 | 0.2274 | +0.0407 |
| normalized between/total scatter ratio | 0.4086 | 0.3829 | −0.0257 |

The treatment's best checkpoint was epoch 14; the control's was epoch 12.
All provenance checks passed, and no unknown/test dataset was constructed or
iterated. Accuracy and calibration improved, but NLL and both registered
geometry gates failed. Therefore this recipe is rejected: no student-transfer
pilot, augmentation scan, or unknown/test evaluation is authorized. The
RandAugment option remains opt-in and does not change defaults.
