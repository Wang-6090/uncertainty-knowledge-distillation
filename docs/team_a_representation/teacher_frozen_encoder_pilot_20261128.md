# Frozen-pretrained teacher pilot (seed 2184)

## Rationale

Known-only audits found that the current fine-tuned ResNet-34 teacher trails
the CE ResNet-18 student and has a large train/validation accuracy gap. On
seeds 2182 and 2183, train CE continued to fall while validation accuracy
peaked near epoch 14 and then fell. Extending the same recipe to 15 epochs did
not make standard KD beat CE. Before trying another teacher loss or KD target,
this pilot asks whether preserving the pretrained representation improves the
teacher available to the student.

The training entry point previously had no teacher encoder-freeze behavior:
`encoder_lr_scale` is only used by student optimization, and
`freeze_bn_stats` freezes running statistics but leaves encoder weights
trainable. The new teacher-only `--freeze-encoder` option freezes encoder
parameters and BN running statistics; classifier and uncertainty heads remain
trainable.

## Protocol

Use a fresh semantic-hard CIFAR-100 60/40 split, seed `2184`, pretrained
ResNet-34, CIFAR transforms, all 27,000 known-train rows, batch size 64,
AdamW, learning rate `0.001`, weight decay `0.0001`, 15 epochs, and
`alpha_unc=0.1` in both arms. The only declared factor is encoder freezing:

| Arm | Encoder weights | BN running statistics | Heads |
|---|---|---|---|
| `finetune` | trainable | trainable | trainable |
| `frozen_encoder` | frozen | frozen | trainable |

No student is trained in this first stage. Compare known-train and
known-validation accuracy/NLL, the train-validation accuracy gap, ECE/Brier,
and known-only feature geometry. Unknown/test examples are not instantiated by
the evaluator and cannot select a teacher.

## Predeclared gate

Consider the frozen encoder a candidate teacher recipe only if it improves
known-validation accuracy and does not worsen known-validation NLL relative to
full fine-tuning, with the same split and matching checkpoint protocol. This
single split is exploratory; passing the gate only justifies a separate
CE-only/standard-KD transfer pilot on a fresh split. It does not establish
unknown detection or new-class discovery gains. If the gate fails, stop this
teacher recipe without coefficient scans.

Runner: `scripts/run_teacher_frozen_encoder_pilot.py`. Run its `--dry-run`
before training. It refuses existing split, protocol, and run paths.

## Result (2026-11-28)

Both arms completed 15 epochs and selected checkpoints by the same
known-validation accuracy rule: `finetune` selected epoch 12 (accuracy
`0.6080`); `frozen_encoder` selected epoch 13 (`0.6167`). The only
configuration differences, excluding arm-specific paths and derived result
fields, were `freeze_encoder` and its required `freeze_bn_stats` consequence.
The evaluator used 27,000 known-train and 3,000 known-validation examples;
it did not instantiate the test split, iterate unknown/test examples, train a
student, or use unknown metrics for selection.

| Known-validation metric | Finetune | Frozen | Frozen - finetune |
|---|---:|---:|---:|
| Accuracy | 0.6080 | 0.6167 | +0.87 pp |
| NLL | 1.7387 | 1.5181 | -0.2206 |
| ECE (15 bins) | 0.1893 | 0.1298 | -0.0595 |
| Multiclass Brier | 0.5713 | 0.5382 | -0.0331 |

The predeclared accuracy-plus-NLL gate passes. However, this is not evidence
that the frozen teacher has a better representation: known-train accuracy
falls from `0.7714` to `0.6576`, and known-validation feature geometry moves
in the unfavorable direction (within-class cosine distance `0.1757 ->
0.2975`; nearest-other-center cosine distance `0.1137 -> 0.0922`). The
validation signal is consistent with regularization/calibration benefits,
while the geometry warns that a representation-transfer benefit is uncertain.
This is one exploratory split and does not establish detection or discovery
gains.

Decision: proceed only to a separate fresh-split student-transfer pilot,
comparing CE, standard KD from the fine-tuned teacher, and standard KD from
the frozen-encoder teacher. Keep the student recipe and evaluation protocol
fixed; report known-only representation and validation metrics first. No
unknown/test metric may select the treatment. If teacher checkpoints are
trained on the same fresh split used for students, label that pilot as a
within-split transfer test, not an independent seed-level confirmation.
