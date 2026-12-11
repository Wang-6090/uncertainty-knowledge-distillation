# Frozen-encoder teacher student-transfer pilot (seed 2184)

## Question

The frozen-pretrained teacher pilot passed its known-validation accuracy/NLL
gate, but its known-class feature geometry became worse. The 2026-11-27
teacher-budget transfer experiment already showed that standard KD from longer
training did not beat CE; this pilot tests a different teacher treatment:
freezing the pretrained encoder rather than changing teacher epochs or KD.

## Arms and controls

Use the same semantic-hard CIFAR-100 60/40 seed `2184`, the existing matched
15-epoch teacher checkpoints, and the established full-known ResNet-18
four-epoch student recipe. Student initialization, data order, optimizer,
validation rows, and checkpoint selection (`known_acc`) are shared.

| Arm | Objective | Teacher |
|---|---|---|
| `ce_only` | CE (`alpha_kd=0`) | Fine-tuned teacher loaded, no KD contribution |
| `standard_kd_finetune` | CE + standard logits KD (`alpha_kd=1`) | Fine-tuned encoder |
| `standard_kd_frozen_encoder` | CE + standard logits KD (`alpha_kd=1`) | Frozen pretrained encoder |

All auxiliary student losses, feature KD, uncertainty-KD, rejection KD, and
matched discovery-pool reservation are disabled. The runner validates the
teacher-config pair, split/class compatibility, equal student recipes, and
the expected 27,000/3,000 known train/validation rows before training. It
records teacher checkpoint SHA-256 digests and verifies effective KD loss,
KD gradients, and classifier updates. It does not train teachers or
instantiate test data.

## Promotion gate

The candidate passes the exploratory known-class transfer gate only if
`standard_kd_frozen_encoder` improves validation accuracy and does not worsen
NLL relative to both CE and `standard_kd_finetune`, with a nonzero audited KD
gradient/update. Report representation geometry as a separate outcome; do
not call accuracy-only gains representation improvement. A pass only
justifies a separately recorded downstream detection/discovery pilot. No
unknown/test labels or metrics select a checkpoint or treatment.

## Reproduction

Runner: `scripts/run_teacher_encoder_freeze_student_transfer.py`.
Machine output and training artifacts are stored under ignored `analysis/`
and `runs/` paths; this protocol and the summary are versioned.

## Result (2026-11-28)

All three students completed four epochs. The evaluator used the same 3,000
known-validation rows for every arm.

| Student arm | Accuracy | NLL | Accuracy delta vs CE | NLL delta vs CE |
|---|---:|---:|---:|---:|
| CE only | 74.97% | 0.8478 | reference | reference |
| Standard KD, fine-tuned teacher | 72.27% | 0.9478 | -2.70 pp | +0.1001 |
| Standard KD, frozen encoder teacher | 73.10% | 0.9070 | -1.87 pp | +0.0593 |

The frozen-teacher KD arm is better than the fine-tuned-teacher KD arm by
`+0.83 pp` accuracy and `-0.0408` NLL. This is a relative improvement in KD
transfer, but it remains below CE on both primary known-validation metrics,
so the predeclared promotion gate fails. The representation geometry is also
not a clean win: frozen-teacher KD changes normalized within-class distance by
`+0.0140` and between/total scatter by `-0.0383` versus CE.

The mechanism audit passed for both KD arms. Effective KD loss, KD-component
gradient norm, and classifier update norm were positive in all four epochs;
the frozen-teacher arm's KD gradient norms were
`13.6630/10.9509/9.9577/9.4937`. CE had zero effective KD loss/gradient but
nonzero classifier updates. Therefore the result is not an implementation
failure or a missing KD gradient. It is evidence that this teacher treatment
reduces, but does not remove, the mismatch between the teacher target and the
student's useful CE solution under this protocol.

Decision: stop the frozen-encoder teacher branch without unknown detection,
clustering, coefficient scans, or a default change. Preserve this as a
controlled relative improvement over fine-tuned-teacher KD. The next useful
Team A step is a known-only audit of target quality/optimization alignment
that compares the already established CE and standard-KD controls; any new
KD target must first pass the same known-class transfer gate before downstream
evaluation.
