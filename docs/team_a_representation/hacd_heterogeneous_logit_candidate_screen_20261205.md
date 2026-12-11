# HACD heterogeneous logit-relational KD candidate screen (2026-12-05)

## Question and source

This screen checks whether Heterogeneous Asymmetric Contrastive Distillation
(HACD) supplies a distinct known-only student-transfer mechanism for Team A.
It is a paper/local-code audit only: no implementation, split, data, or model
was changed; no training or unknown/test evaluation was performed.

Wang and Zhou, “Heterogeneous Asymmetric Contrastive Distillation,” arXiv:
2611.10672v1 (2026-11-07), <https://arxiv.org/abs/2611.10672>. HACD centers
and temperature-softens teacher and student logits into unit probability
directions, then uses asymmetric bidirectional in-batch contrastive matching
between each student output and its corresponding teacher target. The teacher
sees one moderately augmented view; the student also sees a strong view.
The method's mechanism is logit-space inter-instance relation transfer, not
feature-space relation KD or per-example KL. The paper evaluates CIFAR-100
heterogeneous pairs (e.g. Swin-T/ViT-S to ResNet-18/MobileNetV2), upsampling
CIFAR images from 32 to 224 pixels. Teachers are pretrained on the target
dataset and frozen; one benchmark setting uses no ground-truth student CE.
The paper says code will be released on publication; checkpoints are listed
as available, but no official source implementation link was present in the
paper HTML.

## Local de-duplication and fit

The repository has logits KL, multi-view student consistency, feature KD, and
feature relational KD, but no centered-logit unit-sphere representation or
teacher-target-to-batch contrastive loss. HACD is therefore mechanically
distinct. It differs from PL-KD's per-instance sequential ranking likelihood
and LUD's rank-correlation losses.

However, HACD's strongest evidence is specifically heterogeneous transfer
from target-dataset-pretrained teachers, whereas the current Team A formal
pair is pretrained ResNet-34 to pretrained ResNet-18 (same architecture
family). Its teacher outputs act simultaneously as a positive for one sample
and negatives for the rest of the batch; the paper explicitly warns that
unreliable teacher targets can distort all these relations. Existing audits
found the current teacher below the CE student on known same-label neighborhood
quality, and teacher clean-vs-augmented reliability did not pass on both audited
splits. Thus the method's reliability precondition is not established for this
project. The 224-pixel preprocessing, high-resolution heterogeneous teacher,
and longer architecture-specific recipes would also bundle substantial changes
relative to our short semantic-hard protocol.

## Decision

Retain HACD as a distinct candidate, but do not adapt or train it now. The
paper's gain does not transfer automatically to the project's same-family
known-only teacher/student pair, and there is no fresh split–matched teacher
with demonstrated reliable batchwise logits. Reconsider only after a future
teacher passes known-only probability/reliability gates, and only if the
scientific question explicitly targets cross-view logit-relation transfer.
Any future pilot must separately identify augmentation asymmetry and the
contrastive logit objective, include CE and standard-KD controls, and audit
batch negatives, teacher/student view identity, label mapping, and gradient
flow before training. Unknown/test performance remains outside this Team A
screen unless separately authorized.

This literature screen is not a reproduction or evidence that HACD is
ineffective. The paper's benchmark checkpoint/labels were not used.
