# DINOv2 frozen-feature teacher candidate screen (2026-12-03)

## Question and scope

After the CIFAR-100 known-only epoch-boundary replay passed as an engineering
test, a possible next representation candidate was a frozen DINOv2 backbone
with a supervised known-class head. This screen asks whether that candidate is
distinct enough from previous ImageNet-pretrained ResNet teacher work to merit
a controlled known-only probe. It does not evaluate KD, unknown detection, or
new-class discovery.

No model weights were downloaded, no code or dataset was changed, and no
training was run in this screen.

## Source and environment audit

Reviewed the official [DINOv2 repository](https://github.com/facebookresearch/dinov2),
its [model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md),
the [DINOv2 paper](https://arxiv.org/abs/2304.07193), and the Hugging Face
`facebook/dinov2-base` model card/config. The official repository is Apache-2.0
licensed and documents frozen feature extraction / linear classification as
intended uses. It reports self-supervised pretraining on 142 million images;
the reviewed public materials do not provide a complete per-image manifest
that would let this project verify whether CIFAR-100 source images or exact
near-duplicates occurred in pretraining. Treat any downstream result as using
an externally pretrained model with unverified pretraining overlap, not as a
leakage-free discovery result.

The ViT-S/14 checkpoint is 21M parameters; ViT-B/14 is 86M. The inspected HF
ViT-B config specifies 14-pixel patches and a 518-pixel nominal image size.
The official PyTorch Hub path can load the model with the installed PyTorch;
the environment currently has PyTorch 2.14.0+cu126, torchvision 0.29.0+cu126,
CUDA on an RTX 4060 Laptop GPU with about 7.4 GB free, and `huggingface_hub`,
but no DINO checkpoint, `timm`, or `transformers` installation. Thus, any pilot
would require an explicit external checkpoint download. CIFAR-100's native
32x32 images would need model-specific upsampling/cropping to a patch-compatible
resolution; that is a meaningful preprocessing change relative to the
existing CIFAR-transform ResNet teachers and must be fixed in advance.

## De-duplication and interpretation

Team A has already compared a fully fine-tuned ImageNet-pretrained ResNet-34
teacher with a frozen-encoder ResNet-34 teacher on seed 2184. The frozen model
passed the previously registered known-validation accuracy-plus-NLL gate
(`0.6167` vs `0.6080`; NLL `1.5181` vs `1.7387`), but its known-train accuracy
and feature-geometry summaries were worse. That is evidence of regularization
and calibration effects, not proof that frozen features transfer more useful
class geometry. The later fixed-horizon seed-2189 CE/KD screen did not show a
student KD gain. Therefore, merely replacing ResNet with a larger frozen
backbone and reporting teacher accuracy would not close the central transfer
question.

DINOv2 is a distinct backbone/pretraining candidate, but it does not by itself
solve the known-vs-novel pretraining-overlap concern, and a known-only linear
probe cannot establish that its features preserve novel-class structure. The
seed-2190 CIFAR run is reserved for engineering replay only and must not be
reused as a performance split. At this audit, the repository contains no
unused split/teacher pair; the current availability audit remains in force.

## Decision and next-step gate

Do not download weights or train from this paper/model-card screen alone. If
the DINO candidate is revisited, first register a fresh known-only representation
probe on a new split (next unused seed `2191` only after verifying no concurrent
allocation). Compare a frozen DINOv2-S/14 linear probe against a frozen
ImageNet-ResNet-34 linear probe on the exact same known train/validation rows;
report model-specific preprocessing, class-balanced accuracy, overall accuracy,
NLL, calibration, feature geometry, checkpoint/source hashes, and runtime/memory.
Do not instantiate unknown/test datasets. A DINO pass may justify a separate
student-transfer protocol, but cannot select or tune a discovery method and
cannot support a novel-class claim. A transfer study must use its own fresh
split and an explicit CE/student control. Stop if checkpoint provenance,
known-only data isolation, or the predeclared comparison cannot be guaranteed.

This is a candidate screen and future gate, not a registered training protocol
or evidence that DINOv2 improves the project method.
