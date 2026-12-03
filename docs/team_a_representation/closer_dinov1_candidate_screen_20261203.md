# CloSeR and DINO-v1 Team A candidate screen (2026-12-03)

## Question and boundary

This screen asks whether CloSeR contains a useful, independently testable
known-only teacher idea for Team A, and whether its DINO-v1 foundation-model
choice is sufficiently auditable to justify a fresh teacher-quality screen.
This is a literature, source-access, and environment preflight only. No split
was generated, no CIFAR labels were read for this screen, no model weights
were downloaded successfully, and no training or unknown/test evaluation was
run.

## CloSeR method and Team A fit

Liu et al., *CloSeR: Unified Relational Distillation from Closed-Set Teachers
for Category Discovery*, arXiv:2608.25692v1 (submitted 2026-08-26; the project
page identifies ECCV 2026), separates two stages:

1. Closed-Set Transfer (CST) inserts lightweight block-wise adapters into a
   frozen pretrained ViT and learns cosine prototypes with labeled known data
   and cross entropy. This teacher-fitting stage is compatible with a narrow
   Team A known-only teacher-quality question.
2. Unified Relational Distillation (URD) transfers sample-to-known-prototype
   and sample-to-sample relations to a GCD student trained on a mixed labeled
   and unlabeled pool. The latter stage depends on discovery data/objectives
   and is outside this Team A screen; its reported end-to-end gains cannot be
   attributed to CST alone.

The paper evaluates DINO ViT-B/16 and DINOv2 ViT-B/14; its CIFAR-100 numbers
are results for the full GCD pipeline. The implementation section reports
30 CST epochs for generic datasets (including CIFAR-100), while the adapter
diagnostic is reported on fine-grained datasets. This is motivation, not
evidence that a Team A teacher-only intervention improves our known-class
geometry or transfers to novel classes.

The project page's Code link points to
<https://github.com/Visual-AI/CloSeR>, which returned HTTP 404 through both
the project link and GitHub API during this review. No accessible official
implementation or auditable code license was found. The arXiv paper lists
CC BY-NC-SA 4.0. Do not copy or port unavailable code, and do not describe a
locally authored adapter as a CloSeR reproduction.

## DINO-v1 source and pretraining audit

The official DINO repository is
<https://github.com/facebookresearch/dino>; its README links the ViT-S/16
backbone checkpoint at
<https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth>
and its architecture/training arguments. The weight endpoint returned HTTP
200 and a content length of 86,710,517 bytes. The official ViT-S/16 arguments
report `arch=vit_small`, `patch_size=16`, 800 pretraining epochs, and
ImageNet-style DINO training; the repository's documented training command
uses an ImageNet data path. The repository source is Apache-2.0. The checkpoint
page does not expose a separate weight license statement in the inspected
metadata, so this review records the source and does not make a broader legal
claim about redistribution.

Unlike DINOv2's documented retrieval of CIFAR-100-related web pretraining
images (see `dinov2_teacher_candidate_screen_20261203.md`), DINO-v1's official
recipe identifies ImageNet rather than CIFAR-100 retrieval. This removes that
specific known contamination flag, but there is no per-image manifest here to
prove absence of exact/near-duplicate CIFAR images. Its image-source risk is
therefore treated as comparable in scope to the repository's existing
ImageNet-1K-pretrained ResNet teachers, not as proven overlap-free. A DINO-v1
result would also change the backbone, pretraining objective, and CIFAR image
preprocessing together; it must be interpreted as a model/preprocessing
package comparison, not an isolated architecture effect.

## Local feasibility and unresolved preflight

The current environment has PyTorch 2.14.0+cu126, torchvision 0.29.0+cu126,
an RTX 4060 Laptop GPU with about 7.44 GB free at inspection, local CIFAR-100
train data, and no `timm` or `transformers` package. The official DINO code was
pinned for inspection to commit
`7c446df5b9f45747937fb0d72314eb9f7b66930a` (2023-04-27).

A synthetic-input `torch.hub.load` smoke test did not finish within about 90
seconds. A direct codeload attempt also stalled at a partial source archive and
was interrupted. No model was instantiated and the public DINO weight file
was not downloaded. This is an unresolved source-loading/network preflight,
not evidence of model incompatibility or a failed experimental result. The
git working tree remained unchanged. Existing unrelated checkpoint/cache
files were left untouched.

## Decision and next gate

CloSeR's CST stage is conceptually in scope, but the paper's URD is not. DINO-v1
is a plausible, distinct frozen-feature teacher candidate under the same
ImageNet-pretraining exposure boundary as existing ResNet teachers, but it is
not yet eligible for a training run. First make pinned source and official
weights available through a verifiable cache path; record the weight SHA-256;
instantiate the model from that pinned code; then pass a synthetic forward and
backward/memory smoke test without touching CIFAR. If that preflight passes,
register a fresh-split, known-only teacher screen before creating the split or
fitting either arm. The next unused candidate seed appears to be `2193`, but it
is not reserved by this literature screen. Keep seed `2190` engineering-only,
do not reuse stopped seeds `2189`/`2192`, and do not build a student, run URD,
or construct unknown/test data as part of the teacher screen.

## Sources

- CloSeR paper: <https://arxiv.org/abs/2608.25692v1>
- CloSeR project/code link: <https://visual-ai.github.io/closer/>
- DINO paper: <https://arxiv.org/abs/2104.14294>
- DINO official repository and license: <https://github.com/facebookresearch/dino>
- DINO ViT-S/16 checkpoint and training arguments: the URLs above.
- DINOv2 pretraining-data screen: `dinov2_teacher_candidate_screen_20261203.md`.
