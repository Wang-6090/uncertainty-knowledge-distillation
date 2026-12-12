# iBOT ViT-S/16 candidate eligibility audit (2026-12-05)

## Question and scope

After locating an official iBOT ViT-S/16 checkpoint, this audit decides
whether to start a new known-only CIFAR-100 teacher screen. It is a protocol
and provenance review only: no split was generated, no CIFAR data were loaded,
and no training or unknown/test evaluation was run.

## Candidate evidence

- Official project: [bytedance/ibot](https://github.com/bytedance/ibot), source
  commit `da316d82636a7a7356835ef224b13d5f3ace0489` (Apache-2.0 repository).
- The checkpoint is an ImageNet-1K-pretrained ViT-S/16 with 21M parameters.
  Its masked-patch-token self-distillation objective is a genuine pretraining
  objective difference from DINO-v1's global image-level self-distillation;
  it is not a DINO temperature, adapter, or head hyperparameter variant.
- Downloaded local checkpoint:
  `C:\Users\13520\.cache\torch\hub\checkpoints\ibot_vits16_checkpoint_teacher.pth`
  (86,710,517 bytes), SHA-256
  `58BA95F2B14298C76C3DF0A24B77189714AA8076501BFF325107F28A9697A4B8`.
  The local DINO ViT-S/16 implementation loaded all matching tensors strictly;
  a synthetic 224x224 forward and linear-head backward were finite. These are
  implementation checks only, not a teacher-quality result.
- No CIFAR-100 retrieval source is documented in the inspected iBOT
  ImageNet-1K pretraining description. This is weaker evidence than a per-image
  pretraining manifest and cannot prove absence of exact or near duplicates.
  The repository license is known; a separate checkpoint-weight license was
  not located, so the file is retained locally for research and is not
  redistributed.

## De-duplication and protocol boundary

iBOT has a scientifically distinct pretraining objective, so it is a
reasonable literature candidate in isolation. However, the only implemented
evaluation path currently available is the same ViT-S/16 frozen linear-probe
package screen just completed for DINO-v1. That registered DINO screen failed
three of six predeclared gates (NLL, within-class distance, and global
between/total scatter) and explicitly stops further adapter, hyperparameter,
backbone, or weight sweeps. Substituting a second checkpoint into the same
architecture/package screen immediately after that failure would be a weight
screen in the prohibited follow-up family, even though the pretraining
objective differs. A new seed alone would not resolve that protocol conflict.

## Decision

Do not generate seed 2195, implement an iBOT runner, or train iBOT under the
current Team A screen. Keep the checkpoint as a locally verified research
asset, not as a qualified teacher. Reconsider only under a separately
coordinated research question that does not treat the run as a rescue/sweep of
the failed DINO screen and that registers its own data, license, contamination,
control, and stopping gates before creating a split.

This decision is not evidence that iBOT features are poor, and no existing
DINO result or stop decision is changed.
