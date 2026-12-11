# DINO-v1 frozen-feature known-only teacher screen (2026-12-04)

## Question and interpretation

On one fresh CIFAR-100 semantic-hard 60/40 split, does an official DINO-v1
ViT-S/16 frozen-feature linear classifier provide a sufficiently strong
known-class teacher candidate to justify a separate student-transfer study,
compared with the existing ImageNet-1K ResNet-34 known-only teacher recipe?
This compares two complete model/preprocessing/training packages. It does not
isolate backbone architecture, reproduce CloSeR, or test novel-class transfer.

The protocol is restricted to Team A known-class teacher screening. No student
or KD arm, URD, unknown pool, test dataset, unknown/test labels, discovery,
threshold calibration, or hyperparameter search is allowed. Seed `2190`
remains engineering-only; stopped seeds `2189` and `2192` are not reused.

## Registered data and arms

- Create a new semantic-hard CIFAR-100 split with seed `2193` using the existing
  project split generator and taxonomy, only after this protocol is committed.
- Use exactly 27,000 known-train and 3,000 known-validation images in both arms.
  Build the known-only train partition from CIFAR-100's training partition;
  do not instantiate any test/unknown dataset or loader.
- Control: official ImageNet-1K torchvision ResNet-34 weights, full fine-tune,
  exact existing known-only teacher recipe: 64x64 CIFAR transform, batch 64,
  15 epochs, AdamW (`lr=0.001`, `weight_decay=0.0001`), `alpha_unc=0.1`,
  teacher EMA off, paired teacher loader RNG, known-validation accuracy
  checkpoint selection.
- Candidate: official DINO-v1 ViT-S/16 pretrained checkpoint pinned to DINO
  source commit `7c446df5b9f45747937fb0d72314eb9f7b66930a`; freeze all backbone
  parameters and train only a 384-to-60 linear head. Use the official DINO
  linear-evaluation preprocessing family: train `RandomResizedCrop(224)` and
  horizontal flip; validation resize-short-side 256 then center crop 224;
  ImageNet mean/std normalization. Train 100 epochs, batch 64, SGD with
  momentum 0.9, no weight decay, initial LR 0.025 (official `0.1 * 64/256`
  linear scaling), cosine decay to zero; select the best known-validation
  accuracy checkpoint. Fixed seed and dedicated loader RNG are required.

The single treatment is the model package above. Its constituents (pretrained
backbone, frozen versus full fine-tuning, input resolution/normalization, and
linear-head versus uncertainty-head recipe) differ together, so conclusions
must be phrased as a candidate-package screen. The DINO candidate is not the
paper's block-wise adapter CST implementation: the paper's official code link
was unavailable, and this experiment does not copy or claim to reproduce it.

## Preflight, provenance, and outputs

Before split generation or training:

1. Recheck that seed-2193 split, arm run directories, machine report, and
   protocol report do not already exist. Refuse to overwrite any.
2. Record SHA-256 for the split, both pretrained weight files, all selected
   checkpoints, and the pinned DINO source files. DINO ViT-S/16 checkpoint
   SHA-256 must equal
   `1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7`.
3. Re-run a strict pretrained load and finite synthetic-input forward on the
   target CUDA device, then validate known-only sample counts, exact class
   mapping and loader isolation. Check output-path absence and free GPU memory.
4. Persist the protocol JSON before generating the split, and store checkpoints
   and machine reports only under ignored `runs/` and `analysis/` paths.

The full DINO feature model has about 21.7M parameters, but is frozen during
candidate fitting; only the classifier head receives gradients. CIFAR's native
32x32 pixels are resized/cropped to 224x224, so the candidate's result is
conditional on this explicit low-resolution preprocessing choice.

## Frozen known-only audit and stop gate

Reload both selected checkpoints and evaluate the same deterministic
3,000 known-validation rows. Build retrieval banks only from the same 27,000
known-training rows. Report accuracy, NLL, normalized within-class cosine
distance, between/total scatter, macro same-label purity@5, and same-label
hit@5. Verify identical sample identities and mapped labels across arms.

Candidate passes only if every condition holds against the ResNet-34 control:

1. known-validation accuracy improves by at least 1.0 percentage point;
2. NLL is no more than 0.02 worse;
3. normalized within-class cosine distance regresses by no more than 0.02;
4. between/total scatter decreases by no more than 0.02;
5. macro purity@5 and hit@5 each regress by no more than 0.02.

These are conservative single-split screening gates, not confidence intervals.
Any failure stops this DINO candidate: no student/KD transfer, adapter or
hyperparameter variant, other backbone/weight sweep, or unknown/test
evaluation. Passing only permits a separately registered student-transfer
study on another fresh split; it does not demonstrate KD or discovery benefit.

## Run status at pause (2026-12-04)

The registered ResNet-34 control completed all 15 epochs and saved its selected
known-validation checkpoint (`best_epoch=7`, accuracy `0.6083`). The DINO
linear-head run was intentionally stopped after epoch 83 at the user's request;
its required 100-epoch schedule and the paired frozen audit are therefore
incomplete. Among the 83 completed validation epochs, the current best-accuracy
checkpoint is epoch 36 (`accuracy=0.8180`, training-loop validation
`NLL=5.5105`). This is an interim observation, not the registered final
checkpoint and not a promotion decision.

Partial local artifacts are retained under the ignored paths:

- `runs/team_a_dinov1_frozen_teacher_screen_20261204_s2193_resnet34/` — full
  ResNet control checkpoint, config, history, and split metadata.
- `runs/team_a_dinov1_frozen_teacher_screen_20261204_s2193_dinov1/` — best
  DINO linear-head checkpoint (selected at epoch 36) and completed-epoch
  history through epoch 83.

At pause, the DINO history SHA-256 is
`079369C15573F383896499D14C6B5AEE6C2019BC6B7DFE7F4E9A665504BF6D65`, its
retained best-head checkpoint SHA-256 is
`E5994EEE2D9A24B56D9D1C8814EB9429445F870824DE271F94E50A9B7A2442A2`, and no
machine audit report exists. No student, KD, unknown, test, or discovery
dataset/loader was created. Because optimizer/scheduler state was not
checkpointed, the 100-epoch run cannot be resumed exactly from the retained
best-head file. The updated runner will reject this existing DINO directory
because it has no complete-epoch resume state; do not restart on this split or
treat its partial checkpoint as a completed candidate.

## Recovery safeguard added after the interruption

The runner now atomically writes `latest_training_state.pt` after every
completed DINO epoch. It includes the latest head, SGD momentum state, cosine
scheduler state, best head/epoch, completed history, Python/NumPy/Torch CPU and
CUDA RNG states, and the training DataLoader generator state. A subsequent
`run` reuses a complete ResNet control and resumes DINO only when that state
file is present and its seed, split hash, class order, weight hash, and fixed
training configuration match. Partial control directories and DINO directories
without a complete-epoch state are rejected rather than overwritten. The
recovery path has unit coverage for RNG-stream round-trip, but has not yet been
exercised by an interrupted CIFAR run.

This safeguard does not retroactively recover the original seed-2193 run: it
has no `latest_training_state.pt`, so that run remains incomplete and must not
be resumed from the retained epoch-36 best-head weights. Any new screen or
restart still needs its own fresh split and pre-run registration.

## Source record

- DINO paper: <https://arxiv.org/abs/2104.14294>
- Official repository: <https://github.com/facebookresearch/dino>
- Source commit: `7c446df5b9f45747937fb0d72314eb9f7b66930a`
- Official ViT-S/16 weights:
  <https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth>
- Checkpoint SHA-256: `1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7`
- Pinned source SHA-256 values are recorded in the accompanying experiment log.
- DINO repository code license: Apache-2.0. No separate weight license
  statement was located in the inspected official metadata; no redistribution
  claim is made.
