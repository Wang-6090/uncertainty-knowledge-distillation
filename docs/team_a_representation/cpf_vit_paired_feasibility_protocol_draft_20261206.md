# CPF ViT paired feasibility protocol draft (2026-12-06)

## Status and scope

This is an implementation/experiment contract draft, not a registration or
authorization to train on CIFAR-100. It follows the successful synthetic
checkpoint/optimizer dry-run. The objective is to make the next research step
reproducible without connecting a ViT model to the production `UKDNet` or
trainer.

## What has now been checked

- Official DINO source revision:
  `facebookresearch/dino:7c446df5b9f45747937fb0d72314eb9f7b66930a`.
- Official ViT-B/16 checkpoint: 343,242,485 bytes, locally computed SHA-256
  `bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e`.
  No independent upstream checksum was found, so this is an identity record,
  not a third-party integrity attestation.
- The upstream CPF SimGCD model reads the final DINO layer, separates CLS and
  patch tokens, applies CPF to patches, then forms `CLS + mean(refined patches)`.
  Its CIFAR-100 launcher sets ViT-B/16 at 224px, 200 epochs, batch size 128,
  `grad_from_block=11`, SGD `lr=0.1`, momentum `0.9`, weight decay `5e-5`,
  cosine scheduling, and CPF `M=16`, `H=16`, MLP ratio `2.0`, prior/data logit
  scales `1.0/0.01`, residual scale `0.1`.
- New isolated adapter:
  `novel_discovery/cpf_vit_adapter.py`. It accepts an injected DINO-like
  backbone, implements the upstream `CLS + mean(patches)` readout, and can
  enable/disable only the CPF patch transformation. The no-CPF control uses
  exactly the same readout, so this pair isolates CPF from the additional
  patch-pooling change relative to vanilla SimGCD. It supports the official
  last-block fine-tuning convention but implements no GCD loss or data path.
- Cache-only optimizer dry-run:
  `scripts/dryrun_cpf_dinov1_optimizer.py --device cuda --batch-size 2`.
- Isolated loss composition:
  `novel_discovery/simgcd_objective.py` reuses existing repository NT-Xent and
  supervised-contrastive primitives, adding the upstream cross-view
  self-distillation and mean-entropy terms. A direct-formula test checks the
  weighted objective; teacher logits are the detached current-student logits,
  not an EMA teacher.
- Local-overlap audit: repository `train_student` has known-label SupCon,
  paired-view consistency and teacher KD, while discovery exposes NT-Xent;
  these primitives overlap but their combination is not CPF's SimGCD objective.
  Reuse is therefore limited to the verified NT-Xent/SupCon components; do not
  switch on a similar-looking bundle of existing CLI loss flags.
- Cache-only two-view optimizer dry-run:
  `scripts/dryrun_cpf_dinov1_optimizer.py --device cuda --batch-size 2`.
  It uses two synthetic noise-perturbed views per fake image, the real pinned
  DINO checkpoint, CPF, the upstream three-layer DINOHead shape, the two-view
  SimGCD loss composition, and one SGD momentum step. Result: `[4,768]` global
  features, `[4,256]` projections, `[4,100]` logits, 41,222,915 trainable
  parameters, 55 initialized optimizer-state tensors, finite components,
  gradients and update; the same actual DINO backbone in the no-CPF control
  also returned finite `[4,768]` features. On the final repeated run, peak CUDA
  allocated was `1,009,869,824` bytes (`0.940 GiB`) and reserved was
  `1,124,073,472` bytes (`1.047 GiB`). This remains a
  synthetic single step: the two views are only small Gaussian perturbations,
  not the CPF augmentation loader; scheduler/resume/evaluation are absent. It
  does not establish that official batch size 128 fits.

## Proposed paired design (not yet registered)

### Arms and controlled change

1. **Matched ViT control:** pinned DINOv1 ViT-B/16; same final-layer token
   extraction; global feature `CLS + mean(raw patches)`; the shared SimGCD
   head/objective and optimizer configuration.
2. **ViT + CPF:** same initialization, token extraction, readout, head,
   objective, optimizer and data roles; only replace raw patches with CPF-refined
   patches before the mean.
3. Keep vanilla CLS-only SimGCD as a secondary historical reference if budget
   permits; it is not the causal comparator for CPF because it changes pooling
   as well as adding the CPF transformation.

Use upstream defaults as the starting point, but do not call a run a faithful
reproduction until the exact two-view objective, label roles, learning-rate
schedule and initialization behavior have been ported and tested. Do not map
this adapter into `train_student`: that command uses the repository's CNN
feature/checkpoint/optimizer contract.

### Class-count assumption that must be made explicit

At the pinned CPF SimGCD source, the DINO head output dimension is set to
`num_labeled_classes + num_unlabeled_classes`, derived from the benchmark class
split. The repository's downstream discovery pipeline instead supports
candidate generation followed by Auto-K and does not require a known total
class count. A faithful SimGCD run therefore tests CPF under a total-class-count
prior and is not a drop-in comparison with the existing K-free CNN workflow.
For the paired CPF/no-CPF comparison this prior is held identical across arms;
the claim must be scoped to known-K SimGCD unless a separately justified
K-free objective is designed. Do not silently infer/insert the number of
unknown classes into the existing discovery path.

### Data roles and evaluation lock

- No existing split, checkpoint-selection monitor, CIFAR-100 test score, or
  candidate-pool result may influence CPF hyperparameters.
- Before any data run, generate and hash an unused class split; make the known
  labeled and mixed unlabeled training roles explicit and keep novel labels
  unavailable to the optimizer, selectors, and threshold fitting.
- Freeze all model/checkpoint choices and any detector calibration on known-only
  roles before opening final evaluation labels. Candidate generation and
  candidate clustering must be recorded as separate stages.
- Primary downstream endpoint proposal: candidate-only novel-cluster NMI from
  the frozen detector + fixed Auto-K clustering pipeline. The CPF-vs-matched
  control paired difference is the sole primary comparison. Candidate purity,
  unknown recall, Auto-K error and ACC/ARI are guard/secondary metrics and may
  not replace the primary endpoint after results are observed.
- Provisional replication gate: positive paired primary difference on two
  independently generated class splits, with no collapse of candidate recall
  or Auto-K validity. Exact numerical non-inferiority margins, test-source
  independence, and CI/reporting method remain unresolved; do not train until
  these are fixed in a final dated protocol.

## Remaining pre-training gates

1. Port and test the exact upstream two-view augmentation/data-role loader,
   optimizer/scheduler resume, and checkpoint contract in an isolated runner;
   current adapter/objective are feature/loss primitives, not that runner. Do
   not change the default trainer.
2. Stress-test feasible microbatch sizes with the exact two-view augmentation
   and objective; compare with upstream batch 128. No gradient accumulation or
   batch-size substitution without explicit protocol amendment because
   contrastive batch composition changes.
3. Resolve the clean evaluation source: CIFAR-100 test examples have already
   appeared in other local split analyses. Either designate the first CPF
   result exploratory only, or identify an independent benchmark/test source
   before describing the result as confirmatory.
4. Finalize the primary endpoint threshold/margin, resolve the known-K versus
   K-free scope, class-split generator and hashes, known-only
   selection/calibration/monitor roles, stop rule, compute budget, and
   checkpoint retention policy.

Until all gates pass, no fresh split, CIFAR access, formal training, default
configuration change, commit, or push. The existing CNN runs remain untouched.

## Artifacts and checks

- Adapter: `novel_discovery/cpf_vit_adapter.py`
- Adapter tests: `tests/test_cpf_vit_adapter.py`
- Isolated SimGCD objective: `novel_discovery/simgcd_objective.py`
- Objective tests: `tests/test_simgcd_objective.py`
- Cache-only SGD dry-run: `scripts/dryrun_cpf_dinov1_optimizer.py`
- CPF token primitive: `novel_discovery/compositional_primitive_field.py`
- Candidate audit: `docs/team_a_representation/cpf_gcd_candidate_feasibility_screen_20261206.md`
- Focused test command: `python -m pytest tests/test_simgcd_objective.py tests/test_cpf_vit_adapter.py tests/test_compositional_primitive_field.py -q` (`36 passed`)

All executable checks use synthetic tensors/labels only; no dataset was opened.

## Upstream data-role, sampler, and checkpoint audit (2026-12-07)

At commit `e2e54c0677584483f6039bc9ac32ddd6b7d0211e`, a read-only audit of
`CPF_SimGCD/data/cifar.py`, `data/data_utils.py`, `data/get_datasets.py`, and
`train.py` found several details that must not be copied blindly into a
confirmatory local runner:

- The CIFAR-100 launcher uses the fixed class partition `range(80)` known and
  `range(80, 100)` novel (80/20), not a newly sampled class split. With
  `prop_train_labels=0.5`, the 40,000 known-class training images are split
  into 20,000 labeled and 20,000 unlabeled; all 10,000 novel-class training
  images are also unlabeled. The mixed unlabeled source therefore has 30,000
  rows. This is not the local semantic-hard 60/40 protocol.
- The dataset function seeds NumPy from its `seed` argument, but
  `subsample_instances()` immediately resets the global NumPy seed to `0`.
  Thus the labeled-instance subset is not controlled by the advertised seed.
  `get_train_val_indices()` creates a per-class validation subset, but the
  production call sets `split_train_val=False`, so this validation subset is
  discarded and all selected labeled examples remain in training.
- `WeightedRandomSampler` uses weights `1` for labeled-source rows and
  `labelled_len/unlabelled_len` for unlabeled-source rows, with
  `num_samples=len(merged_dataset)` and default replacement. For the default
  CIFAR-100 sizes this gives equal *expected source mass* (about 25k draws per
  source in a 50k-draw epoch), not uniform sampling over unique examples; the
  expected per-row multiplicities differ (about 1.25 labeled and 0.83
  unlabeled draws). The loader then drops the final incomplete batch. Any
  local port must state whether it preserves this sampling policy or uses a
  different, predeclared known/unlabeled batch composition.
- The upstream training loop evaluates the labels of the entire unlabeled
  training source after every epoch (`test()` returns all/old/new accuracy)
  and logs those metrics. The shown loop does not use them to select a
  checkpoint, but this is still an oracle diagnostic path and is incompatible
  with the local sealed-label rule. A local confirmatory runner must not
  materialize or log novel labels during training; use only an explicitly
  permitted known-only monitor, and keep final labels sealed until all choices
  are frozen.
- The shown loop writes `{model, optimizer, epoch}` to one path each epoch,
  after stepping a `CosineAnnealingLR`; it does not persist scheduler/scaler,
  RNG, sampler/generator, or resolved config state, and the loop has no
  checkpoint-resume path. This is a last-epoch overwrite, not a best-checkpoint
  policy or faithful interruption recovery. A local runner must define
  atomic checkpointing, full optimizer/scheduler/scaler/RNG/config state,
  resume semantics, and a validation-only selection rule before training.
- The unlabeled objective receives class-label tensors alongside the labeled
  mask. Although the shown supervised CE/SupCon terms mask to labeled rows,
  carrying novel ground-truth labels through the training batch creates an
  avoidable leakage surface. A safer port should return a sentinel/hidden
  target for unlabeled rows and test that loss code never consumes it.

These are implementation/protocol caveats, not claims that the upstream
published result is invalid: its benchmark split and label-aware diagnostics
are part of that codebase's evaluation convention. They do mean that a
faithful upstream reproduction and a local sealed-label confirmatory study
are distinct protocols. No split, CIFAR file, label, or checkpoint was opened
for this audit; it relied on pinned source text only.

## Updated synthetic transform/optimizer dry-run (2026-12-07)

The previously recorded Gaussian-perturbation smoke test was superseded for
augmentation validation by the cache-only runner's pinned upstream two-view
transform (`Resize(256, bicubic)`, independent `RandomCrop(224)`, horizontal
flip, upstream default `ColorJitter()` with all jitter magnitudes disabled,
tensor conversion, ImageNet normalization). The current run still starts from
deterministic synthetic 32x32 RGB images and does not instantiate a dataset.
Focused tests passed (`27 passed` across CPF view, adapter, primitive-field
tests). On the local CUDA GPU, batch size 2 (four 224x224 views after
concatenation) completed finite forward/backward and an SGD momentum update;
feature/projection/logit shapes were `[4,768]`, `[4,256]`, and `[4,100]`, with
41,222,915 trainable parameters, 55 optimizer-state tensors, loss `5.2537`,
peak allocated memory `1,007,772,672` bytes and reserved memory
`1,124,073,472` bytes. The DINO source/checkpoint hashes matched the pinned
local cache. A deprecation warning from PyTorch's legacy `weight_norm` helper
is non-fatal and does not affect this isolated diagnostic.

This remains one synthetic step and is not evidence of data-loader behavior,
full-run memory/throughput, exact upstream training fidelity, or CPF benefit.
No CIFAR/split access, training run, default trainer change, commit, or push.

### Synthetic batch-size memory probe (2026-12-07)

Using the same cache-only runner, exact 224px paired transform, objective,
trainable model, and one optimizer step, synthetic underlying batch sizes 4,
8, 16, 32, and 64 all completed with finite losses/gradients/updates. Peak
allocated/reserved CUDA memory was respectively `0.943/1.031`,
`0.953/1.170`, `1.204/1.396`, `1.884/2.113`, and `3.258/3.682 GiB` (binary
GiB). The sizes denote source images per view; model input rows are twice the
reported size. This non-linear observed memory curve includes fixed model and
optimizer state and is only a one-step synthetic measurement; it must not be
linearly extrapolated as a guaranteed full-run capacity. Official batch 128
was not attempted: at audit time the 8-GiB device had about 6.8 GiB free, while
the 64-point probe reserved 3.68 GiB and a 128 run needs substantial safety
headroom for allocator/workspace variance. This is a resource caution, not a
claim that batch 128 cannot fit. Gradient accumulation was not used because it
would not preserve the cross-view contrastive batch composition.

### Gate decision

The transform and optimizer smoke-test gate passes. The runner/data-role gate
does **not** pass: no isolated experiment runner yet enforces sealed unlabeled
targets, a declared class-split generator, matched roles, leakage-free
monitoring, resumable state, and frozen downstream endpoint. Do not proceed to
a data-backed CPF run until those gaps and the clean evaluation source,
known-K/K-free claim scope, numerical pass margins, and compute budget are
closed in a final dated protocol. Existing CNN experiments remain untouched.
