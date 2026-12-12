# CPF-GCD candidate feasibility screen (2026-12-06)

## Question and boundary

After the seed-2202 Born-Again end-to-end result failed to improve candidate-only
clustering, determine whether there is an independently motivated next method
that does not repeat the existing teacher/KD search. This is a literature,
source, and local-interface audit only. It did not modify model code, load a
checkpoint, construct a new split, evaluate data, or train.

## Candidates reviewed

### Compositional Primitive Fields (CPF-GCD)

Dai et al., *Identifying Latent Concepts and Structures for Generalized
Category Discovery*, arXiv:2607.00620, accepted by ICML 2026:
<https://arxiv.org/abs/2607.00620>.

The paper's mechanism is a low-rank compositional organizer over patch tokens:
learnable image-conditioned visual primitives interact with patch tokens, and
the resulting primitive assignment rewrites the representation before the
existing discovery head. This signal is distinct from the repository's
teacher logits, uncertainty weights, class centers, and feature/relationship
distillation. The official repository advertises a SimGCD integration and a
CIFAR-100 run script:
<https://github.com/Michael-McQueen/CPF>.

Source inspection found `CompositionalPrimitiveField.forward(x_patch)` expects
`[B, N, D]` non-CLS patch tokens. The official SimGCD wrapper obtains tokens
through `backbone.get_intermediate_layers(..., n=1)`, sends patch tokens through
CPF, and then forms a global feature from the CLS token and mean refined patch
token. Its CIFAR-100 script loads `facebookresearch/dino:dino_vitb16`, fixes
input size to 224, trains for 200 epochs, and uses 16 primitives/heads inside
the SimGCD objective (known SupCon plus unlabeled contrastive/distillation
terms). Thus the paper is relevant to CIFAR-100 and supplies an implementation
reference, but its DINOv1 token backbone, resolution, objective, split usage,
and horizon are not directly interchangeable with our current runs.

### Dual-Space Spectral Routing

Liu et al., *When Recognition Meets Discovery: Learning Need Not Be Entangled
in One Representation Space*, arXiv:2611.28092:
<https://arxiv.org/abs/2611.28092>.

This is also mechanism-distinct: online SVD routes supervised recognition and
unsupervised discovery to complementary leading/residual subspaces, with a
dual-space novelty signal for relation aggregation. The existing local screen
already reviewed its full-text claims and recorded that the residual-space,
mixed-pool, and relation-aggregation components are discovery-stage mechanisms.
The paper says code will be released; an exact-title GitHub repository was not
located during this screen. Do not repeat its prior paper review or implement
it until the official source and local discovery-stage coverage are checked.

### SubViT

Zhu et al., *Subtoken Vision Transformer for Fine-grained Recognition*,
arXiv:2607.09086: <https://arxiv.org/abs/2607.09086>.

SubViT selectively subdivides discriminative ViT patches. It includes GCD
results, but its reported benchmarks are CUB, FGVC-Aircraft, and Stanford Cars;
the linked GitHub repository had no published files at the time of this audit.
It is less directly actionable for the current CIFAR-100 semantic-hard protocol
than CPF and is not selected for the next implementation screen.

## Local implementation fit

- `novel_discovery.models.ResNetBackbone` supports ResNet-18/34/50 and returns
  globally pooled `[B, D]` features. The other implemented backbone is
  MobileNetV3-Small, also globally pooled. There is no ViT token-extraction or
  DINOv2 model adapter.
- Current registered CIFAR experiments use 64-pixel inputs; the CPF reference
  uses a pretrained ViT patch-token interface and its CIFAR-100 script is a
  200-epoch ImageNet-transform run. Replacing only the model block would still
  confound CPF with backbone, pretraining, resolution, transform, and training
  horizon unless a matched ViT-without-CPF control is built.
- The local Torch cache contains torchvision ResNet-18/34/50 and
  MobileNetV3-Small weights, but no DINOv1/ViT checkpoint. The active Python
  environment reports Torch 2.14.0+cu126, torchvision 0.29.0+cu126, and an
  NVIDIA GeForce RTX 4060 Laptop GPU. The paper's listed SimGCD requirements
  pin Torch 1.10/torchvision 0.11.1, so the reference environment is not the
  local environment; compatibility must be tested rather than assumed.
- `train.py` already has mixed-pool discovery modes, but its model factory and
  saved-checkpoint metadata currently assume the supported CNN feature
  interfaces. A CPF implementation would need a ViT model adapter, token-shape
  and checkpoint-provenance checks, plus a matched no-CPF ViT baseline. The
  mixed-pool data path does not by itself make the CPF method a faithful
  reproduction.
- The repository exposes an MIT license file inside `CPF_SimGCD/`, whose
  README says that subproject is MIT-licensed and whose copyright notice
  identifies the upstream SimGCD authors. The separately advertised standalone
  `CPF/cpf_module/` has no adjacent license file in the inspected tree. Do not
  copy the module into this repository until its license scope is verified.
  Independent implementation from the paper remains an option, with
  attribution and a later legal review.

## Decision

CPF passes the *method novelty and dataset relevance* screen and is the best
candidate among the three reviewed for a next feasibility stage. It does not
yet pass the local *faithful implementation and fair-comparison* gate. Do not
start a performance run, download a large external checkpoint, alter the
current default model, or use seed-2202 test metrics to tune it.

The next low-risk stage is an implementation feasibility dry-run, still without
training:

1. Verify the official repository's code/license scope and exact backbone,
   checkpoint source/hash, input normalization, and CIFAR-100 split protocol.
2. Trace local model construction, checkpoint serialization/loading, training
   feature/logit contracts, and discovery feature extraction to enumerate the
   minimum ViT adapter surfaces.
3. If a provenance-compatible public ViT checkpoint is usable, write a separate
   isolated prototype or adapter test using synthetic tensors only. Assert
   `[B,N,D]` handling, finite forward/backward, classifier output shape,
   checkpoint round-trip, and memory on the target resolution. Do not import or
   edit the main runner until this passes.
4. Before any data run, freeze a matched `ViT baseline` vs `ViT+CPF` comparison,
   one primary candidate-only clustering endpoint, data-role protocol, compute
   budget, and stop rule. Keep the existing CNN baseline as a contextual
   reference, not as the only comparator.

If obtaining/using a compatible pretrained ViT or building a matched baseline
is infeasible, record no-go rather than substituting a CNN feature map and
calling it a CPF reproduction.

## Sources and access date

- arXiv abstracts and HTML full text for the three papers above.
- CPF official repository README, `cpf_module/cpf.py`, `model.py`, CIFAR-100
  run script, `train.py`, requirements, repository tree, and license file at
  repository commit `e2e54c0677584483f6039bc9ac32ddd6b7d0211e`.
- Local `novel_discovery/models.py`, `train.py`, `README.md`, requirements,
  Torch cache inventory, and the seed-2202 protocol.
- DINO official repository metadata and README at commit
  `7c446df5b9f45747937fb0d72314eb9f7b66930a` (Apache-2.0 repository license;
  pretrained ViT-B/16 weights are publicly listed).
- Accessed 2026-12-06. No upstream source file was copied or executed.

## Execution record

- Git branch/worktree state was inspected and existing dirty/untracked changes
  were preserved.
- Added a standalone, reference-informed token module at
  `novel_discovery/compositional_primitive_field.py`; it is not connected to
  `UKDNet`, a trainer, or discovery. Added focused synthetic tests at
  `tests/test_compositional_primitive_field.py`.
- The first test run exposed an incorrect test assumption about the normalization
  axis of the data assignment. Checked it against the method implementation,
  corrected the assertion (not the module formula), and reran successfully.
- Focused tests: `14 passed`; Python compilation passed. On the local RTX 4060,
  a random-weight torchvision ViT-B/16 at 224px first produced 196 patch tokens
  of dimension 768; ViT encoder + CPF + 100-way synthetic classifier completed
  a finite forward/backward for batch 2, with peak allocated CUDA memory of
  `0.999 GiB`.
- Then loaded the pinned official DINOv1 source at
  `facebookresearch/dino:7c446df5b9f45747937fb0d72314eb9f7b66930a` with its
  published `dino_vitb16` pretrained entrypoint. At this revision,
  `hubconf.py` points to the official `dl.fbaipublicfiles.com/dino/` checkpoint
  URL and loads the state dict with `strict=True`. The cached checkpoint is
  `C:\Users\13520\.cache\torch\hub\checkpoints\dino_vitbase16_pretrain.pth`,
  343,242,485 bytes, SHA-256
  `bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e`.
  With synthetic `[2,3,224,224]` input, the official model returned
  `[2,197,768]` tokens (CLS plus 196 patches); CPF + 100-way synthetic head
  completed finite forward/backward, CPF parameter gradients were finite, and
  peak allocated CUDA memory was `0.992 GiB`. The hash is a locally computed
  identity record; it was not compared against an independently published
  upstream checksum.
- No dataset/split was loaded or generated, and no training/evaluation,
  checkpoint mutation, commit, or push was performed. These checks establish
  official-checkpoint loading, token/API compatibility, basic backward
  viability, and approximate activation memory only; they do not prove training
  throughput, full optimizer-state memory, or method benefit.
- Result: CPF remains a conditional candidate for architecture integration,
  not an approved experiment or a claimed improvement. Before data use, verify
  the DINOv1 weight provenance and build a matched ViT baseline; preserve the
  existing CNN workflow unchanged.

## Post-checkpoint integration gate

The actual pinned DINOv1 ViT-B/16 checkpoint passed the synthetic interface
check above, but this does **not** make CPF a drop-in for the repository trainer.
The integration audit found:

- `UKDNet` currently constructs only ResNet variants or MobileNetV3-Small.
  `--backbone` is passed through to that factory; a ViT name would fall into
  `ResNetBackbone` and fail as unsupported.
- Trainer code expects the UKD model's dictionary output and CNN-specific
  encoder/optimizer grouping conventions. The DINO hub model returns token
  sequences; CPF needs patch tokens and a specified CLS/patch readout. Adapting
  only `forward()` would not establish correct feature access, optimizer groups,
  checkpoint resume, or discovery compatibility.
- CIFAR transform infrastructure can resize to 224, but its current CIFAR
  profile uses CIFAR statistics and CIFAR-style crop; the official CPF recipe
  is not automatically reproduced by selecting `--image-size 224`. Both arms
  must receive identical, explicitly recorded transforms, and any departure
  from the upstream recipe must be justified before training.

Decision: the checkpoint/API feasibility gate passes; trainer integration and
performance eligibility remain pending. Do not patch `UKDNet` or change the
default backbone yet. The next safe stage is to register an isolated ViT
experiment contract and a non-training interface prototype. It must specify a
paired no-CPF ViT baseline with the same DINO checkpoint, input transforms,
readout, classifier/objective, optimizer policy, epochs, and data roles; only
the CPF transformation should differ. It also needs a fresh split, a single
primary downstream GCD endpoint/pass rule, and explicit candidate-generation
and clustering roles. No current used test corpus or inspected monitor should
be reused to choose the method. Only after the isolated contract and memory/
optimizer dry-run pass should any data-backed training be considered.

The non-training adapter and paired protocol draft have since been implemented
and smoke-tested; see
[`cpf_vit_paired_feasibility_protocol_draft_20261206.md`](cpf_vit_paired_feasibility_protocol_draft_20261206.md).
The remaining data/objective/evaluation gates are still open.
