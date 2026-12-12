# Born-Again CE student-teacher known-only transfer screen (seed 2198)

## Registration and question

Registered before split generation or model fitting. This single-split screen asks whether a frozen first-generation (G0) known-only CE ResNet-18 can teach a second-generation (G1) same-architecture student without the CE-relative probability-quality regression repeatedly observed with the current ResNet-34 EMA teacher. It tests a teacher-source change, not a new uncertainty weighting, discovery method, or population-level effect.

Literature motivation: Furlanello et al., *Born Again Neural Networks*, ICML 2018 ([arXiv:1805.04770](https://arxiv.org/abs/1805.04770)). That paper's closed-set CIFAR results motivate the experiment only; they do not predict results for semantic-hard 60-class training or GCD.

## Split and data roles

- CIFAR-100 semantic-hard 60/40 split, seed `2198`, generated only after this registration. Use the semantic-hard file, not its sibling split variants. Verify split schema/hash, 60/40 disjoint classes, exactly 3 known / 2 novel fine classes per coarse superclass, and no duplicate known-class set against all existing semantic-hard files. If seed 2198 is invalid or duplicates a prior known set, stop; do not search for a favorable seed under this registration.
- Restrict every model/data loader to known-class images from the CIFAR-100 **training** source. Within each known class, assign `450/25/25` images to train/selection/sealed monitor (`27,000/1,500/1,500` total) with the existing deterministic `split_known_train_selection_monitor_indices` helper. Record ordered source-key hashes for all roles and require exact identity across G0 and both G1 arms.
- G0/G1 fitting uses train only. Each best checkpoint is selected only by known top-1 accuracy on the shared selection role. Sealed monitor remains inaccessible until G0, G1-CE, and G1-KD have all completed and their checkpoints/configs/hashes are frozen.
- Never construct or iterate CIFAR test, unknown-class, discovery-pool, or cluster-label datasets. Known labels are used for CE fitting, checkpoint selection, and the predeclared known-only evaluation metrics only.

## Fixed models, recipes, and arms

All arms use ResNet-18, CIFAR-100 known classes, ImageNet-1K pretrained initialization, 64-pixel CIFAR transform, batch size 64, `num_workers=0`, AdamW (`lr=0.001`, `weight_decay=0.0001`), four epochs, known-accuracy checkpoint selection, `freeze_bn_stats=true`, `proj_dim=128`, dropout `0.2`, no rejection/structure branch, and the same cached torchvision pretrained-weight file/hash. Any non-CE teacher auxiliary term must be explicitly zero in the effective config; in particular `alpha_unc=0` and `alpha_supcon=0` (the latter is nonzero by parser default unless overridden). All other numeric teacher/student `alpha_*` values are zero except the registered student KD term.

| Arm | Training entry | Objective | Role |
|---|---|---|---|
| `g0_ce_teacher` | `train_teacher` with known-only teacher data | hard-label CE only (`alpha_unc=0`, `alpha_supcon=0`, all other auxiliary alphas `0`, EMA disabled) | Frozen G0 teacher for both G1 arms |
| `g1_ce_only` | `train_student` with G0 checkpoint loaded but `alpha_kd=0` | hard-label CE only | Matched G1 control |
| `g1_born_again_kd` | `train_student` with the same frozen G0 checkpoint | CE + standard logits KD, `alpha_kd=1`, temperature `2` | Candidate treatment |

For G1-CE and G1-KD, reset the same RNG seed before each fit and require identical effective configs except `alpha_kd`. With `num_workers=0`, verify identical initialized student state and ordered training source keys; deterministic eval-mode teacher inference must not consume student RNG. G0 is trained/frozen before either G1 fit and is never updated by KD. Do not add uncertainty weighting, feature/relational KD, MixUp, RandAugment, calibration fitting, EMA, or any loss/temperature/weight scan.

The G0 teacher uses the `train_teacher` CLI only as the existing known-only hard-label classifier trainer; all auxiliary losses and teacher EMA are disabled. Preflight must verify that the G0 `teacher.pt` state dict loads strictly into the G1 `train_student` teacher model with the same 60-class ordering, ResNet-18 topology, feature dimensions, and exact model-key/shape set. A failed strict load or any unexpected active loss invalidates the run before G1 starts.

## Endpoints and predeclared decision gate

After all three checkpoints are frozen, evaluate each exactly once on the same 1,500 sealed-monitor rows. Report accuracy, NLL, multiclass Brier, fixed 15-bin ECE, normalized within-class cosine distance, and between/total scatter. Also report G0-vs-G1-CE diagnostic deltas. Audit all four G1 training epochs for positive raw KD loss, nonzero KD gradient, and nonzero classifier update in the KD arm; the CE arm must have zero coefficient-scaled KD loss/gradient.

The G1 Born-Again arm is eligible only for a separately registered downstream study if, versus matched G1-CE, all screening conditions hold:

1. Accuracy drop is no worse than `1 pp`.
2. NLL increase is no greater than `0.05`.
3. Normalized within-class-distance regression is no greater than `0.02`.
4. Between/total-scatter drop is no worse than `0.02`.
5. At least one positive known-only signal is present: accuracy improves by at least `1 pp`, **or** NLL improves by at least `0.05`.
6. Provenance, strict teacher-load, role-isolation, and KD mechanism checks all pass.

These are single-split screening margins, not confidence intervals or population claims. Brier/ECE are descriptive and cannot be used for post-hoc tuning. If any condition fails, stop this method; do not reuse the split, open unknown/test data, or train another generation. Passing authorizes only a separately registered discovery evaluation; it is not discovery evidence.

## Run order, outputs, and stop boundary

1. Before generating the split: run focused loader/model/checkpoint tests, compile the runner, verify CIFAR-100 and the exact pretrained ResNet-18 weights/hash, check CUDA/runtime and all output paths are absent, and confirm the `train_teacher` effective config is CE-only.
2. Generate seed 2198 split; validate uniqueness and roles, persist split SHA-256 and role hashes.
3. Dry-run G0/G1 args without fitting; strict-load a synthetic state dict across the exact G0/G1 model constructions; verify configs differ only as registered; ensure all output paths are empty.
4. Fit G0; validate saved config/history, exact role hashes, best epoch, and checkpoint digest. Strict-load it into both G1 model instances before any G1 optimization.
5. Fit G1-CE and G1-KD to completion with independent output directories. Freeze/hash both. Only then perform the one monitor audit and write the final report.

Expected split path: `splits/semantic_hard/seed2198/cifar100_60_40_semantic_hard.json`. Expected run roots: `runs/team_a_born_again_student_teacher_20261206_s2198_{g0_ce_teacher,g1_ce_only,g1_born_again_kd}/`. Machine protocol/report go under ignored `analysis/` paths with the same tag. Every stage must refuse to overwrite existing outputs. Keep all checkpoints and histories; no cleanup is authorized.

## Registration status

Protocol frozen before split generation. At registration, seed 2198 split/run/report paths are absent. No split has been generated and no model/data inference has occurred. Preflight outcomes, exact commands, hashes, runtime, metrics, and deviations will be appended below without changing arms or gates.

## Execution deviation and invalidation (2026-12-06)

The registered run is **invalid and must not be interpreted as a Born-Again result**. The split and fitting used only the registered known CIFAR-100 training images and selection role; the sealed monitor was not opened. The G0 and G1-CE jobs completed, but both selected checkpoints have exactly zero final encoder features across distinct known-class selection examples. Consequently, both selection accuracies remain `1/60 = 0.0166667` for every epoch, and G1-CE's audited CE encoder-gradient norm is zero from epoch 2 onward. The checkpoints therefore do not satisfy the intended classifier/representation-training prerequisite. G1-KD was interrupted before completion after this failure was identified; it is incomplete and is not an experimental arm result. No complete G1-KD history or checkpoint was produced.

The first audit initially treated nonzero raw component meters such as `proto`, `center`, `supcon`, and `unc` as evidence that auxiliary objectives were active. That inference was incorrect: the training loop reports raw component values even when their coefficients are zero. The saved effective configs show all `alpha_*` coefficients are zero for G0 and G1-CE, with `alpha_kd=0` for G1-CE; this is not evidence that these losses contributed to the objective. The actionable failure is the collapsed encoder and absent G1-CE gradient after epoch 1, not an observed nonzero auxiliary coefficient. No epoch-level G1-KD diagnostics were saved before interruption.

Read-only diagnostics used the known-class training/selection roles only: confirmed the `27,000/1,500/1,500` role sizes, mapped labels in `[0,59]`, finite nonconstant CIFAR tensors, and loaded checkpoints on a balanced sample drawn from the 1,500-row selection role. For that sample, G0 and G1-CE encoder features were identically zero (`feature norm=0`), with constant logits equal to classifier bias; both selection accuracies were exactly `1/60`. On the same selection examples, the untrained ImageNet-initialized ResNet-18 has nonzero layer-4 features. Layerwise tracing localizes G0's first all-zero output to the second basic block of layer 4: its layer-4 input and first block output are nonzero, but the second block's post-add/ReLU output is all zero. In that block, the initialization's residual branch after BN2 has mean `+0.518` on the probe, while G0's is `-2.996` and is strictly negative at every coordinate; the fixed BN2 running-variance mean is `0.0127` (identical to initialization). The final-block `conv2` parameter delta has norm `0.454` times the pretrained weight norm; total layer-4 encoder update norm is about `0.245` times its initialization norm. G1-CE is nearly identical (`0.454` and `0.244`). This supports, but does not prove, excessive full-encoder updates under the frozen pretrained BN statistics as the failure mechanism. A configuration comparison with the earlier seed-2197 known-only ResNet-18 student shows the latter used `encoder_lr_scale=0.1`, while this registered G1 used the parser default `1.0`; its selection accuracy rose from `0.587` to `0.710`, whereas the current G1 encoder used a 10x larger nominal LR. G0 uses a separate teacher optimizer with no encoder-specific LR group, so its optimizer policy must be addressed independently. This diagnostic did not read monitor rows. Do not repair or rerun this registered split, do not train another generation, and do not open the monitor. Retain the split, completed checkpoints and histories, partial G1-KD console output, and protocol files as failure evidence. A future corrected attempt requires a separately registered fresh split, an explicit optimizer policy for both G0 and G1 (including encoder LR), and a pre-fit/early training smoke gate that checks nonzero layer-4 features and CE encoder gradients before full training.
