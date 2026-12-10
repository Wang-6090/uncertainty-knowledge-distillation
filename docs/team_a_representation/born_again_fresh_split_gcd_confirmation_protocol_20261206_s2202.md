# Born-Again fresh-split end-to-end GCD confirmation (seed 2202)

## Rationale and scope

The seed-2201 screen showed a favorable known-only monitor change and its
subsequent oracle novel-only clustering diagnostic was directionally positive.
Because that diagnostic used oracle novel membership and oracle K, it does not
establish discovery benefit. This next experiment tests the frozen recipe on a
new semantic-hard CIFAR-100 class split through the project's ordinary
detection → candidate selection → Auto-K clustering path. No seed-2201 test
metric is used to select a score, representation, clusterer, or threshold rule.

The official CIFAR-100 test corpus has appeared in earlier project split
analyses; therefore seed 2202 is a fresh class partition and fresh model input,
not an untouched external test corpus. This is an internal fresh-split
replication, and any positive result still requires replication on another
predeclared split before changing a default or claiming broad improvement.

## Frozen hypothesis and arms

On a new semantic-hard 60/40 split, standard Born-Again KD from a known-only
G0 CE ResNet-18 will improve the end-to-end candidate discovery/clustering
readout over a paired G1 CE student. Use the already audited seed-2201 recipe:
pretrained ResNet-18, CIFAR-100 deterministic/equivalent train transforms,
64-pixel input, four epochs, AdamW (`lr=0.001`, weight decay `0.0001`), frozen
BN statistics, encoder LR scale `0.1`, collapse guard on, and KD `T=2`,
`alpha_kd=1` only in G1-KD. G1-CE and G1-KD share initialization/data order;
G0 is the frozen teacher for both.

| Arm | Fit objective | Discovery checkpoint |
|---|---|---|
| G0 CE teacher | known-label CE | teacher for both G1 arms |
| G1 CE | known-label CE | paired control |
| G1 Born-Again KD | CE + standard G0 logits KD | primary treatment |

## Data roles and leakage policy

Use the seed-2202 semantic-hard split only if its 60 known classes differ from
all existing semantic-hard splits. On CIFAR-100 **training** images, split
known examples per class into 450 train / 25 checkpoint-selection / 25
post-selection calibration rows (27,000 / 1,500 / 1,500 total). The training
runner's existing `monitor` slot is repurposed and named **calibration** in
this protocol: it is not a sealed monitor. After all three checkpoints/configs
are frozen, the registered student-teacher screen first reads this role for
its predeclared post-selection known-only quality/gate diagnostic; downstream
discovery then reuses it to fit the fixed 95% known-coverage detector
threshold. The runner does not use the screen gate to select checkpoints or
decide whether to continue, and does not alter any recipe based on these
metrics. Because this role has already been read for the screen diagnostic,
its downstream acceptance rate is a calibration-fit diagnostic, not an
independent estimate of threshold generalization.

Novel-class training images may be used only as the existing unlabeled
discovery pool during final evaluation; their labels are not accessed for
training, score selection, calibration, or Auto-K. The CIFAR-100 official test
set is constructed only after checkpoints and calibration policy are frozen.
Its labels are used only for final detection/clustering metrics and oracle
diagnostics. No CIFAR test labels may influence threshold, score mode, candidate
membership, K selection, or model/method choice.

## Frozen downstream pipeline

These settings are taken from the project's original Team-A formal CE/KD
discovery configuration (`team_a_formal_ce_kd_20261122_s3407_*_discover`),
not selected from seed-2201 test results:

- score: `max_softmax`;
- threshold: known-only `known_coverage`, target `0.95`, fit on the disjoint
  1,500-row calibration role;
- candidates: detector rejections, no purification;
- candidate clustering: `projection_pca`, PCA dimension 32 with the existing
  implementation's normalization/whitening behavior;
- clusterer: KMeans, `n_init=10`, fixed random state 42;
- K: automatic, silhouette selection over the existing default range 2–50;
- primary contrast: G1-KD minus G1-CE. Report both arms' known accept rate,
  unknown reject rate, AUROC/FPR95, candidate count/purity/unknown recall,
  candidate-only unknown ACC/NMI/ARI, estimated K and absolute K error. The
  all-unknown oracle-K diagnostic is secondary and explicitly non-deployable.

No alternative score, detector, feature, PCA dimension, clustering method,
threshold, or Auto-K criterion is permitted in this experiment. No method is
promoted from one split; report the result as a paired fresh-split screen and
decide the next step without tuning on seed-2202 test metrics.

## Execution and results (2026-12-06)

The focused runner tests passed (`3 passed`), Python compilation and
`git diff --check` passed, and preflight confirmed a unique 60/40 split,
balanced/disjoint 27,000/1,500/1,500 roles, matching role hashes across the
training and discovery bundles, identical paired initialization, valid cached
pretrained-weight SHA-256, and CUDA availability. Split SHA-256:
`B634461F2566D0CB7ED00ED278654571C039BE4BD76CC07CA0B6A6B25F1F52A6`.
All three models completed four epochs without triggering the representation
collapse/gradient guard. The post-selection known-only screen on the 1,500-row
calibration role gave G1-CE accuracy/NLL/Brier/ECE-15
`0.7247/0.9660/0.3895/0.05831`; G1-Born-Again KD gave
`0.7420/0.8612/0.3642/0.04633`. This descriptive screen passed its
predeclared known-only gate (accuracy `+1.73 pp`, NLL `-0.1048`), but this is
not an independent monitor result because those same rows are subsequently
used for threshold calibration.

The frozen end-to-end results are:

| Metric | G1-CE | G1-Born-Again KD | KD − CE |
|---|---:|---:|---:|
| AUROC | 0.70716 | 0.71925 | +0.01209 |
| AUPR | 0.57351 | 0.58640 | +0.01289 |
| FPR95 | 0.73367 | 0.72067 | −0.01300 |
| Unknown reject rate | 0.12275 | 0.12975 | +0.00700 |
| Candidate count | 764 | 802 | +38 |
| Candidate purity | 0.64267 | 0.64713 | +0.00446 |
| Candidate unknown recall | 1.000 | 1.000 | 0.000 |
| Candidate-only unknown ACC | 0.27495 | 0.26397 | −0.01098 |
| Candidate-only unknown NMI | 0.47752 | 0.43398 | −0.04354 |
| Candidate-only unknown ARI | 0.13217 | 0.10752 | −0.02465 |
| Auto-K (true K=40) | 47 (error 7) | 33 (error 7) | same absolute error |
| All-unknown oracle-K NMI (secondary) | 0.47402 | 0.49058 | +0.01656 |

Selection and calibration each contained 1,500 rows with zero overlap; both
reports identify the known-only 95% coverage policy. Test labels were not
used for training, threshold calibration, candidate membership, or Auto-K;
they were used for final metrics and retrospective purity/K-error/oracle
diagnostics. The protocol listed multiple readouts but did not designate a
single primary numeric endpoint or aggregate pass rule, so interpret these
paired differences descriptively rather than as a formal statistical gate.
The direction is mixed: detection improves modestly and candidate purity
increases by only `0.45 pp`, but candidate-only unknown clustering ACC/NMI/ARI
decline, while Auto-K absolute error is unchanged. The secondary
all-unknown oracle-K improvement cannot rescue the end-to-end result. Do not
promote Born-Again KD from this screen or tune on these test metrics; the
registered end-to-end discovery hypothesis is not supported by candidate-only
clustering. A new direction or independent registered study would require a
separate rationale, not post-hoc changes to this result.

The machine report is `analysis/team_a_born_again_fresh_split_gcd_20261206_s2202.json`
(SHA-256 `00E05563911395EE814D1612C487E01DDA0E620F67F7E27B7E6C3E91283F0C98`);
the known-only screen report is `analysis/team_a_born_again_student_teacher_20261206_s2202.json`
(SHA-256 `B1FAA2406BDED71807C662D0CDB698A7FF22FA20D1051B9B80F3ECEF16C708C6`).

## Guards, artifacts, and stop rules

Before writing a split or starting training, verify unique class partition,
empty output targets, CIFAR and pretrained-weight hashes, CUDA/runtime, paired
recipe/model compatibility, exact 27k/1.5k/1.5k disjoint role sizes/hashes,
and unchanged historical discovery-config anchors. After training, verify
all checkpoints/configs are frozen and their recorded role hashes match before
constructing test data. Before fitting each detector threshold, the report
must identify the 1,500-row calibration role, show it is disjoint from the
selection role, and confirm unknown/test labels were not used in calibration.
Any integrity or model-collapse guard failure stops the experiment; do not
retry with a replacement seed or alter a recipe.

Preserve partial artifacts on failure and do not overwrite existing runs.
Machine protocol/report and each discovery arm are stored under unique
seed-2202 paths in `analysis/` and `runs/`. Local-only changes; do not commit or
push in this task.
