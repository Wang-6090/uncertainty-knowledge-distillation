# Born-Again seed-2201 oracle novel-only clustering diagnostic

## Purpose and boundary

The seed-2201 known-only screen passed its registered monitor gate, making a
separate downstream diagnostic reasonable. This protocol asks only whether
the frozen G1 Born-Again KD representation is more clusterable than its paired
G1 CE representation on this one split's novel-class CIFAR-100 test images.
It does not test detector/candidate quality, does not establish end-to-end
GCD benefit, and does not authorize a deployment claim.

The ordinary `train.py discover` entry point is intentionally not used. It
reconstructs the general discovery bundle and calibrates a detector threshold
from validation data; the seed-2201 training protocol instead used
27,000/1,500/1,500 train/selection/monitor known-only roles, and the sealed
monitor has already been read. The downstream diagnostic needs neither a
threshold nor the monitor. A dedicated read-only runner loads only the frozen
G1 checkpoints and the official CIFAR-100 test images.

This is a single held-out-split diagnostic on the project's repeatedly used
CIFAR-100 test corpus. The 60/40 class partition and the frozen checkpoints are
new for this comparison, but the official test corpus itself is not globally
untouched across prior project work. Treat the outcome as conditional and
exploratory; it cannot select future methods or replace a fresh external test.

## Frozen comparison

| Arm | Checkpoint | Role |
|---|---|---|
| G1-CE | `runs/team_a_born_again_student_teacher_20261206_s2201_g1_ce_only/student.pt` | paired baseline |
| G1-KD | `runs/team_a_born_again_student_teacher_20261206_s2201_g1_born_again_kd/student.pt` | standard Born-Again KD |

Both checkpoints/configs must match the SHA-256 values in the seed-2201
registration. No retraining, calibration, checkpoint selection, threshold
fitting, temperature fitting, or hyperparameter search is permitted. The G0
teacher is not an analysis arm because the registered primary contrast was
G1-KD versus G1-CE.

The saved arm configurations are required to match on all recipe fields;
allowed differences are the registered KD coefficient, teacher/output paths,
and the naturally different best epoch/selection-score outcome metadata.

## Evaluation and leakage controls

- Dataset: CIFAR-100 official test split, 64-pixel deterministic CIFAR test
  transform, same frozen semantic-hard known/novel class lists as seed 2201.
- Extract `output["features"]` from each frozen model for the test examples.
- The predeclared split's known/novel membership selects the oracle novel-only
  subset (expected 4,000 images, 100 per novel class). This is explicit oracle
  access to test labels and is not a deployable candidate-selection step.
- On only that subset, normalize each feature row, fit PCA(32, whitening,
  `random_state=42`), normalize rows again, then run KMeans with oracle K=40,
  `n_init=10`, `random_state=42`.
- Test labels do not fit PCA, KMeans, thresholds, or model weights. They are
  used for oracle subset membership and for final ACC/NMI/ARI scoring only.
- Compare only the paired G1-KD minus G1-CE metrics. Do not choose a feature,
  clusterer, K, or future recipe from these test metrics.
- Do not construct or read seed-2201 train/selection/monitor datasets in this
  runner. Do not use the known-only monitor again.

## Pre-run checks and stop conditions

The runner must fail closed if the split/checkpoint/config hashes differ, if
paired architecture/transform metadata disagree, CUDA is unavailable, the test
pool is not 10,000 rows with a 6,000/4,000 known/novel partition, or the novel
subset does not cover exactly 40 classes. Existing result paths are never
overwritten. Unit tests verify that known-row feature values cannot affect the
oracle clustering and that raw-label changes affect only retrospective metric
values, not cluster-size diagnostics.

## Interpretation

Report ACC/NMI/ARI and cluster-size/class-count diagnostics. Any positive
single-split delta is a hypothesis-generating representation signal only. It
does not show candidate recall/purity, threshold robustness, Auto-K behavior,
cross-seed repeatability, or end-to-end GCD improvement. A weak oracle result
would indicate that the current representation did not show a strong
novel-only clustering signal under this fixed diagnostic; it would not prove
that all GCD methods fail.

Machine result target: `analysis/team_a_born_again_student_teacher_20261206_s2201_oracle_novel_cluster.json`.
The script and this protocol are local only; no commit or push is included.

## Execution result

The frozen comparison completed with the registered 10,000-row test pool;
the oracle novel subset contained 4,000 rows, exactly 100 per novel class.
Class split, config, checkpoint, and output-path guards passed. No train,
selection, or monitor dataset was constructed; no threshold/calibrator was
fit. Focused isolation tests passed (3/3), including invariance to arbitrary
changes in known-row features and retrospective-only dependence on class
labels. The full repository suite passed (539 tests, one pre-existing PyTorch
scalar-conversion warning); `py_compile` and `git diff --check` also passed.

| Arm | Oracle novel-only ACC | NMI | ARI | Cluster-size min/max |
|---|---:|---:|---:|---:|
| G1-CE | 0.4500 | 0.52304 | 0.30002 | 55 / 138 |
| G1-Born-Again KD | 0.4900 | 0.54323 | 0.31502 | 59 / 147 |

KD minus CE is `+4.00 pp` ACC, `+0.02019` NMI, and `+0.01500` ARI on this
single split. This is a favorable representation-clusterability signal under
oracle novel membership and oracle K only; it does not establish detector,
candidate-recall, Auto-K, end-to-end, or multi-seed improvement. It must not be
used to tune or select a method on this test corpus. Machine report SHA-256:
`E268115977FC1CDA70C70BE694823AC4B73F1BABC3EA5A7D86AB01F0ECE14282`.
Runner SHA-256: `05E86B71AB7AC7FF1B6C2D691353A59FE0A60F618FBB7D01F5A447484E000FB4`.
