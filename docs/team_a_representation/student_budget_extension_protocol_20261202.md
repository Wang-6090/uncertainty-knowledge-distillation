# Known-only student-budget extension screen (2026-12-02)

## Question and rationale

Recent four-epoch student-transfer screens on seeds `2182`, `2185`, and `2189`
all selected epoch 4 as the best known-validation-accuracy checkpoint. In
several matched comparisons, CE and KD trajectories were still moving at that
last observed epoch. This leaves a narrow unresolved confound: under the fixed
four-epoch budget, does KD lose because its target is unhelpful, or because its
optimization trajectory needs longer to approach the CE student? Prior work
changed teacher budget, teacher recipe, KD scale, or teacher identity, but not
the student budget. This one-split extension is exploratory and does not
re-open the stopped EMA-teacher transfer path.

## Registered comparison

Use the already registered semantic-hard CIFAR-100 60/40 seed `2189` split,
the frozen online teacher checkpoint from the existing 15-epoch known-only
teacher run, and the established ResNet-18 student recipe. Compare only:

| Arm | Objective | Teacher | Student epochs |
|---|---|---|---:|
| `ce_only` | CE, `alpha_kd=0` | same online checkpoint loaded but no KD contribution | 15 |
| `standard_kd_online` | CE + standard logits KD, `alpha_kd=1` | same frozen online checkpoint | 15 |

Both arms use all 27,000 known training rows, the same 3,000 known-validation
rows, initialization seed, data-order seed, optimizer, learning rate,
temperature, checkpoint selection (`known_acc`), and every other source-config
setting. Only student epoch budget and the registered KD activation differ
from the earlier four-epoch comparison; within this screen the arms differ
only by KD activation. No teacher fitting, auxiliary loss, feature/rejection
KD, calibration, discovery, unknown-pool construction, or unknown/test
evaluation is permitted. Known-validation labels are used only through the
existing epoch-wise known-accuracy checkpoint rule and final known-only audit.

The runner must refuse existing outputs, record split/teacher/source hashes
before training, and report a dry run before fitting. The first four epochs'
known-validation accuracy and train CE/KD losses are compared descriptively
with the registered four-epoch runs. A mismatch is reported, not silently
treated as an exact continuation; because epoch count changes the saved
configuration, this is a fresh 15-epoch fit rather than a resume.

## Promotion and stop rule

The exploratory budget screen passes only if both arms complete 15 epochs,
the standard-KD mechanism has nonzero KD loss, KD gradient, and classifier
updates in every epoch, first-four-epoch reproduction is confirmed within
`1e-6` for validation accuracy and training CE/KD loss, and the best-checkpoint
standard-KD student is within `1 pp` accuracy and `0.05` NLL of CE-only. This
tests utility on this split; it is not a population estimate.

Regardless of a pass, do not run unknown detection/discovery from this same
split. A pass only permits a separately pre-registered fresh-split budget
confirmation. If any gate fails, stop this budget-extension hypothesis without
scanning epochs, learning rates, KD weights, or temperatures. The earlier EMA
transfer stop decision remains unchanged.

## Reproduction

Runner: `scripts/run_student_budget_extension.py`; tag
`team_a_student_budget_extension_20261202_s2189`. Four-epoch comparison
artifacts are the CE-only and standard-KD/online runs under
`runs/team_a_ema_teacher_student_transfer_20261201_s2189_*`. The split and
frozen online teacher are the exact registered inputs from that screen.
After registration, the first execution was interrupted before either arm's
artifacts were present; the protocol record remained. The runner therefore
supports `--resume` only after verifying source/teacher/split hashes and
completed-arm configs, reuses complete arms, and rejects partial artifacts.

## Result and stop decision (2026-12-02)

Both 15-epoch arms completed, and the best checkpoints were reloaded for the
same 3,000 known-validation examples. No teacher was fitted and no
unknown/test dataset was constructed or iterated.

| Best-checkpoint metric | CE-only | Online standard-KD | KD minus CE |
|---|---:|---:|---:|
| Known-validation accuracy | 74.17% | 73.73% | −0.43 pp |
| NLL | 0.9621 | 0.9291 | −0.0330 |
| Normalized within-class cosine distance | 0.2359 | 0.2286 | −0.0072 |
| Between/total scatter | 0.4359 | 0.4439 | +0.0080 |

KD loss, KD-gradient norm, and classifier-update norm were positive in every
epoch. The final utility comparison satisfies the exploratory bounds (within
`1 pp` accuracy and no more than `0.05` NLL increase), but the required
first-four-epoch trajectory reproduction failed. For example, the largest
known-validation accuracy difference was `1.43 pp` at epoch 2 of the KD arm;
other epoch/metric differences also exceed the registered `1e-6` tolerance.
Thus the 15-epoch runs are not validated as continuations of the original
four-epoch trajectories. The apparent recovery toward CE is hypothesis-
generating only and cannot be attributed to the extra budget under this
screen.

The overall registered budget screen fails; do not run downstream
detection/discovery or scan student epochs, learning rates, KD weights, or
temperatures. This failed reproduction is itself useful process evidence:
future multi-epoch comparisons need a deterministic augmentation/data-order
replay check or a true checkpoint continuation protocol before interpreting
budget effects. This conclusion does not reopen the separately stopped EMA
teacher path.

## Reproducibility source audit

The old and new student configs match in all training-recipe fields except
the intended epoch budget and derived best-checkpoint/run-path fields. Source
inspection found that `fit_student` constructs the shuffled training loader
without a dedicated `torch.Generator`, unlike the optional paired-teacher
loader path. `novel_discovery.pipeline.build_loader` therefore leaves shuffle
and worker base-seed draws attached to PyTorch's global RNG stream. Model
stochastic operations also use global RNG state. The training setup does not
enable `torch.use_deterministic_algorithms` or cuDNN deterministic mode.

This is a concrete reproducibility-control gap and a plausible contributor to
the observed mismatch; it does not prove the sole cause. CUDA kernel
nondeterminism and worker/augmentation RNG behavior were not separately
isolated. Do not claim that the 15-epoch budget caused the apparent KD/CE
convergence change. Before a future budget comparison, first add an opt-in
dedicated train-loader generator seeded independently of model stochastic
operations, then demonstrate repeated same-config first-four-epoch replay
within a preregistered tolerance. Only after that gate passes should a new
budget comparison be considered.

The git-ignored machine report is
`analysis/team_a_student_budget_extension_20261202_s2189.json` (SHA-256
`9FC452FB0F1F6CD07A937C869BFCAC73A786CD048409FB98C9F7A9258BBEACC3`); the
protocol record is `analysis/team_a_student_budget_extension_20261202_s2189_protocol.json`.
Runner SHA-256: `7D80C03F6B8699DFBE30986B947FB389E906545F95B1D6F129418D4CF28F7038`.
The interrupted first attempt produced no completed arm artifacts; the
verified rerun produced both full histories and reloadable checkpoints.
