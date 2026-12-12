# Known-only EMA teacher checkpoint pilot (2026-12-01)

## Question and rationale

The current Team A bottleneck is a weak, unstable teacher: formal teachers
trail matched CE students, longer training improved top-1 but worsened NLL, and
the recent RandAugment teacher failed both registered geometry gates. Repeating
loss, augmentation, temperature, or KD-weight searches is not justified. This
pilot asks one narrower question: can temporal parameter averaging stabilize
the existing teacher trajectory without changing its training objective?

The idea follows the temporal weight averaging principle used by Mean Teacher
(Tarvainen & Valpola, NeurIPS 2017) and EMA evaluation commonly used in modern
training. It is not claimed as a new distillation algorithm. The value here is
to test whether checkpoint noise/late-epoch instability, rather than the
teacher's objective, is a tractable cause of poor transfer. EMA is a separate
frozen checkpoint from the exact same optimizer trajectory, not a second
training arm: the online model's forward pass, loss, optimizer, augmentations,
and RNG stream remain unchanged.

## Registered comparison

Use a fresh semantic-hard CIFAR-100 60/40 split, seed `2188`, and the existing
known-only ResNet-34 pretrained teacher recipe for 15 epochs. Keep all registered
teacher losses and optimizer settings unchanged. Maintain a per-optimizer-step
EMA shadow with decay `0.99`; after each update, copy BatchNorm buffers from
the online model, following the repository's existing EMA convention. At each
epoch, evaluate both online and EMA models on the same deterministic 3,000
known-validation examples and select each checkpoint by known-validation top-1
accuracy. Save `teacher.pt` (online) and `teacher_ema.pt` (EMA) separately with
their own known-only prototypes/Gaussian statistics and best-epoch metadata.

The two checkpoints share all training data and updates, so this is a paired
checkpoint comparison, not an independent-seed confirmation. The EMA update
must not draw random numbers. Train and validation loaders are known-only;
unknown/test datasets are neither constructed nor iterated. No student is
trained in this pilot.

## Preflight and gate

Before training, verify the split SHA, 27,000/3,000 known rows, pretrained
weights and CUDA availability, absent run/output paths, parser defaults and
validation, EMA buffer behavior, CLI/config equality except the registered EMA
option, and no unknown/test data construction. Retain both checkpoints,
per-epoch online/EMA history, and a read-only known-validation audit.

The EMA candidate advances only if all provenance checks pass and relative to
the paired online checkpoint:

1. known-validation accuracy improves by at least `1.0` percentage point;
2. NLL is no more than `0.02` worse;
3. normalized within-class cosine distance and between/total scatter each
   regress by no more than `0.02`.

Calibration metrics are descriptive. If any gate fails, stop: do not tune EMA
decay, train a student, inspect unknown/test performance, or alter the formal
teacher recipe. A full pass authorizes only a separately registered
independent-split confirmation and later student-transfer pilot; it does not
establish a discovery benefit.

## Status

Protocol and opt-in EMA checkpoint support are registered before training.
The fresh seed-`2188` split was used for the registered 15-epoch training.
Training history and the online checkpoint were written, but the EMA checkpoint
and split artifact are absent after the training process exited during final
artifact generation. The history reports online best known-validation accuracy
`61.57%` (epoch 14) and EMA best known-validation accuracy `69.70%` (epoch 11),
but these are not sufficient to evaluate NLL/representation gates or verify the
saved EMA weights. Therefore the registered audit is incomplete and the pilot
is **not promoted**. No student, unknown-class, or test evaluation was run.

The finalization path was hardened to persist the selected EMA weights before
computing prototypes/Gaussian statistics, mark incomplete checkpoints, and
have the audit reject incomplete artifacts. The first seed-`2188` run remains
incomplete. After the user asked to continue, the exact registered recipe was
rerun in `runs/team_a_teacher_ema_20261201_s2188_retry1`, with no changes to
seed, data, hyperparameters, or gates.

The retry completed and the read-only audit is saved locally at
`analysis/team_a_teacher_ema_20261201_s2188_retry1_known_only.json` (analysis
artifacts are git-ignored). Provenance passed: registered split SHA matched,
27,000 known-train and 3,000 known-validation rows, and no unknown/test dataset
was constructed or iterated. Best epochs were online `11` and EMA `6`. On the
same validation examples, online accuracy/NLL were `62.87% / 1.5716`, while EMA
was `69.37% / 1.0896`. EMA deltas were `+6.50 pp` accuracy, `−0.4820` NLL,
`−0.0406` normalized within-class cosine distance, and `+0.1070`
between/total scatter. All four registered gates passed.

This passes only the paired checkpoint-quality pilot; it is not an independent
confirmation and does not establish student-transfer or novel-discovery gains.
The registered next step is a separate independent semantic-hard split
confirmation. Do not tune EMA decay or inspect unknown/test results. A student
transfer comparison must be registered and run only after confirmation.
The prior RandAugment result remains rejected and is not part of this
comparison.

## Independent-split confirmation (registered 2026-12-01)

Because the seed-`2188` paired checkpoint pilot passed, test whether its EMA
advantage reproduces on a fresh semantic-hard class split before any student
transfer work. Use seed `2189`, generated with the existing
`scripts/make_cifar100_splits.py` generator; semantic-hard split SHA-256 is
`28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67`.
This is an independent class split and known-validation partition; both
checkpoints within the seed remain a paired same-trajectory comparison.

Use the exact seed-`2188` recipe: CIFAR-100, known-only ResNet-34 pretrained,
15 epochs, batch 64, image size 64, AdamW lr `0.001`, weight decay `0.0001`,
`alpha_unc=0.1`, CIFAR transform, 4 workers, paired teacher-loader RNG, EMA
decay `0.99`. Do not change losses, optimizer, augmentation, model selection,
or EMA rule. Select online and EMA checkpoints separately by known-validation
accuracy. Use a fresh output directory
`runs/team_a_teacher_ema_20261201_s2189_confirmation`.

Before training verify the split hash/class counts, 27,000/3,000 known-only
rows, pretrained weights, CUDA availability, absent output/report paths,
configuration, and that EMA finalization writes its checkpoint before
statistics. Audit only the same known-validation examples with the existing
known-only audit script. No unknown/test dataset may be constructed or
iterated. No student is trained.

Confirmation passes only if provenance is valid and all four paired gates
from the pilot hold again: accuracy at least `+1.0 pp`; NLL delta no worse than
`+0.02`; normalized within-class cosine-distance regression no more than
`+0.02`; and between/total-scatter delta no worse than `−0.02`. If any gate
fails, stop EMA promotion and do not tune decay. If all pass, the evidence
supports a reproducible known-only teacher-checkpoint quality improvement on
two class splits, not student-transfer or novel-discovery benefit. Only then
may a student-transfer comparison be separately registered.

## Confirmation result (2026-12-01)

The registered 15-epoch run completed in
`runs/team_a_teacher_ema_20261201_s2189_confirmation`. Online best epoch was
`13`; EMA best epoch was `15`. Both checkpoints, `split.pt`, history, and
configuration were present. The read-only audit reloaded both checkpoints and
evaluated the same 3,000 known-validation images. Online accuracy/NLL were
`61.30% / 1.8120`; EMA values were `63.77% / 1.7195`. EMA-minus-online deltas:

| Metric | Delta | Registered gate | Result |
|---|---:|---:|---|
| Known-validation accuracy | `+2.47 pp` | at least `+1 pp` | pass |
| NLL | `−0.0925` | no worse than `+0.02` | pass |
| Normalized within-class cosine distance | `−0.0036` | regression no more than `+0.02` | pass |
| Between/total scatter | `+0.0021` | regression no worse than `−0.02` | pass |

Provenance passed: the registered split SHA matched, the known-only protocol
contained 27,000 train and 3,000 validation rows, online/EMA history and
checkpoint epochs agreed, and the audit recorded that no unknown/test dataset
was constructed or iterated. No student was trained. Machine-readable metrics
are retained at
`analysis/team_a_teacher_ema_20261201_s2189_confirmation_known_only.json`
(git-ignored).

**Decision:** the fixed EMA `0.99` checkpoint-quality comparison passes on two
semantic-hard class splits. This supports a separately preregistered student-
transfer comparison only. It does not establish student transfer, unknown
detection, or novel-class discovery gains; it does not authorize changing the
formal default teacher/KD recipe or scanning EMA decay. Unknown/test results
were not used.
