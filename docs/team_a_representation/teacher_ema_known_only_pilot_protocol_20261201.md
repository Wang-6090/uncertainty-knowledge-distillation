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

The finalization path has been hardened to persist the selected EMA weights
before computing prototypes/Gaussian statistics, mark incomplete checkpoints,
and have the audit reject incomplete artifacts. This recovery improvement does
not retroactively complete the seed-`2188` run. Do not tune decay or train a
student from its history. Any rerun requires an explicit decision because the
original trained EMA weights were not preserved. The prior RandAugment result
remains rejected and is not part of this comparison.
