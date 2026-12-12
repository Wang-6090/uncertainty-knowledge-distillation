# Online/EMA fixed-logit ensemble audit (2026-12-05)

## Question and status

Does the fixed arithmetic mean of online and EMA teacher logits combine
complementary predictions into a more reliable known-class teacher than
either checkpoint alone? This is an exploratory, read-only audit to decide
whether a fresh-split teacher/student pilot is worth registering. It is not a
confirmatory result, will not select a training treatment, and will not
reinterpret the stopped seed-2195 EMA-to-student screen.

## Fixed inputs and method

Use the completed known-only ResNet-34 online/EMA teacher pairs for seeds
2188, 2189, and 2195. Per seed, use the exact registered semantic-hard split
and its deterministic 3,000 known-validation rows from the CIFAR-100 training
partition. No CIFAR test set, unknown pool, novel-class image, or discovery
artifact may be constructed or iterated.

The sole ensemble is the uncalibrated arithmetic mean of the two 60-way
pre-softmax logits, `0.5 * online_logits + 0.5 * ema_logits`. No temperature,
weight, calibration, or checkpoint is tuned. Compare online, EMA, and the
ensemble on accuracy, top-5 accuracy, NLL, and mean true-class probability.
Also report paired prediction disagreement and whether the ensemble changes
an online/EMA error to correct or vice versa. Known labels are used only after
all inference to calculate these metrics.

All inputs must pass split/config/history/checkpoint hash and class-mapping
checks. The online and EMA models must receive identical validation sample
IDs and mapped labels. Save one machine-readable report per seed under the
git-ignored `analysis/` directory; refuse to overwrite reports.

## Interpretation boundary

Because these checkpoints were selected using the same known-validation
partitions, all results are retrospective and descriptive. No promotion gate
is applied, and these results cannot authorize training on these splits. A
consistent improvement would only motivate a separately registered fresh
split, where teacher quality and a CE/online-KD/EMA-KD/fixed-ensemble-KD
student comparison can be evaluated. Otherwise stop this ensemble hypothesis.
No unknown/test, candidate-pool, or discovery evaluation is part of this audit.

## Execution and results (2026-12-05)

Runner: `scripts/audit_online_ema_logit_ensemble.py`; unit tests:
`tests/test_online_ema_logit_ensemble.py` (`3 passed`). The script verifies all
registered input hashes/mappings and evaluates the same 3,000 known-validation
rows for each pair. All three reports confirm that unknown/test construction
and iteration are false.

| Seed | Model | Accuracy | Top-5 accuracy | NLL |
|---:|---|---:|---:|---:|
| 2188 | online | 62.87% | 87.13% | 1.5716 |
| 2188 | EMA | 69.37% | 91.57% | 1.0896 |
| 2188 | fixed 50/50 logits | 68.53% | 91.10% | 1.1203 |
| 2189 | online | 61.30% | 86.33% | 1.8120 |
| 2189 | EMA | 63.77% | 87.37% | 1.7195 |
| 2189 | fixed 50/50 logits | 65.57% | 88.67% | 1.5346 |
| 2195 | online | 61.60% | 85.60% | 1.8662 |
| 2195 | EMA | 65.63% | 89.07% | 1.4858 |
| 2195 | fixed 50/50 logits | 66.87% | 88.93% | 1.4236 |

The ensemble beats online on accuracy and NLL on all three reused splits. It
beats EMA on accuracy and NLL on seeds 2189 and 2195, but regresses on both
metrics on seed 2188 (`−0.83 pp` accuracy, `+0.0307` NLL); top-5 also varies.
There is therefore complementary signal, but its benefit over the stronger
EMA checkpoint is not consistent. Because the validation rows were used for
teacher checkpoint selection and no promotion gate was registered, this audit
does **not** justify training students on these splits or claiming a
reproducible ensemble gain. Decision: stop this exploratory ensemble branch
here; do not calibrate or scan ensemble weights. A fresh-split student pilot
would require a separately preregistered, independent teacher result, not
reuse of these retrospective outcomes.

Machine reports (all git-ignored):

- seed 2188: `analysis/team_a_online_ema_logit_ensemble_20261205_s2188.json`,
  SHA-256 `2B4105468B8C642C044C7D9E9A87151363CA3EC7DF9BF34F8BE96B6EBDB61047`.
- seed 2189: `analysis/team_a_online_ema_logit_ensemble_20261205_s2189.json`,
  SHA-256 `3A41BCD315BAAD35EE8960947C11D05F9FE732463A0690A954400A99657022D8`.
- seed 2195: `analysis/team_a_online_ema_logit_ensemble_20261205_s2195.json`,
  SHA-256 `73CEA678D812A02E655D65CF42D8C8C1F45EFDDE5C64E27A4B18BD831A9FEBD1`.

## Input split hashes

| Seed | Split | SHA-256 |
|---:|---|---|
| 2188 | `splits/semantic_hard/seed2188/cifar100_60_40_semantic_hard.json` | `9E03E7472847A69D19FE10860BB1CF0C4A245030B417AE538B7A9E6278A17823` |
| 2189 | `splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json` | `28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67` |
| 2195 | `splits/semantic_hard/seed2195/cifar100_60_40_semantic_hard.json` | `B73B9A7E78BF1E1CD9841C4F7CF97361592945B73FCAAB82FAD83593CAE80700` |
