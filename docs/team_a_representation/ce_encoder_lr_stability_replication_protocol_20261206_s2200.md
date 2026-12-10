# CE-only encoder-LR stability replication (seed 2200)

## Registration

This is a pre-registered, independent-split replication of the engineering
screen in [`ce_encoder_lr_stability_protocol_20261206_s2199.md`](ce_encoder_lr_stability_protocol_20261206_s2199.md).
The seed-2199 result was striking but came from one semantic-hard CIFAR-100
split: both teacher/student CE entry points collapsed with encoder LR scale 1.0
and remained healthy at scale 0.1. This replication asks whether that narrow
stability pattern repeats on a second, non-duplicate known/novel class split.
It is not a Born-Again/KD efficacy or new-class-discovery experiment.

## Frozen design

- Candidate seed: `2200`; semantic-hard 60/40 CIFAR-100 split, exactly 3 known
  and 2 novel classes per coarse superclass. Require its known-class set to be
  unique versus all existing semantic-hard split files. If it duplicates, stop;
  do not search or substitute another seed.
- Same four CE-only arms, order, model seed (`7319`), architecture, pretrained
  ResNet-18 weights, transforms, train/selection/monitor role sizes, optimizer,
  batch size, epoch count, loss coefficients, loader RNG policy, guard and
  endpoints as seed 2199. The only split-level change is registered data seed
  `2200`; within each entry point, scale 0.1 vs 1.0 remains the only recipe
  difference.
- Encoder scales: teacher `{0.1, 1.0}` and student `{0.1, 1.0}`; base/head LR
  remains `0.001`; four epochs; 27,000 known train rows, 1,500 selection rows,
  and 1,500 sealed known monitor rows.
- Require role disjointness, exact class balance, identical ordered role hashes
  across all arms, strict teacher/student API checkpoint loading, all numeric
  auxiliary loss coefficients zero, frozen BN stats, positive finite first-batch
  CE encoder gradients, and selection geometry finite/non-collapsed for a
  healthy completion.
- No retry, seed substitution, hyperparameter changes, or use of seed-2199
  monitor/selection results in fitting, selection, or calibration.

## Evaluation and stop rules

Primary endpoint repeats the registered binary engineering criterion separately
for teacher and student: scale 1.0 triggers the collapse guard and scale 0.1
completes four healthy epochs. Any other outcome is inconclusive or a failure to
replicate. Report epoch-wise geometry and selection accuracy descriptively;
do not choose a scale from accuracy or make an optimal-LR claim.

The 1,500-row known-only sealed monitor is evaluated exactly once per completed
arm only if all four arms finish, every checkpoint/config is hashed/frozen, and
all role hashes match. If any arm aborts or fails provenance, do not access the
monitor. Monitor metrics are descriptive only and cannot change the stability
interpretation. Do not construct or evaluate unknown, CIFAR test, discovery, or
clustering data.

## Artifacts and non-overwrite

- Split: `splits/semantic_hard/seed2200/cifar100_60_40_semantic_hard.json`.
- Runs: `runs/team_a_ce_encoder_lr_stability_replication_20261206_s2200/`.
- Machine protocol/report: matching seed-2200 tag under ignored `analysis/`.
- Preserve all artifacts and failures. Refuse to overwrite any target.
- Before split generation, run the wrapper `--preflight`, verify data/weights,
  CUDA availability, candidate uniqueness, pair equality, optimizer group
  coverage/rates, and empty target paths. Execute only if all checks pass.

## Execution log

Registered before seed-2200 candidate generation. Append preflight details,
split/role hashes, arm outcomes, guard events, monitor-access status, and report
hash here without changing this design.
