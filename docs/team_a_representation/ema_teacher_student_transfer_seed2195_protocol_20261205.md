# EMA teacher-to-student transfer screen (seed 2195, 2026-12-05)

## Question

Does the known-only EMA teacher checkpoint that passed the seed-2195 teacher
quality gate transfer more usefully to a student than the same-trajectory
online teacher, and is the resulting standard-KD student competitive with a
matched CE-only student on known validation? This is a single-split transfer
screen of the existing standard-logits-KD recipe, not a new uncertainty-KD
method and not a novel-class discovery experiment.

## Registered inputs and arms

- Split: semantic-hard CIFAR-100 60/40, seed `2195`,
  `splits/semantic_hard/seed2195/cifar100_60_40_semantic_hard.json`, SHA-256
  `B73B9A7E78BF1E1CD9841C4F7CF97361592945B73FCAAB82FAD83593CAE80700`.
- Frozen teachers from the same known-only 15-epoch training trajectory:
  online `runs/team_a_teacher_ema_20261205_s2195/teacher.pt` and EMA
  `teacher_ema.pt`; do not fit another teacher. EMA passed all four registered
  known-only teacher-quality gates. Their SHA-256 values are recorded in the
  preceding fresh-input protocol and the runner's machine protocol.
- Student source recipe: the established CIFAR-100 ResNet-18, four-epoch
  CE/KD-only configuration at
  `runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_student_config.json`.
  Seed, split, work directories and teacher paths are replaced by this
  registration; all shared model/optimizer/transform settings remain fixed.
- Arms, each trained fresh for four epochs with identical initialization seed,
  data order, optimizer, temperature and known-validation `known_acc` selection:

| Arm | Objective | Frozen teacher |
|---|---|---|
| `ce_only` | CE, `alpha_kd=0` | online checkpoint loaded but KD contributes zero |
| `standard_kd_online` | CE + standard logits KD, `alpha_kd=1` | online checkpoint |
| `standard_kd_ema` | CE + standard logits KD, `alpha_kd=1` | EMA checkpoint |

Only the registered KD treatment and teacher checkpoint differ. Student
auxiliary, feature/rejection/uncertainty KD, calibration, open validation,
discovery, and unknown/test evaluation remain disabled. Training and audit use
only the 27,000 known-train and 3,000 known-validation rows. The runner must
make zero teacher-fit calls and refuse existing outputs.

## Endpoints and decision gates

Reload each best student checkpoint and audit on the exact same known-validation
indices. Record accuracy, NLL, normalized within-class cosine distance,
between/total scatter, and every epoch's raw KD loss, KD-gradient norm and
classifier-update norm. Both KD arms must show nonzero loss, KD gradient and
student update for all four epochs.

The EMA transfer screen passes only if EMA-KD versus online-KD has at least
`+1 pp` accuracy, NLL regression no greater than `+0.02`, within-class-distance
regression no greater than `+0.02`, and between/total-scatter drop no greater
than `0.02`. Downstream-registration eligibility additionally requires EMA-KD
versus CE-only to have accuracy drop no greater than `1 pp`, NLL increase no
greater than `0.05`, within-class-distance regression no greater than `0.02`,
and between/total-scatter drop no greater than `0.02`. These are prespecified
screening thresholds on one split, not confidence intervals or evidence of a
population effect. Any gate failure stops this transfer path; do not tune KD
weights or proceed to discovery using this split.

## Execution

Runner: `scripts/run_teacher_ema_student_transfer.py`.
Tag: `team_a_ema_teacher_student_transfer_20261205`; report:
`analysis/team_a_ema_teacher_student_transfer_20261205_s2195.json`.
The machine protocol record is written before fitting and binds source-config,
teacher checkpoint, teacher config and split hashes. First run `--dry-run` and
verify three arms, four epochs, 27,000/3,000 rows, zero teacher-fit calls and
empty output paths. Then execute the exact same arguments without `--dry-run`.

## Results and decision (2026-12-05)

All three arms completed the registered four epochs. Evaluation used the same
3,000 known-validation rows and selected each arm's best known-accuracy
checkpoint. The report confirms zero teacher-fit calls and
`unknown_test_dataset_constructed=false` /
`unknown_test_examples_iterated=false`.

| Arm | Accuracy | NLL | Within-class cosine distance | Between/total scatter |
|---|---:|---:|---:|---:|
| CE-only | 71.03% | 0.9754 | 0.22879 | 0.45097 |
| Standard KD + online teacher | 69.27% | 1.1365 | 0.22955 | 0.43659 |
| Standard KD + EMA teacher | 70.20% | 1.0554 | 0.22205 | 0.45294 |

EMA-KD minus online-KD was `+0.93 pp` accuracy, `−0.0811` NLL,
`−0.00750` within-class distance, and `+0.01635` between/total scatter.
The accuracy threshold was `+1 pp`, so this narrowly failed the registered
EMA-vs-online accuracy gate; the other three comparison gates passed. Both KD
arms had four epochs with positive raw KD loss, KD-gradient norm and classifier
update norm, confirming the intended KD mechanism was active.

EMA-KD minus CE-only was `−0.83 pp` accuracy, `+0.0800` NLL,
`−0.00675` within-class distance, and `+0.00197` between/total scatter.
Accuracy and both geometry gates passed, but NLL exceeded the registered
`+0.05` limit. Therefore `screen_pass=false` and
`downstream_registration_eligible=false`. Do not tune weights, rerun on this
split, or proceed to discovery based on these results. This single-split,
four-epoch screen says EMA improves calibration/NLL and geometry relative to
online KD, but does not meet the predeclared accuracy margin; against CE-only,
the NLL regression makes the transfer non-competitive under the registered
criterion. It does not establish a population effect or novel-class benefit.

Machine report SHA-256:
`578F8B75CCBEBA64FF10D16815CBAC7B72D25454EC357B035F0FE36470753FD9`.
Student checkpoint SHA-256 values (CE / online-KD / EMA-KD):
`7BDB22A5078488E1ADF7A9D2E436BC5E145771F3089EE5A4C6647857FB40DB41`,
`56174B9ABA5C49C2117E133147F898110C02B96BEF8509A711AC39DE90B8CBFF`,
`C5DA6AC8A14F38D59737B91029D84376E32D0EFC4F2F6F51AA63A825BD8A09AC`.

The machine-readable per-arm metrics, all registered gates, and the full
mechanism audit remain in
`analysis/team_a_ema_teacher_student_transfer_20261205_s2195.json` (gitignored).
