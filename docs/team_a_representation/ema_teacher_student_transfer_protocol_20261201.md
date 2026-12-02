# EMA teacher-to-student transfer screen (2026-12-01)

## Question and stage

After the fixed `0.99` EMA teacher checkpoint passed the known-only quality
gate on semantic-hard seeds `2188` and `2189`, ask whether that checkpoint
quality improvement transfers to a student through the existing standard
logits-KD objective. This is a one-split screening comparison on seed `2189`,
not a discovery experiment or a claim about the proposed uncertainty-KD method.
It changes no default training recipe.

## Registered arms and controls

Use the same seed-`2189` semantic-hard CIFAR-100 60/40 split and full
27,000-row known training set for three ResNet-18 student arms, each trained
for four epochs with the existing CE/KD-only recipe:

| Arm | Objective | Frozen teacher |
|---|---|---|
| `ce_only` | CE, `alpha_kd=0` | online checkpoint loaded but contributes no KD loss |
| `standard_kd_online` | CE + standard logits KD, `alpha_kd=1` | online `teacher.pt` |
| `standard_kd_ema` | CE + standard logits KD, `alpha_kd=1` | EMA `teacher_ema.pt` |

All student settings, initialization seed, data order, optimizer, temperature,
known-validation accuracy checkpoint selection, and four-epoch budget are
identical. The only KD treatment difference is the frozen teacher checkpoint;
CE is the no-KD utility reference. Feature/rejection KD, all auxiliary losses,
unknown-pool training, calibration, discovery, and unknown/test evaluation are
disabled. Teacher checkpoints/configuration and the student recipe are hashed
into a protocol record before fitting. The runner must make zero teacher-fit
calls and refuse pre-existing output paths.

## Known-only audit and gates

Evaluate reloaded best student checkpoints on the same deterministic 3,000
known-validation examples. Report accuracy, NLL, normalized within-class
cosine distance, between/total scatter, paired deltas, and per-epoch KD loss,
KD gradient, and classifier-update norms. No unknown/test dataset may be
constructed or iterated.

The EMA-transfer screen passes only if the `standard_kd_ema` student improves
accuracy by at least `1 pp` versus `standard_kd_online`, does not worsen NLL by
more than `0.02`, does not regress within-class distance by more than `0.02`,
and does not reduce between/total scatter by more than `0.02`; both KD arms
must also have nonzero KD loss, KD gradients, and classifier updates in all
four epochs. These are screening thresholds, not confidence intervals.

Proceed to a separately preregistered downstream detection/discovery study
only if the screen passes and the EMA-KD student is not materially worse than
CE-only: accuracy drop no greater than `1 pp`, NLL increase no greater than
`0.05`, within-class distance regression no greater than `0.02`, and
between/total scatter drop no greater than `0.02`. Otherwise stop this transfer
path without changing KD defaults or scanning weights. Even a pass would only
justify downstream evaluation; it would not prove novel-class discovery gains.

## Reproduction

Runner: `scripts/run_teacher_ema_student_transfer.py`, tag
`team_a_ema_teacher_student_transfer_20261201_s2189`. The known-only student
source recipe is the previously used CE/KD-only ResNet-18 configuration at
`runs/team_a_frozen_encoder_student_transfer_20261128_s2184_ce_only/train_student_config.json`;
seed, split, output paths, and the registered teacher checkpoints are supplied
explicitly by the runner. Dry-run must report exactly three arms, 27,000 known
training rows, four epochs, and zero teacher-fit calls before training starts.

## Completed screen and decision (2026-12-02)

The first execution was paused during the EMA arm, then safely resumed. The
resume reused the completed CE-only and online-KD arms and trained only the
missing EMA-KD arm. All three arms completed four epochs; the frozen best
checkpoints were reloaded and evaluated on the same 3,000 known-validation
examples. The audit reports zero teacher-fit calls and no unknown/test dataset
construction or iteration.

| Metric | CE-only | Online-KD | EMA-KD |
|---|---:|---:|---:|
| Known-validation accuracy | 73.37% | 71.70% | 71.67% |
| NLL | 0.9422 | 1.0236 | 1.0152 |
| Normalized within-class cosine distance | 0.2310 | 0.2303 | 0.2252 |
| Between/total scatter | 0.4404 | 0.4332 | 0.4399 |

EMA-KD minus online-KD was `−0.03 pp` accuracy, `−0.0084` NLL,
`−0.0051` within-class distance, and `+0.0067` between/total scatter. Both KD
arms had nonzero KD loss, KD-gradient norm, and classifier-update norm in all
four epochs. The mechanism gate and the three non-accuracy transfer gates
passed, but the registered `+1 pp` accuracy gate failed. Against CE-only,
EMA-KD was `−1.70 pp` accuracy and `+0.0730` NLL; therefore the CE performance
protection gate also failed. The overall screen and downstream-registration
eligibility are both false.

Decision: stop this EMA-to-student transfer path. Do not launch downstream
detection/discovery, scan KD weights, or change defaults. These are single
split screening results, not evidence about the proposed uncertainty-KD method
or a claim of general EMA ineffectiveness.

The local machine-readable report is git-ignored at
`analysis/team_a_ema_teacher_student_transfer_20261201_s2189.json`; its SHA-256
is `46DC3ED99388E1E7F774462AF55C2B273079BBAFF7566D10309ABFF488540E5E`.
The local protocol record is `analysis/team_a_ema_teacher_student_transfer_20261201_s2189_protocol.json`.
The source student config SHA-256 is
`652625664A29DD6C704D073AECAAB78FFCAE315E06B721D77A1DC361568236A4`,
`train.py` SHA-256 is
`B62085C2F4BAAD1E99985D7F481A1E22CF40D011338612D197DAB6A3F315D9FC`,
and the runner SHA-256 is
`BEDAEECA11AB93688BE30D8A0340CC6B1CDB59EF5896DF5F386A988912E503F9`.
