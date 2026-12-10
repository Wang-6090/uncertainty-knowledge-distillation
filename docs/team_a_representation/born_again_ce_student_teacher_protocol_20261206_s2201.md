# Born-Again CE student-teacher known-only screen (seed 2201)

## Registration and rationale

This fresh-split Born-Again screen follows the invalid seed-2198 run and the
pre-registered CE encoder-LR stability screens on seeds 2199 and 2200. On both
stability splits, ResNet-18 teacher and student CE runs completed at encoder LR
scale 0.1, while scale 1.0 produced exactly zero selection features and was
stopped by the guard at epoch 1. This supports trying the already-tested 0.1
scale in a Born-Again comparison; it does not establish that distillation helps
or that 0.1 is globally optimal.

Hypothesis: on a new semantic-hard 60/40 CIFAR-100 class split, an independent
known-only ResNet-18 G0 CE teacher trained with encoder LR scale 0.1 can produce
a usable frozen teacher, and standard logits KD from G0 may improve the G1
student over a paired CE-only G1 control. The primary comparison is G1-KD vs
G1-CE, not teacher vs student. Closed-set Born-Again literature motivates only
the hypothesis; it is not evidence of GCD benefit.

## Frozen arms and recipe

Candidate seed `2201`; require a unique known-class set against every existing
semantic-hard split and stop on collision. Generate no replacement seed.

| Arm | Training objective | Encoder LR scale |
|---|---|---:|
| G0 CE teacher | hard-label CE only | 0.1 |
| G1 CE control | hard-label CE only | 0.1 |
| G1 Born-Again KD | CE + standard frozen-G0 logits KD, `alpha_kd=1`, `T=2` | 0.1 |

All arms use pretrained ResNet-18, ImageNet initialization, 64-pixel CIFAR
transforms, batch 64, `num_workers=0`, base/head LR 0.001, encoder LR 0.0001,
AdamW weight decay 0.0001, frozen BN running statistics, dropout 0.2, projection
dimension 128, and four epochs. Teacher EMA is off. Every numeric auxiliary
`alpha_*` is zero except the registered `alpha_kd=1` in G1-KD. G1 arms share
initialization, data order, transforms, and effective config except KD and
output/checkpoint paths; both load the same frozen G0 checkpoint. Student
teacher parameters must remain frozen and not receive updates.

Known training-source rows are split per class into 27,000 train (450/class),
1,500 selection (25/class), and 1,500 sealed monitor (25/class). All arms must
have identical ordered source-key hashes for each role. Fit on train only;
known selection accuracy alone chooses checkpoints. No calibration, unknown,
CIFAR test, discovery, or clustering data are constructed or traversed.

## Guard, endpoints, and stop rules

Every arm opts into the known-representation health guard. Each epoch's
selection features must be finite and non-collapsed (raw norm and across-sample
feature standard deviation above the implementation's numerical-zero cutoff);
the first minibatch CE encoder gradient must be finite and positive. Any guard
failure ends this run without retry or recipe/seed changes. A failure in G0
stops before G1; a G1-CE failure stops before KD. Keep the failure record and
completed history.

After all three arms complete and checkpoint/config files and role hashes are
frozen, evaluate each exactly once on the sealed known monitor. Report accuracy,
NLL, multiclass Brier, fixed 15-bin ECE, normalized within-class cosine
distance, and between/total scatter. The registered screen versus G1-CE
requires accuracy delta >= -1 percentage point, NLL delta <= +0.05, within
distance delta <= +0.02, between/total scatter delta >= -0.02, at least +1 pp
accuracy or at least -0.05 NLL, and verified nonzero KD mechanism. Passing is
only eligibility for a separately registered downstream/GCD study, not a
discovery claim. If any arm fails, do not open monitor.

## Artifacts and preflight

- Split: `splits/semantic_hard/seed2201/cifar100_60_40_semantic_hard.json`.
- Run dirs: `runs/team_a_born_again_student_teacher_20261206_s2201_{g0_ce_teacher,g1_ce_only,g1_born_again_kd}/`.
- Machine protocol/report: matching seed-2201 tag under ignored `analysis/`.
- Refuse to overwrite all targets; preserve partial/failure evidence.
- Before split generation, run `scripts/run_born_again_ce_student_teacher_replication.py --dry-run`;
  require candidate uniqueness, fresh target paths, cached pretrained weights
  hash, CUDA/runtime, strict model compatibility, exact paired recipe, and
  optimizer LR checks. Run focused tests and compilation before any fit.

## Execution log

Protocol registered before seed-2201 candidate generation. Preflight passed:
seed 2201 produced a unique semantic-hard class split, cached pretrained
ResNet-18 SHA matched torchvision (`F37072FD...`), CUDA was available, and
synthetic teacher/student strict load and paired model shapes passed. Runtime
was PyTorch 2.14.0+cu126 on CUDA. Runner explicitly asserted all three arms use
encoder LR scale 0.1 and the collapse guard. Focused tests: 18 passed; compile
and `git diff --check` passed.

Split SHA-256:
`89D6F5BCD2562B32D24624EADA86F50B298720AF608B70E0DBF66130CB4C0878`.
Train/selection/monitor ordered source-key hashes:
`771093D9A08D8845B9BBEEB5C595BD4CA95AC20A17932C57DEA67E2F5C4CDB7B`,
`FF2855A140550E9FA0A57C34EA812293F39641D333CCAF3A9125C28000EBA422`, and
`41966BFEF85D559EA6456D9B28873A9D34A2639431885925543496376AB07C1D`.
All role hashes matched all three saved training configs.

All arms completed four epochs and passed finite/non-collapsed selection
geometry and positive CE encoder-gradient checks. Selection-best epochs were
G0=4 (0.7127), G1-CE=4 (0.7107), G1-KD=3 (0.7347). G1 KD mechanism and zero
coefficient-scaled KD in the CE control were verified. All checkpoints/configs
were frozen and hashed before the first sealed-monitor read. No unknown/test/
discovery data were constructed or evaluated.

| Arm | Accuracy | NLL | Brier | ECE-15 | Within-class cosine dist. | Between/total scatter |
|---|---:|---:|---:|---:|---:|---:|
| G0 CE teacher | 0.7067 | 1.00272 | 0.40260 | 0.06845 | 0.23559 | 0.44118 |
| G1 CE control | 0.7020 | 0.98719 | 0.40626 | 0.06069 | 0.21727 | 0.47054 |
| G1 Born-Again KD | 0.7240 | 0.92173 | 0.38458 | 0.04606 | 0.20517 | 0.48269 |

G1-KD vs G1-CE: accuracy `+2.20 pp`, NLL `-0.06546`, Brier `-0.02168`, ECE
`-0.01462`, within-class distance `-0.01210`, scatter `+0.01215`. The registered
screen passed, including mechanism checks. This is one fresh split and a
known-only monitor screen; it supports a separate downstream study registration
but is not a new-class-discovery result or broad confirmation. Do not train on
or tune using this monitor. Report SHA-256:
`87BABD702F4C29887167B3A42637F823532DD747177A62D7A5A53695A60FA9CB`; protocol
JSON SHA-256:
`690C158C66FA93522A83461A7D4CCDCDA489DF0716415A56A3F7D9151C569E67`.
Checkpoint SHA-256s: G0 `5D2931C84F5A12A32BC606CDB0729348A8FABF68109FA3FBDE8B28127723BCEE`,
G1-CE `EF0FA383C5926D5EEF73A4FD1C1C4F083E5DCCEEFEBE8A482A8E233111079401`,
G1-KD `7AE2395387A2307AE903CB88C8EB8931F180C41AA2B0A9AD537AAB041F57BEC0`.
