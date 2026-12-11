# EMA-KD sealed-monitor student transfer protocol (seed 2197)

## Registration and question

This protocol is registered before generating seed 2197 or fitting models. It asks whether the previously observed EMA-KD
student NLL regression versus CE-only persists on an untouched, known-only sample subset when checkpoints are selected on a
separate subset. It is a single-split screening replication, not a population claim and not a novel-class discovery test.

The previous seed-2195/2196 runs remain stopped; no old-split tuning, retraining, calibration fit, or unknown/test/discovery
evaluation is permitted under this registration.

## Split and data roles

- Generate semantic-hard CIFAR-100 60/40 with `scripts/make_cifar100_splits.py --seed 2197`, writing the three protocol
  files under `splits/semantic_hard/seed2197/`. The semantic-hard file is the only one used for training.
- Before training, verify 60/40 disjoint classes, 3 known/2 novel per coarse superclass, no repeated known-class set among
  existing semantic-hard splits, and record the split SHA-256. Do not search for a more favorable seed.
- Restrict all model data to known-class CIFAR-100 training images. Stratify the 500 train images of each of 60 known
  classes into 450 train, 25 checkpoint-selection, and 25 sealed-monitor images (27,000 / 1,500 / 1,500 total).
  Train, selection, and monitor source keys must be pairwise disjoint and cover the 30,000 known training images.
- Teacher and all student arms must have identical ordered source-key hashes for each role. Selection is used only for
  accuracy-based checkpoint choice. The sealed monitor is not accessed during teacher/student fitting, epoch selection,
  threshold fitting, or calibration; after all final checkpoints are frozen, evaluate each student on monitor once.
- No CIFAR test set, unknown-class image, discovery pool, candidate export, or cluster labels may be constructed or read.

## Fixed training recipe and arms

- Teacher recipe: use the fixed 15-epoch known-only CIFAR-100 ResNet-34 EMA recipe from
  `runs/team_a_teacher_ema_20261205_s2196/train_teacher_config.json`: ImageNet-pretrained initialization, 64px CIFAR
  transforms, batch size 64, AdamW lr 0.001 / weight decay 0.0001, `alpha_unc=0.1`, paired loader RNG, EMA decay 0.99,
  all other configured loss weights unchanged. The online and EMA checkpoints come from the same trajectory and are each
  selected on the 1,500 selection samples by known top-1 accuracy.
- Student source recipe: `runs/team_a_ema_teacher_student_transfer_20261205_s2196_ce_only/train_student_config.json`.
  Keep ResNet-18, four epochs, temperature 2, initialization/data order/augmentation/optimizer fixed. Train three matched
  arms: CE-only (`alpha_kd=0`), standard KD with the online teacher (`alpha_kd=1`), and standard KD with the EMA teacher
  (`alpha_kd=1`). Other numeric `alpha_*` terms remain zero. Do not scan temperatures, KD weights, or calibration methods.
- Student checkpoint selection remains known-validation accuracy on the 1,500 selection rows. The monitor is not a
  checkpoint selector and is opened only after all three arms have completed.

## Endpoints and gates

On the sealed monitor, report accuracy, NLL, multiclass Brier, fixed 15-bin ECE, normalized within-class cosine distance,
and between/total scatter. The primary screening comparison is EMA-KD versus CE-only NLL. Retain the previously fixed gates:

1. EMA-KD accuracy drop versus CE-only no worse than 1 percentage point.
2. EMA-KD NLL increase versus CE-only no greater than 0.05.
3. EMA-KD normalized within-class-distance regression no greater than 0.02.
4. EMA-KD between/total-scatter drop no worse than 0.02.
5. For the EMA-vs-online transfer screen, EMA-KD accuracy gain at least 1 percentage point, NLL regression no greater than
   0.02, within-class-distance regression no greater than 0.02, and scatter drop no worse than 0.02.

These are predeclared screening gates, not confidence intervals. If EMA-KD fails versus CE-only, stop the student transfer
line; do not tune or enter discovery. Passing makes only a separately registered discovery screen eligible.

## Outputs, integrity checks, and run order

- Split: `splits/semantic_hard/seed2197/`; hash recorded after generation and before training.
- Teacher: `runs/team_a_ema_kd_sealed_monitor_20261206_s2197/`.
- Student arms: `runs/team_a_ema_kd_sealed_monitor_student_20261206_s2197_{ce_only,standard_kd_online,standard_kd_ema}/`.
- Student monitor report: `analysis/team_a_ema_kd_sealed_monitor_student_20261206_s2197.json` (git-ignored).
- Before teacher fitting, parse the exact config, run the known-role dry-run, verify role counts/source hashes, CUDA,
  pretrained checkpoint source/hash, and that every output path is absent. After teacher fitting, verify the saved role hashes
  and finalization markers before student dry-run. Student dry-run must verify the exact same role hashes and three arms.
- Only after these checks, run teacher, then all three students; the runner must finish all three fits before first monitor
  inference. Log commands, runtime, hashes, metrics and deviations in `EXPERIMENT_LOG.md`. Do not push or commit as part of
  this experiment.

## Registration status

Registered before seed-2197 generation. The monitor split helper, known-only bundle wiring, role hashing, runner checks,
tests, and dry-run results will be recorded below before training begins.

### Preflight (2026-12-06)

The generated split SHA-256 is `D252BA0D55329142A796EB66EEBF1ADCBE7119F0FAF202DFA89658220EB977C4`.
It has 60/40 disjoint classes, exactly three known fine classes in each of 20 coarse superclasses, and no repeated
known-class set among 144 semantic-hard split files. The CIFAR-100 train source is present. The cached ResNet-34
ImageNet checkpoint `resnet34-b627a593.pth` has SHA-256
`B627A593BCBE140C234610266FE4F8AE95EA42FC881D091C9B6052E6B1D0590F`, matching the prior registered runs.
CUDA is available on an NVIDIA GeForce RTX 4060 Laptop GPU; runtime is Python 3.11 / torch 2.14.0+cu126.

The exact CLI was parsed through `train.build_parser()` and `build_known_only_teacher_bundle`: role counts are
27,000/1,500/1,500, with train/selection/monitor ordered source-key hashes
`F229170FEC46F91FE1DD014C0E974741168A3F5292C9C8E62022F3A8B03E8DAB`,
`B67358A60D28C08CDCCE99F8AA237DCF818F00AC92DF2BEAA145878BB4787FFE`, and
`4D971EFB8F2D9AD4321DFA2EF0747CEBEFD43F9C21526A3BF9BC9513308F3788`. Code inspection confirms the fit and
checkpoint-selection paths receive only train and selection; monitor is used only to compute the stored identity hash
until the final student report. All teacher/student/report output paths were absent. `git diff --check`, Python compile,
and 54 focused tests passed. Before training, the transfer runner's `screen_pass` was corrected to require all registered
gates rather than only its first five insertion-ordered EMA-vs-online/mechanism gates.

Teacher command:

```text
python train.py train_teacher --dataset cifar100 --data-root data --split-path splits/semantic_hard/seed2197/cifar100_60_40_semantic_hard.json --num-known 60 --seed 2197 --image-size 64 --transform-profile cifar --batch-size 64 --num-workers 4 --backbone resnet34 --pretrained --device cuda --work-dir runs/team_a_ema_kd_sealed_monitor_20261206_s2197 --epochs 15 --lr 0.001 --weight-decay 0.0001 --alpha-unc 0.1 --teacher-ema-decay 0.99 --paired-teacher-loader-rng --known-only-teacher-data --known-monitor-split --teacher-ckpt ./runs/teacher.pt
```

Training has not yet started at this preflight entry; append execution results and any deviations without changing the
registered recipe or gates.

### Execution and sealed-monitor result (2026-12-06)

The registered run completed without recipe deviations. The 15-epoch known-only ResNet-34 teacher run produced online
and EMA checkpoints with SHA-256 `F19617DADC249839B3560FA737A9333DCF3D11133544859E8D0E5232352CC0E2` and
`65B52084A62DE66080C36660DC7ACDB4EAF2584DCF17FEE48DDE6A3CAE5ABED2`; selection-best epochs were 14 and 8,
respectively. Each student completed all four registered epochs, with no teacher fit calls. Selection-best student
epochs/accuracies were CE 4 / 0.7100, online-KD 3 / 0.6807, and EMA-KD 4 / 0.7040. The three student checkpoint
SHA-256 values (CE, online-KD, EMA-KD) are `32DA189002ED8379DB426A94CB2483B3EF80D9302252BDC705FBD437A6B613E1`,
`2F8F353C6018AD8E1ED7078B134F67729F85D62A42DEAA912CE9F2100C55ADDC`, and
`A5497CB78F334B0EFBE398D7373B981CAA5A4F47B096CEF044278FD1CC178324`.

Only after all three checkpoints were frozen, the runner evaluated exactly 1,500 monitor samples once. Split and role
hashes match preflight. The report confirms `unknown_test_dataset_constructed=false`,
`unknown_test_examples_iterated=false`, `teacher_fit_calls=0`, and `monitor_evaluated_only_after_all_arms_completed=true`.
The ignored machine-readable report is `analysis/team_a_ema_kd_sealed_monitor_student_20261206_s2197.json`, SHA-256
`BC6CE57A69A7D561EC083C9AF3455FADC6376E7D9032F182E29F3A97DD511D70`.

| Arm | Accuracy | NLL | Brier | ECE (15 bins) | Within cosine distance | Between/total scatter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CE-only | 0.7200 | 0.95766 | 0.39696 | 0.06380 | 0.219401 | 0.465787 |
| Standard KD, online teacher | 0.6900 | 1.10580 | 0.42496 | 0.08793 | 0.219726 | 0.457057 |
| Standard KD, EMA teacher | 0.7013 | 1.04517 | 0.41050 | 0.04954 | 0.220369 | 0.462294 |

The EMA-vs-online screen passed all four comparison gates: accuracy `+1.133 pp`, NLL `-0.06063`, within-distance
`+0.000643`, and scatter `+0.005237`. Both KD arms passed the registered mechanism-verification check. However, versus
CE-only, EMA-KD accuracy was `-1.867 pp` and NLL was `+0.08751`; these fail the registered maximum accuracy drop of
1 pp and NLL increase of 0.05. Within-distance regression (`+0.000968`) and scatter change (`-0.003493`) pass their
geometry gates. Overall `screen_pass=false` and `downstream_registration_eligible=false`. Thus EMA improves over
online KD on this one sealed split, but it does not establish non-inferiority to CE-only and does not clear the bar for
downstream discovery. This is a single-split screen of 1,500 known samples, not a population-level claim or evidence of
novel-class discovery performance.

Per-epoch raw KD diagnostics (recorded even for the CE arm, where `alpha_kd=0` and KD is not an optimization term):

- CE-only raw KD loss: `[4.93005, 3.21683, 2.89392, 2.82431]`; raw KD gradient norm:
  `[22.7916, 22.1833, 21.7860, 21.9389]`.
- Online-KD raw KD loss: `[3.76900, 2.24435, 1.84217, 1.63262]`; raw KD gradient norm:
  `[23.0595, 19.6587, 17.0930, 15.8117]`.
- EMA-KD raw KD loss: `[2.87210, 1.52495, 1.23523, 1.07976]`; raw KD gradient norm:
  `[20.0563, 16.4343, 14.2243, 12.5889]`.

These diagnostics establish that the intended KD mechanism was active in the two KD arms; they do not identify the cause
of CE-relative NLL degradation. No monitor-based tuning, calibration, rerun, or discovery evaluation is permitted under
this registration. Following the stop rule, the student-transfer line stops here; a new hypothesis requires a new
registration and fresh independent data roles. The experiment and all associated local changes remain uncommitted and
unpushed.
