# Independent EMA teacher-to-student replication (seed 2196, 2026-12-05)

## Question and rationale

The completed seed-2195 screen found that a known-only EMA teacher passed its
teacher-quality gates, while the three-arm student screen narrowly failed the
EMA-versus-online accuracy margin and failed the EMA-versus-CE NLL margin.
Those results do not justify tuning on seed 2195. This separately registered
replication asks whether the same fixed EMA recipe and student-transfer
criteria reproduce on one independent semantic-hard CIFAR-100 60/40 split.
It is a bounded replication, not a new method or a discovery claim. No
uncertainty/KD weight search, ensemble, or unknown-class evaluation is planned.

## Registered split and teacher stage

- Allocate semantic-hard seed `2196` at
  `splits/semantic_hard/seed2196/cifar100_60_40_semantic_hard.json` using
  `scripts/make_cifar100_splits.py`. Before training, record its SHA-256,
  confirm 60 known/40 novel classes with three known and two novel fine classes
  per coarse superclass, and verify its known-class set differs from every
  existing semantic-hard split. Do not search seeds to obtain a favorable
  assignment.
- Use the exact known-only ResNet-34 EMA teacher recipe from seed 2195:
  CIFAR-100, pretrained initialization, 64-pixel CIFAR transforms, batch 64,
  four workers, 15 epochs, AdamW `lr=0.001`, `weight_decay=0.0001`,
  `alpha_unc=0.1`, paired teacher-loader RNG, EMA decay `0.99`, all other
  numeric auxiliary loss weights zero. Online and EMA checkpoints are selected
  separately by known-validation accuracy from the same trajectory.
- Teacher training and audit may use only the 27,000 known-train and 3,000
  known-validation rows from CIFAR-100 training data. Unknown/test/discovery
  datasets must not be constructed or iterated. Do not overwrite existing
  split, run, or report outputs.
- Outputs: `runs/team_a_teacher_ema_20261205_s2196/` and
  `analysis/team_a_teacher_ema_20261205_s2196_known_only.json`.
- Teacher EMA quality gate, relative to its paired online checkpoint: accuracy
  at least `+1.0 pp`; NLL regression no more than `+0.02`; normalized
  within-class cosine-distance regression no more than `+0.02`; and
  between/total scatter regression no worse than `-0.02`. Provenance and
  completed EMA finalization must also pass. A failure stops this seed's
  transfer stage; do not tune or retry.

## Student-transfer stage (conditional, fixed in advance)

If and only if the seed-2196 EMA teacher passes the preceding gate, run the
existing `scripts/run_teacher_ema_student_transfer.py` protocol on the same
split with three fresh, matched four-epoch ResNet-18 student arms: CE-only,
standard KD from the online teacher, and standard KD from the EMA teacher.
Reuse the established seed-2195 student source configuration; change only the
registered seed, split, teacher paths, output tag, and derived paths. Keep
optimizer, initialization, data order, temperature, known-validation
checkpoint selection, and all other loss settings fixed. Dry-run and inspect
the 27,000/3,000 row counts, three arm definitions, zero teacher-fit calls,
and absent output paths before training.

The transfer screen passes only if EMA-KD versus online-KD has accuracy gain
at least `+1 pp`, NLL regression no more than `+0.02`, within-class-distance
regression no more than `+0.02`, and between/total-scatter drop no worse than
`0.02`. Downstream-registration eligibility additionally requires EMA-KD
versus CE-only accuracy drop no more than `1 pp`, NLL increase no more than
`0.05`, within-class-distance regression no more than `0.02`, and
between/total-scatter drop no more than `0.02`. Mechanism checks require
positive KD loss, KD gradient, and classifier update in each epoch of both KD
arms. A failed gate ends the branch: do not tune, repeat, or evaluate
unknown/test/discovery on this split.

## Interpretation and recordkeeping

This single independent split can show whether the seed-2195 screening result
was split-specific; it cannot establish a population effect. Discovery is
outside this protocol even if the student gate passes and would require a
separate registration. Before running, verify cached CIFAR-100 and pretrained
weights, CUDA, output-path absence, CLI/config agreement, exact known-only
data construction, and the audit's label/data boundary. Record commands,
software/runtime, hashes, deviations, and results in `EXPERIMENT_LOG.md`.
Do not push or commit as part of this run.

## Status

Protocol recorded before generating the seed-2196 split. The split was created
with the existing generator; its SHA-256 is
`E53D330F0D29F4BAD7C77D1F9E0009D4F21365998AE711CFFA754AAB5C1C216D`.
Its 60 known/40 novel class lists are disjoint, each coarse superclass has
exactly 3 known and 2 novel fine classes, and the known-class set differs from
all 142 previously present semantic-hard split files. The generator also
created the sibling random and semantic-isolated protocol files in the new
seed directory; the registered run uses only the semantic-hard file.

Preflight: the actual known-only teacher bundle produced 27,000 train and
3,000 validation rows, with `include_unknown=false` on both datasets. CIFAR-100
training data are present; CUDA is available on an NVIDIA GeForce RTX 4060
Laptop GPU (6,661 MiB free at preflight). Runtime is Python 3.11.7,
torch 2.14.0+cu126, torchvision 0.29.0+cu126. The cached ImageNet ResNet-34
weights are `resnet34-b627a593.pth`, SHA-256
`B627A593BCBE140C234610266FE4F8AE95EA42FC881D091C9B6052E6B1D0590F`.
The registered run directory and audit output were absent before launch. The
effective parser configuration was checked against the fixed recipe; no
unknown/test/discovery dataset is constructed by the selected known-only
bundle path. The gates and three student arms remain frozen as above.

Execution and decisions will be appended below without changing the registered
gates.

### Teacher result (2026-12-05)

The registered 15-epoch run completed without deviations. Online and EMA best
epochs were 13 and 14. The read-only audit evaluated the same 3,000
known-validation rows; online accuracy/NLL were `59.80% / 1.8951` and EMA were
`65.80% / 1.5519`. EMA-minus-online accuracy was `+6.00 pp`, NLL `−0.3432`,
normalized within-class cosine-distance `+0.00162`, and between/total scatter
`+0.01263`. All four registered quality gates passed. The report states
27,000/3,000 known rows, `unknown_test_dataset_constructed=false`,
`unknown_test_examples_iterated=false`, and `student_trained=false`.

This authorizes only the pre-registered seed-2196 student-transfer screen
below; it does not establish student transfer or discovery benefit. The
machine-readable audit is
`analysis/team_a_teacher_ema_20261205_s2196_known_only.json` (git-ignored).
Its SHA-256 is `2A5594C9125E77D93FCD1A61C2E14116FF7E2F0CBF599EF2495E1F6D1FE2244D`.

### Student-transfer result (2026-12-05)

The exact dry-run passed: 27,000/3,000 known-only rows, 422 training batches
per epoch, three registered arms, zero teacher-fit calls, and no unknown/test
dataset construction. All arms completed four epochs and were selected on
known-validation accuracy. The machine report confirms that unknown/test data
were not constructed or iterated and both KD arms had positive KD loss,
KD-gradient norm, and classifier update norm in every epoch.

| Arm | Accuracy | NLL | Within-class cosine distance | Between/total scatter |
|---|---:|---:|---:|---:|
| CE-only | 70.20% | 1.0367 | 0.22968 | 0.43467 |
| Standard KD + online teacher | 68.37% | 1.1631 | 0.22137 | 0.43766 |
| Standard KD + EMA teacher | 70.47% | 1.1307 | 0.22072 | 0.43967 |

EMA-KD versus online-KD was `+2.10 pp` accuracy, `−0.0324` NLL,
`−0.00066` within-class distance, and `+0.00201` between/total scatter; all
four transfer-screen gates passed. EMA-KD versus CE-only was `+0.27 pp`
accuracy, `+0.0941` NLL, `−0.00896` within-class distance, and `+0.00500`
scatter. The NLL increase exceeded the registered `+0.05` non-inferiority
limit, so `screen_pass=true` for EMA-vs-online but
`downstream_registration_eligible=false`. Stop this branch here: do not tune,
repeat, or run discovery/unknown/test evaluation on seed 2196. The replication
shows that the EMA checkpoint's advantage over online KD did reproduce on
this independent split under the registered accuracy/NLL/geometry gates, but
EMA-KD did not meet the registered NLL non-inferiority criterion versus
CE-only. This does not establish novel-class discovery benefit.

Machine report SHA-256:
`54BA46F8E8AC616FEA72481716BF509972DF3F1A8AB9482E2E0CFA996E04C2FD`.
