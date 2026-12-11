# EMA teacher logit-rank complementarity audit (2026-12-05)

## Question and exploratory scope

The completed seed-2189 neighborhood audit found a modest same-label
neighborhood improvement for the EMA teacher over the online teacher, but no
meaningful improvement in the EMA-KD student. This read-only exploratory audit
asks a narrower question: on known-validation examples misclassified by the
CE-only student, does the EMA teacher rank the true known class better than
the online teacher, and how do both compare with CE?

This is a retrospective diagnostic on existing frozen checkpoints, not a
confirmatory experiment. It reuses seed 2189 and is not an independent
replication. Results will not select a training treatment, checkpoint,
threshold, or hyperparameter and will not alter the registered stop decision
for EMA-to-student transfer.

## Fixed inputs and protocol

Use the semantic-hard CIFAR-100 seed-2189 split and these existing artifacts:

| Role | Configuration | Checkpoint |
|---|---|---|
| Online teacher | `runs/team_a_teacher_ema_20261201_s2189_confirmation/train_teacher_config.json` | `teacher.pt` |
| EMA teacher | same teacher config | `teacher_ema.pt` |
| CE-only student | `runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_student_config.json` | `student.pt` |

Validate split hash, run seed and recipe, selected epoch/history, and checkpoint
class mapping before inference. Construct only the CIFAR-100 training dataset
filtered to the 60 known classes and use the registered deterministic 3,000
known-validation rows with the existing CIFAR evaluation transform. Verify
that all three models receive identical sample IDs and mapped labels.

After inference, define the subgroup as rows where the CE-only student's
top-1 prediction is not the mapped known label. For all rows, CE-error rows,
and CE-correct rows, report true-class rank (ties use one plus the number of
strictly larger logits), mean reciprocal rank, top-1/top-5/top-10 rates, and
mean true-class probability for each model. On CE-error rows, report paired
online-teacher-versus-CE and EMA-teacher-versus-CE rank better/equal/worse
rates and mean rank advantage. No new pass/fail gate is defined.

Unknown/test datasets must not be constructed or iterated. Labels may only be
used post-inference to define the CE-error groups and compute the registered
rank summaries. Do not train, recalibrate, reselect checkpoints, change
defaults, resume EMA-KD, or scan treatments based on the result. Preserve the
known-only/retrospective limitations in any interpretation.

## Interpretation boundary

An EMA teacher ranking the true class better than the online teacher on this
CE-error subgroup would establish only a descriptive difference in known-class
logit ordering on one reused split. It would not demonstrate general
complementarity, a causal EMA effect, better student transfer, or novel-class
discovery utility. If EMA and online are similar or both lag CE's full ranking,
that is also descriptive and does not invalidate the prior EMA checkpoint
quality or stop decisions.

## Result

The exploratory audit completed on CUDA. It reloaded the registered online
teacher (selected epoch 13), EMA teacher (epoch 15), and CE-only student
(epoch 4), and evaluated the same 3,000 known-validation rows. The CE-error
subgroup contains 799 rows; the remaining 2,201 are CE-correct. Input split,
configuration/history, checkpoint class mapping, sample identity, and label
alignment checks passed. The online checkpoint itself does not serialize its
selected epoch; epoch 13 is confirmed by its saved config/history.

On the 799 CE-error rows, EMA teacher top-1 true-class rate is `29.91%` versus
`25.91%` for online teacher, and mean reciprocal rank is `0.4694` versus
`0.4453`. EMA's mean true-class rank is `6.43` versus `6.68` for online. This
does not translate to a stronger broad ranking: EMA top-5 is `66.58%`, slightly
below online's `67.21%`, and both trail CE's `77.22%` on these same rows. EMA
top-10 is `80.73%` versus online `79.35%`; both trail CE's `90.61%`.

Paired EMA-versus-online true-class rank is better/equal/worse on
`37.67%/30.66%/31.66%` of CE-error rows, with mean rank advantage
`+0.255` classes (positive means EMA has a lower/better rank). This average
benefit is not a majority of examples and coexists with lower top-5 coverage.
On all 3,000 rows, EMA also exceeds online on top-1 (`63.77%` vs `61.30%`)
and MRR (`0.7423` vs `0.7251`), while CE remains higher on all-row top-5
(`93.93%` vs EMA `87.37%`).

Interpretation: the EMA teacher has somewhat more first-choice corrective
signal on CE errors, but its full class ranking remains weaker than CE on this
subgroup. This does not establish student-transfer utility, causal benefit,
or novel-class/GCD relevance; it is one reused split with no confidence or
significance claim. No method/training arm is selected from this result. Keep
the registered EMA-to-student stop decision; do not resume EMA-KD, tune
weights, evaluate unknown/test rows, or change defaults.

The read-only report is local/gitignored at
`analysis/team_a_ema_teacher_rank_complementarity_20261205_s2189.json` (SHA-256
`CA4FED381B7F521D30F5AABB59665EA0C2C1BCE4F901E2DF5319E6331FD74183`). The
runner compiled and preflighted against the registered epochs before model
inference; focused rank/complementarity tests passed (`7 passed` including the
existing rank-audit tests). Unknown/test construction and iteration flags are
false in the report.
