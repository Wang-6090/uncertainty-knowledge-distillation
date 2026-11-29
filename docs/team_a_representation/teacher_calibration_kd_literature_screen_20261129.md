# Teacher calibration for KD: literature screen and known-only diagnostic (2026-11-29)

## Question and scope

The preceding KD-scale audit found that reducing `alpha_kd` from `1.0` to
`0.5` recovers some of standard KD's known-class loss, while remaining below
the matched CE-only student. This screen checks whether teacher logit
calibration is a distinct, evidence-backed next intervention, or whether the
current KD temperature and previous temperature work already cover it.

This was a literature/code review plus a read-only known-only calibration
diagnostic on the frozen seed `2185` teacher. It did not train a model, choose
a checkpoint, fit a temperature, use an unknown/test example or label, or
change code/configuration.

## Literature reviewed

Kim, Park, Lee, and Kwak, “The Role of Teacher Calibration in Knowledge
Distillation,” IEEE Access 13 (2025), 115548–115557,
doi: `10.1109/ACCESS.2025.3585106`, arXiv:`2508.20224`.

The method applies a separate temperature-scaling factor to teacher logits to
reduce overconfidence before they are used as KD targets. In the CIFAR-100
experiments the student/standard-KD temperature is `4`, while the teacher
calibration factor is fixed to `1.5`; the authors report the latter uniformly
for their “KD + Ours” experiments. They also report that a slightly
underconfident teacher can help when the one-hot CE label is combined with the
soft target. On the CIFAR-100 table, reported standard-KD gains vary by pair
from `+0.13` to `+2.17` percentage points. The paper also reports a correlation
between teacher ACE and student accuracy across 17 teachers. These are closed-
set classification/compression results; they do not establish transfer to
our semantic-hard novel-class discovery endpoint.

Sources:

- arXiv abstract and full HTML: <https://arxiv.org/abs/2508.20224> and <https://ar5iv.labs.arxiv.org/html/2508.20224>
- IEEE DOI: <https://doi.org/10.1109/ACCESS.2025.3585106>
- Crossref/OpenAlex/Semantic Scholar metadata were cross-checked; arXiv ID is `2508.20224`.

## Repository/code audit

The training loss in `novel_discovery/uncertainty_kd.py` computes teacher
probabilities as `softmax(teacher_logits / T)` and student log-probabilities as
`log_softmax(student_logits / T)`, with the same KD temperature `T` and the
usual `T^2` factor. The current Team A recipe uses `T=2`. There is no separate
teacher-calibration-temperature argument or target-calibration stage.

`train.py --temperature-calibration` is a separate downstream post-processing
option: it fits a temperature from validation outputs after student training
for score/calibration use. It does not calibrate the teacher targets used by
the training KD loss, so it must not be cited as prior coverage of the paper's
mechanism. Prior reports did use KD temperatures in their fixed recipes, but
the evidence and decision rules explicitly do not justify another temperature
scan.

## Fixed-checkpoint diagnostic

Re-evaluated the frozen seed `2185` ResNet-34 teacher on the same deterministic
`3,000` known-validation images used in the KD confirmation. Only the
registered known-class CIFAR training dataset was instantiated and filtered
to its known validation indices. No test split or unknown-pool dataset was
instantiated or iterated. The temperatures below were descriptive fixed
points only: `1.0` (raw logits), `1.5` (the paper's calibration factor applied
to raw logits), `2.0` (the repository's existing KD temperature), and `3.0`
(the effective teacher temperature if `1.5` were added on top of the existing
`T=2` KD softening). No value was fitted or selected.

Top-1 accuracy is unchanged because scalar temperature scaling preserves
class ordering. NLL and Brier score use the known labels post-inference; ECE
uses 15 equal-width bins over max-class confidence, and ACE uses 15 adaptive
equal-count bins per class.

| Effective temperature | Accuracy | NLL | Brier | Top-label ECE (15 bins) | Classwise ACE (15 bins) |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 61.23% | 1.8603 | 0.5778 | 0.1914 | 0.00727 |
| 1.5 | 61.23% | 1.5142 | 0.5334 | 0.0869 | 0.00670 |
| 2.0 | 61.23% | 1.4618 | 0.5245 | 0.0370 | 0.00705 |
| 3.0 | 61.23% | 1.6539 | 0.5802 | 0.2053 | 0.01058 |

The teacher at raw temperature 1 is markedly overconfident under the top-label
ECE/NLL diagnostics. The repository's current `T=2` softening already reduces
that error substantially on this split. If the paper's fixed factor `1.5` is
applied in addition to `T=2`, the effective target temperature is `3`; that
point is underconfident by top-label ECE and has worse NLL/Brier than `T=2`.
The classwise ACE ranking is not identical, which reinforces that calibration
conclusions depend on the metric and that this one split is diagnostic only.

## Decision

Do not add a teacher-calibration option or launch a KD training run from this
screen. Although the paper's separate teacher temperature is mechanistically
distinct from student/teacher-shared KD temperature, the local `T=2` already
addresses much of the raw teacher overconfidence on the measured known set;
blindly multiplying by `1.5` would create a substantially softer target. The
paper's underconfidence result is a plausible competing hypothesis, but it is
not enough to override the existing stop rule against temperature scans or to
claim novelty in our discovery setting.

A follow-up read-only source scan found no teacher MixUp/CutMix training option
in the current `fit_teacher` path. The paper's MixUp comparison changes the
teacher's accuracy and training recipe as well as its calibration, so copying
that row would not isolate calibration. The existing teacher-budget study
already shows that merely training the current recipe longer produces mixed
generalization/NLL and does not make its KD student beat CE. A teacher recipe
change could still be a distinct future question, but it needs its own
known-only teacher-quality gate before any student transfer; it should not be
bundled into this calibration screen or presumed to help discovery.

The measured seed is also a weak teacher (`61.23%` known-validation accuracy)
and the calibration diagnostic cannot fix its teacher-error rate or establish
unknown-class geometry. Continue to prioritize the known-only teacher-quality
and representation bottleneck; do not revisit the same teacher with another
temperature, `alpha_kd`, uncertainty weight, or target-repair grid. A future
calibration experiment would require a separate written rationale and a
pre-registered comparison against matched CE, standard KD, and the current
`alpha_kd=0.5` control, followed by the existing downstream gate; this screen
does not authorize that run.

## Reproducibility and limitations

- Frozen checkpoint: `runs/team_a_kd_scale_confirmation_20261128_s2185_teacher/teacher.pt`.
- Configuration and split: the corresponding `config.json` and
  `splits/semantic_hard/seed2185/cifar100_60_40_semantic_hard.json`.
- The diagnostic was executed in-memory using the repository's known-only
  dataset, deterministic CIFAR transform, loader, and teacher loader; no
  output file or model artifact was created.
- Results describe one known-validation split. ECE/ACE estimates depend on bin
  definitions and sample size. No student was trained, so no KD or discovery
  benefit can be inferred.
