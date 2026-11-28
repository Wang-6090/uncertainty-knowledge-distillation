# Teacher uncertainty shared-encoder ablation (seed 2183)

## Question

The teacher's uncertainty loss is applied to an uncertainty head fed by the
same backbone features as the classifier. Although its target is detached,
`alpha_unc * L_unc` can therefore update the shared encoder. The 2026-11-27
budget pilot showed that simply training the existing teacher longer did not
make standard KD beat CE. This fresh known-class pilot tests whether the
uncertainty auxiliary objective itself is a source of teacher degradation.

## Fixed comparison

Both arms use a newly generated semantic-hard CIFAR-100 60/40 split, seed
`2183`, ResNet-34 ImageNet initialization, CIFAR transforms, all 27,000
known-training rows, batch size 64, AdamW with learning rate `0.001`, weight
decay `0.0001`, 15 epochs, the same initialization seed and data order, and
the same defaults for every other teacher loss. The only material treatment
is `alpha_unc`:

| Arm | `alpha_unc` | Purpose |
|---|---:|---|
| `unc_off` | 0.0 | classification-only teacher control |
| `unc_on` | 0.1 | existing teacher recipe |

No student is trained in this stage. The primary gate is known-validation
accuracy and NLL; known-train accuracy diagnoses fit/generalization. A
secondary known-validation geometry report is descriptive. Unknown/test labels
cannot select an arm, checkpoint, or coefficient.

## Interpretation gate

The uncertainty objective is a candidate teacher-quality confound only if
`unc_off` improves known-validation accuracy and NLL versus `unc_on` on this
fresh split, while the arms have matching protocol fields elsewhere. A
one-split result is exploratory and does not justify replacing formal
teachers or starting a new KD treatment. If the gate fails, stop attributing
the formal teacher weakness to `alpha_unc` and keep the current diagnosis
focused on teacher capacity/recipe and target mismatch.

## Reproduction and safeguards

Runner: `scripts/run_teacher_uncertainty_shared_encoder_ablation.py`. It refuses
existing split, run, protocol, and report paths, writes the exact commands and
materialized difference check before training, and does not train a student.
The known-only evaluator is
`scripts/audit_teacher_uncertainty_shared_encoder_ablation.py`; its output is
kept in the ignored `analysis/` directory while this protocol and the summary
are versioned.

## Result (2026-11-28)

Both arms completed all 15 epochs on the same split and known train/validation
rows. The material training difference was `alpha_unc`; output/checkpoint paths
and the derived `best_val_known_acc` field naturally differ. Both selected
epoch 14. No unknown/test examples were iterated by the evaluator.

| Known-only metric | `unc_off` | `unc_on` | `unc_off - unc_on` |
|---|---:|---:|---:|
| Train accuracy | 84.85% | 78.95% | +5.90 pp |
| Train NLL | 0.9523 | 0.7627 | +0.1895 |
| Validation accuracy | 64.57% | 61.97% | +2.60 pp |
| Validation NLL | 1.9712 | 1.7955 | +0.1757 |

The pre-registered gate fails: disabling the auxiliary uncertainty objective
improves known-validation accuracy but worsens NLL. This is an accuracy/NLL
tradeoff, not evidence that `alpha_unc` is an unambiguous teacher
quality confound. Although aggregate NLL is lower with uncertainty-on, that
does not by itself establish better probability calibration; the one-seed
result cannot establish a general mechanism. Geometry also does not identify
a clear winner: the uncertainty-on arm has lower within-class and nearest-
center cosine distance on both train and validation, while accuracy is lower.

### Calibration follow-up (frozen-checkpoint, known-only)

To explain the NLL/accuracy disagreement without fitting a temperature or
training another model, the same deterministic predictions were summarized
with 15 equal-width top-confidence ECE bins, multiclass Brier score, and NLL
conditioned on whether the top-1 prediction was correct. Validation results:

| Metric | `unc_off` | `unc_on` | Direction |
|---|---:|---:|---|
| ECE (15 fixed bins) | 0.1738 | 0.1931 | uncertainty-on worse |
| Multiclass Brier | 0.5273 | 0.5652 | uncertainty-on worse |
| Mean confidence | 0.8193 | 0.8127 | similar |
| Incorrect prediction fraction | 35.43% | 38.03% | uncertainty-on worse |
| NLL on correct predictions | 0.1291 | 0.1273 | nearly equal |
| NLL on incorrect predictions | 5.3277 | 4.5134 | uncertainty-on lower |

Thus the aggregate NLL improvement is mainly associated with less extreme
true-label likelihood penalties on top-1 errors, while the error fraction
increases. It is not corroborated by ECE or Brier as a general calibration
improvement. ECE uses fixed bins and is descriptive; additionally, both
checkpoints were selected by accuracy on this same validation set, so these
values are not an independent calibration estimate. The train split shows the
same qualitative pattern: uncertainty-on lowers NLL on incorrect predictions
but has worse ECE/Brier and lower accuracy.

The extended known-only report is
`analysis/team_a_teacher_uncertainty_shared_encoder_calibration_s2183_v2.json`.
This follow-up narrows the interpretation but does not alter the stage gate or
justify a KD run.

Decision: do not remove the uncertainty loss from the teacher recipe, do not
change defaults, and do not launch student KD runs from this result. Retain the
diagnosis that teacher capacity/recipe and teacher-student target mismatch are
still unresolved, with `alpha_unc` now a measured tradeoff rather than a
confirmed cause. The known-only machine report is
`analysis/team_a_teacher_uncertainty_shared_encoder_ablation_s2183.json`;
checkpoints and histories remain in the ignored `runs/` directories.
