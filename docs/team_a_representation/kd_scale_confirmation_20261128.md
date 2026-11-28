# KD scale confirmation (seed 2185)

This is the fixed fresh-seed confirmation of the seed-2184 `alpha_kd=0.5`
pilot. It uses one newly trained 15-epoch fine-tuned ResNet-34 teacher and
three matched ResNet-18 students: CE-only, standard-KD (`alpha_kd=1.0`), and
scaled-KD (`alpha_kd=0.5`). The student budget is four epochs, all auxiliary
student losses and discovery-pool training are disabled, and checkpoint
selection uses known-validation accuracy. Unknown/test labels do not enter
training objectives or model selection.

The confirmation runner is
`scripts/run_kd_scale_confirmation.py`. It refuses existing split and output
paths and records the teacher checkpoint digest, known row counts, effective
KD loss/gradient, and classifier updates.

Promotion requires the fixed `alpha_kd=0.5` arm to improve over standard-KD
on the known transfer gate while preserving the CE comparison. No additional
coefficient is scanned before this decision.

## Result (2026-11-28)

The fresh seed completed without a protocol or mechanism failure. On the same
3,000 known-validation rows, scaled-KD improved over standard-KD in both
accuracy and NLL:

| Arm | Accuracy | NLL | Accuracy delta vs CE | NLL delta vs CE |
|---|---:|---:|---:|---:|
| CE only | 73.80% | 0.9481 | reference | reference |
| Standard KD (`alpha=1.0`) | 70.07% | 1.0676 | -3.73 pp | +0.1195 |
| Scaled KD (`alpha=0.5`) | 72.07% | 0.9935 | -1.73 pp | +0.0454 |

Relative to standard-KD, the fixed scale point recovered `+2.00 pp`
accuracy and reduced NLL by `0.0741`. It also reduced normalized within-class
distance from `0.2252` to `0.2192` and nearest-center distance from `0.1899`
to `0.1878`; the between/total scatter ratio was `0.4533`, above both
standard-KD (`0.4461`) and CE (`0.4470`) on this split. These are known-class
representation diagnostics, not downstream discovery results.

The mechanism audit passed in all four epochs. For scaled-KD, effective KD
loss was `2.0075/1.2234/1.0523/0.9307`, effective KD gradient norm was
`12.0049/10.6436/9.8628/8.8973`, and classifier updates were positive. The
other auxiliary coefficients are zero in all three generated student configs;
the nonzero auxiliary values in `train_history.json` are raw diagnostic
components and are not weighted into the total loss.

The fixed point therefore passes the predeclared transfer gate against
standard-KD and is a credible candidate for later formal comparison. It still
does not match CE on this seed, so it is not promoted as the repository default
and is not sent to unknown detection or clustering in this stage. No further
coefficient scan is justified by this two-seed confirmation.
