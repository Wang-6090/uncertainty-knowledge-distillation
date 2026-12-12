# Single-point KD scale transfer pilot (seed 2184)

## Rationale

The frozen-teacher transfer audit showed positive CE/KD gradient cosine but a
larger KD gradient than CE in every epoch. Existing uncertainty weighting,
quality-aware weighting, selective KD, target repair, and teacher-freezing
experiments changed which target or samples were followed but did not make KD
beat CE. The repository has no formal `alpha_kd=0.5` transfer result.

This pilot tests one predeclared intermediate coefficient, chosen from the
observed gradient-scale diagnosis. It is not a coefficient sweep.

## Protocol

Reuse seed `2184`, its semantic-hard CIFAR-100 60/40 split, the fine-tuned
teacher checkpoint, the full-known ResNet-18 four-epoch recipe, and the
existing CE-only and standard-KD checkpoints as read-only controls. Add one
new student arm with `kd_mode=standard` and `alpha_kd=0.5`. The evaluator uses
the same 3,000 known-validation rows and reports accuracy, NLL, geometry, KD
loss/gradient, and classifier updates. Unknown/test examples are not used for
training or selection.

## Gate

The scale treatment is useful only if it improves both accuracy and NLL over
standard-KD and reduces the gap to CE without a mechanism failure. A result
that remains below CE is evidence that coefficient scaling alone is
insufficient; do not scan another coefficient or run downstream discovery.

Runner: `scripts/run_kd_scale_transfer_pilot.py`.

## Result (2026-11-28)

The new `alpha_kd=0.5` arm completed four epochs. Existing CE-only and
`alpha_kd=1.0` standard-KD checkpoints were evaluated read-only on the same
3,000 known-validation rows.

| Arm | Accuracy | NLL | Accuracy delta vs CE | NLL delta vs CE |
|---|---:|---:|---:|---:|
| CE only | 74.97% | 0.8478 | reference | reference |
| Standard KD (`alpha=1.0`) | 72.27% | 0.9478 | -2.70 pp | +0.1001 |
| Scaled KD (`alpha=0.5`) | 74.93% | 0.8876 | -0.03 pp | +0.0398 |

Relative to standard-KD, the single scale point improves accuracy by `+2.67
pp` and NLL by `-0.0603`. It nearly closes the known-accuracy gap to CE, but
does not close the NLL gap. The normalized between/total scatter is `0.4604`,
slightly below CE (`0.4619`) and above standard-KD (`0.4582`). The mechanism
audit passed: effective KD loss and KD gradient were positive in all four
epochs, with effective KD gradient norms
`11.8391/10.1701/9.1022/8.5686`, and classifier updates were positive.

This is encouraging evidence for reducing the KD contribution, not evidence
for a generally optimal coefficient. It is one split, and the CE/standard
controls are existing checkpoints from the same registered split rather than
newly retrained arms in this runner. Do not change the default or evaluate
unknown discovery on this seed. The next stage is one fresh semantic-hard
confirmation at the same fixed `alpha_kd=0.5`; promotion requires the scale
point to improve over `alpha=1.0` while preserving the CE comparison, without
scanning another coefficient.
