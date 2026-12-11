# EMA-KD student encoder-gradient scale audit (2026-12-06)

## Question and scope

The seed-2195/2196 EMA-KD students were close to CE in known accuracy but had
higher known-validation NLL. Before proposing another KD treatment, this
read-only audit asks whether the fixed `alpha_kd=1` objective made KD a
negligible or substantial encoder signal, and whether EMA-teacher KD behaved
differently from online-teacher KD. It reuses the six completed four-epoch
student histories; no model was loaded or trained and no new metric was
computed on validation, unknown, test, or discovery examples.

This is a mechanism description, not a causal explanation of the NLL gap. The
two seeds' known-validation rows had already been used for checkpoint
selection. No parameter, checkpoint, or method decision is made from this
audit.

## Provenance and calculation

Inputs are `train_history.json` and `train_student_config.json` under
`runs/team_a_ema_teacher_student_transfer_20261205_s{2195,2196}_{ce_only,standard_kd_online,standard_kd_ema}/`.
All six configs specify four epochs, temperature 2, and zero for every
numeric `alpha_*` field except `alpha_kd=1` in the two KD arms; CE-only has
`alpha_kd=0`. The training objective in `novel_discovery/pipeline.py` is CE
plus coefficient-weighted KD and the other configured terms. Thus the KD
arms' measured raw CE and KD gradients equal their coefficient-weighted
components, while CE-only's separately measured raw KD gradient has zero
effective weight and must not be interpreted as a training contribution.

The encoder audit uses `autograd.grad` on the raw CE and raw KD components,
records their per-batch encoder-gradient L2 norms and cosine similarity, and
does not modify the optimizer gradients. The table reports the arithmetic
mean of each epoch's saved batch-average diagnostics. `KD/CE norm` is the
ratio of those two saved means; `aligned KD/CE` is the mean per-epoch product
of that ratio and the saved cosine. These are descriptive encoder-space
comparisons, not the exact epoch-level AdamW parameter-update decomposition.
The audit field `student_classifier_update_norm` is a separate classifier
parameter update measure and is not used as an encoder-gradient proxy.

One history-field caveat: `kd_weight_mean`, `kd_weight_std`, and
`kd_weight_ess_fraction` are emitted from a generic diagnostic-weight
calculation in `pipeline.py`. They vary with teacher uncertainty even in the
`standard` arm, but the actual standard-KD call sets
`uncertainty_weighted=(kd_mode == "uncertainty")`; therefore those diagnostic
weights are **not** applied to standard-KD loss or its gradient. The saved
standard-KD gradient audit is for the unweighted raw KD component (then
coefficient-weighted by `alpha_kd=1` in the configured objective). This
distinction prevents the non-constant diagnostic `kd_weight_*` values from
being mistaken for an uncertainty-weighted treatment.

## Results

| Seed | Teacher arm | KD/CE encoder-gradient norm ratio by epoch | Mean CE–KD cosine | Mean aligned KD/CE ratio |
|---|---|---|---:|---:|
| 2195 | Online | 1.393 / 1.358 / 1.339 / 1.317 | 0.447 | 0.606 |
| 2195 | EMA | 1.458 / 1.414 / 1.381 / 1.369 | 0.563 | 0.793 |
| 2196 | Online | 1.394 / 1.328 / 1.318 / 1.318 | 0.443 | 0.595 |
| 2196 | EMA | 1.544 / 1.508 / 1.488 / 1.477 | 0.631 | 0.951 |

Across both splits, the raw KD encoder-gradient norm exceeded the CE norm in
every epoch of both KD arms. The cosine stayed positive in every epoch,
indicating that the measured CE and KD encoder gradients were not in direct
conflict on average; the EMA arm had a larger norm ratio and higher mean
alignment than the same-split online arm on both seeds. The EMA arm's
known-validation NLL nevertheless remained worse than CE by `+0.0800` on
2195 and `+0.0941` on 2196, while its NLL was better than online KD by
`−0.0811` and `−0.0324`, respectively (metrics and checkpoint-selection
caveat are documented in the transfer protocols cited below).

The result rules out the narrow claim that EMA-KD failed simply because its
KD encoder gradient was absent or tiny. It does **not** show that gradient
norm caused the NLL change: AdamW preconditioning, stochastic batch-level
variation, classifier/head gradients, and the quality/calibration of teacher
targets all affect learning. A positive encoder-gradient cosine also does not
guarantee improved generalization or probability quality.

## Literature cross-check

A focused read-only search found no reason to reopen the already screened
temperature or label-repair branches:

- Kim et al., “The Role of Teacher Calibration in Knowledge Distillation,”
  *IEEE Access* (2025), DOI
  [10.1109/ACCESS.2025.3585106](https://doi.org/10.1109/ACCESS.2025.3585106),
  is already reviewed in `teacher_calibration_kd_literature_screen_20261129.md`.
  Its separate teacher-temperature treatment is not a new candidate here;
  the local fixed-checkpoint screen found that multiplying the current KD
  softening further was not justified.
- Yang, Wu, and Yang, “LoCa: Logit Calibration for Knowledge Distillation”
  (2024), DOI
  [10.3233/FAIA240767](https://doi.org/10.3233/FAIA240767), corrects a teacher
  target toward the known ground-truth class while retaining its other-class
  distribution. That is materially adjacent to the repository's existing
  confidence-target repair
  (`q = p_t(y|x) p_t + (1-p_t(y|x)) one_hot(y)`), already screened on two
  seeds with mixed results. It should not be copied as if the label-aware
  repair idea were untested.
- Mishra et al., “Beyond Accurate Distillation: Calibrated Knowledge
  Distillation for Reliable Predictions,” *IEEE Transactions on Artificial
  Intelligence* (2025), DOI
  [10.1109/TAI.2025.3605902](https://doi.org/10.1109/TAI.2025.3605902), studies
  calibration-oriented distillation with augmentation and focal-loss
  components, including CIFAR-100. This is a possible *student-recipe*
  direction distinct from the existing teacher-only MixUp pilot, but the
  published task is closed-set compression; a combined augmentation/focal
  treatment would also confound which component changes accuracy, probability
  quality, and the representation used for discovery. The abstract alone is
  insufficient to select an exact local treatment or hyperparameter.
- Zhang et al., “Calibrating Student Models via Uncertainty-Integrated
  Distillation,” EMNLP (2026), DOI
  [10.18653/2026.emnlp-main.1930](https://doi.org/10.18653/2026.emnlp-main.1930),
  estimates data uncertainty through debate among multiple LLMs and uses it
  to adapt loss weights. Its uncertainty-weighting principle overlaps the
  existing uncertainty-KD line, while its LLM-specific uncertainty estimator
  is not directly transferable to CIFAR-100 without a separate estimator
  design and validation.

The cross-check therefore identifies one remaining research lead (student-
side calibration-aware augmentation/focal KD), not an immediately validated
improvement. The current teacher-MixUp result failed its representation and
accuracy gate, and known-label logit repair has already been tested; either
fact makes a new training run contingent on a fresh split and a clean,
single-factor protocol rather than a retrospective tweak.

## Decision and next step

No further KD-weight or temperature scan is justified on seeds 2195/2196; the
pre-registered transfer gates already stopped that path, and this diagnostic
does not reopen it. Do not retune, retrain, or enter discovery/unknown/test
evaluation from these results. The more useful next experiment, if pursued,
is a newly registered known-only comparison on an independent split with a
fixed student recipe and a training-only held-out monitoring subset that is
not used for checkpoint selection; record per-epoch validation NLL/Brier as
diagnostics while retaining the predeclared selection rule. This separates
probability-trajectory diagnosis from post-selection analysis, but requires
fresh training and a new pre-registration rather than reuse of the current
validation outcomes.

Relevant existing records:

- `ema_teacher_student_transfer_seed2195_protocol_20261205.md`
- `ema_teacher_transfer_independent_replication_seed2196_protocol_20261205.md`
- `ema_kd_ce_calibration_error_attribution_20261206.md`
- `kd_scale_transfer_pilot_20261128.md` (prior scale diagnosis; this audit
  extends the gradient comparison to the EMA-vs-online teacher arms on both
  recent seeds and is not a new coefficient experiment)
- `teacher_calibration_kd_literature_screen_20261129.md`

No source code, model, split, or machine-readable training artifact was
modified by this audit.
