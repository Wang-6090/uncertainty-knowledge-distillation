# DIAN-KD clean-anchor teacher reliability audit (2026-12-03)

## Literature screen and scope

The newly available paper *Directional Anchored Knowledge Distillation:
Decoupling Input Difficulty from Target Reliability* (arXiv:2612.03713v1,
submitted 2026-12-02; accepted to WACV 2027) proposes training a student on an
augmented view while deriving the teacher target from the clean view. Its full
objective also uses matched-view terms, logit standardization (LS-KD), and
interpolation branches. The paper's own CIFAR-100 teacher/student pairs are
substantially stronger than this project's known-class EMA teacher/student
pair. No official implementation link was present in the arXiv HTML/source
metadata or found via the GitHub repository search at screening time. The
paper therefore motivates a narrow mechanism check, not a direct reproduction
or a performance claim.

The repository already has two-view student feature consistency, teacher
uncertainty/error target repair, and an augmentation-only teacher quality
pilot. None tests the directional input pairing `student(augmented x)` with
`teacher(clean x)`. The existing paired-view loader supplies two independent
training transforms to the student; it does not provide a clean teacher input.
Adding the directional branch would therefore require a new data path and
could not be inferred from the earlier feature-consistency result.

## Question and registered audit

Before considering that implementation, test the prerequisite claim on the
actual frozen EMA teachers: does a clean input give a more reliable target
than the same project's current random-crop/horizontal-flip training view?
This is a read-only, known-validation-only audit, not model/method selection,
training, calibration, or downstream discovery evaluation.

- Checkpoints: completed EMA teachers from semantic-hard CIFAR-100 seeds
  `2188` (`runs/team_a_teacher_ema_20261201_s2188_retry1/teacher_ema.pt`)
  and `2189` (`runs/team_a_teacher_ema_20261201_s2189_confirmation/teacher_ema.pt`).
- For each seed, use its registered split and the same 3,000 known-validation
  rows from the CIFAR-100 training partition. Construct only
  `OpenSetCIFAR100(train=True, include_unknown=False)`; do not instantiate a
  test dataset, unknown pool, or novel-class images.
- Evaluate each source image once with the deterministic evaluation transform
  (`Resize(64)`, tensor, CIFAR-100 normalization) and three independently
  augmented views using the repository's current training transform
  (`Resize(64)`, padded random crop, horizontal flip; no RandAugment). Fix and
  record the augmentation RNG seeds. Pair views by source index and mapped
  known label.
- Report clean and per-view/mean augmented top-1 accuracy, NLL, true-class
  probability, and paired top-1 agreement/change and correctness transitions.
  The clean-vs-aug comparison is descriptive on each split; the two class
  splits are not treated as independent population replications.
- Use labels only after inference to compute known-class reliability metrics.
  They must not affect training, calibration, checkpoint selection, or
  hyperparameter/method selection.

## Preflight, decision, and boundaries

Before inference, verify split hashes and seed metadata, teacher configs and
EMA checkpoint completion/class lists, 27,000/3,000 known-row counts, absent
output paths, same sample order/labels, deterministic clean transform, and
that the code cannot create/iterate unknown or test data. Keep the read-only
runner separate from training code and retain the machine report under the
git-ignored `analysis/` directory.

The prerequisite gate passes only if, on **both** registered splits, the
clean EMA target improves over the mean of the three augmented views by at
least `1.0` percentage point in top-1 accuracy **and** lowers mean NLL by at
least `0.02`. This strict gate asks whether target reliability is observably
better for the project's actual student augmentation; it is not a claim that
DIAN-KD itself will improve a student. If either split fails either condition,
stop: do not implement the anchored loss or launch training on this paper
candidate. If all conditions pass, that only motivates a separate
pre-registered student pilot, with CE and existing standard-KD controls and a
single clean-anchor treatment; no mixup, logit-standardization, augmentation,
or KD-weight sweep is implied.

Unknown/test data and labels are strictly out of scope. No unknown-detection,
candidate-selection, Auto-K, or clustering evaluation is authorized by this
audit.

## References

- Alharbi et al., *Directional Anchored Knowledge Distillation: Decoupling
  Input Difficulty from Target Reliability*, arXiv:2612.03713v1,
  <https://arxiv.org/abs/2612.03713>.
- Repository context: `classification_view_consistency_pilot_20261126.md`,
  `teacher_ema_known_only_pilot_protocol_20261201.md`,
  `teacher_randaugment_known_only_pilot_protocol_20261130.md`.

## Status

Protocol was registered before inference. Preflight confirmed both expected
split hashes, 15-epoch EMA histories, completed EMA checkpoint metadata,
known-only 27,000/3,000 partitions, and absent report outputs. Four focused
tests pass. Both reports confirm that only the CIFAR-100 training partition's
known validation rows were constructed/evaluated; no unknown/test dataset,
training, or checkpoint/method selection occurred.

| Seed | Clean accuracy / NLL | Three-view mean accuracy / NLL | Clean − augmented accuracy | Clean − augmented NLL | Top-1 disagreement | Gate |
|---:|---:|---:|---:|---:|---:|---|
| 2188 | 69.37% / 1.0896 | 67.49% / 1.1358 | +1.88 pp | −0.0462 | 18.39% | pass |
| 2189 | 63.77% / 1.7195 | 63.39% / 1.7025 | +0.38 pp | +0.0169 | 23.51% | fail |

The clean target is observably better than the project's crop/flip teacher
views on seed 2188, and clean-versus-augmented top-1 predictions differ often
on both seeds. However, on the independent seed-2189 split, clean input fails
both preregistered reliability margins: its accuracy gain is below `1.0 pp`
and its NLL is worse rather than at least `0.02` better. The aggregate
prerequisite therefore **fails**. By the stop rule, do not implement a
clean-anchor KD mode, train a DIAN-inspired student, tune augmentation or loss
weights, or run unknown/discovery evaluation. This does not disprove DIAN-KD
in its original stronger-teacher/full-CIFAR benchmark; it says the clean-view
reliability prerequisite did not reproduce across these two semantic-hard
known-class splits under the project's current crop/flip pipeline.

Runner: `scripts/audit_dian_kd_clean_anchor_reliability.py`; focused tests:
`tests/test_dian_kd_clean_anchor_reliability.py`. Git-ignored reports:
`analysis/team_a_dian_kd_clean_anchor_reliability_20261203_s2188.json`
(SHA-256 `F15E9C53C9E29C0B2F7710E43AD9CEEBF88B3FFF85AFA755F9EC45F48F7DFC80`)
and `analysis/team_a_dian_kd_clean_anchor_reliability_20261203_s2189.json`
(SHA-256 `C9178B53CB942F92ABA062DE1843332ACC345266C2590B55C8F49C6F3BE3C299`).
