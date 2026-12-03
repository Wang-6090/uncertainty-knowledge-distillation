# CIFAR known-only student resume replay (2026-12-03)

## Question

Does the new opt-in epoch-boundary continuation path reproduce an actual
known-only CIFAR-100 student-training trajectory across a process restart?
This is an engineering-validity gate for the checkpoint format, not a test of
whether longer training improves accuracy, whether KD beats CE, or whether
unknown detection/new-class discovery improves.

## Registered design

- Allocate the next unused semantic-hard CIFAR-100 60/40 class split, seed
  `2190`; verify the generated split metadata, class disjointness and file hash.
- Train one split-matched, frozen ResNet-34 teacher for 15 epochs on known
  training data only, with the ordinary CIFAR transform, batch size 64, AdamW
  (`lr=0.001`, `weight_decay=0.0001`), `alpha_unc=0.1`, and teacher EMA off.
  Select by known-validation accuracy. The teacher is a fixed input to both
  student trajectories, not a treatment being evaluated.
- Train one ResNet-18 standard-logits-KD student recipe for 15 epochs using
  batch size 64, `lr=0.001`, `weight_decay=0.0001`, temperature 2, CE plus
  standard KD (`alpha_kd=1`), `num_workers=0`, dedicated student-loader RNG,
  known-accuracy selection, and all other auxiliary losses, EMA, discovery,
  open validation and calibration disabled. Training/validation must use only
  the 27,000/3,000 known rows.
- Compare two executions with identical split, teacher checkpoint, student
  initialization seed, recipe and deterministic-kernel settings: (A) one
  uninterrupted 15-epoch process; (B) a 4-epoch process that saves state,
  followed by a fresh process resuming that state to epoch 15.
- Enable deterministic algorithms, deterministic cuDNN, disable TF32, and set
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` in both processes. Resume runtime and input
  fingerprints must match exactly.

## Gates and interpretation

The primary gate is exact equality across all 15 per-epoch histories, selected
student checkpoint tensors, final online model and AdamW state, and saved RNG /
loader-generator state. Any mismatch fails the engineering replay gate and
must be localized before the path is used for a training-budget claim. The
student's validation accuracy/NLL may be reported descriptively, but cannot
select a method or alter hyperparameters. No CE-vs-KD comparison, teacher
quality claim, unknown/test evaluation, open-set calibration, discovery pool,
Auto-K, or clustering is part of this protocol.

Stop if the split/teacher provenance does not match, known-only isolation is
not guaranteed, resume rejects the saved state, deterministic kernels are
unsupported, a run artifact already exists, or the replay gate fails. Do not
rerun with modified settings under this protocol; any repair or changed recipe
requires a new protocol entry. The existing seed-2189 stop decisions remain
in force.

## Execution result (2026-12-03)

The registered seed-2190 replay completed on CUDA and passed the primary
engineering gate. Both trajectories contain 15 epochs. All per-epoch history
values compare exactly; the selected `student.pt` checkpoints compare exactly;
and the complete saved resume-state objects compare exactly, including online
model, AdamW, history/best-checkpoint fields, RNG state and student-loader
generator state. The runner performs these structural/tensor comparisons
directly before writing `replay_pass=true`.

The serialized `student_training_state.pt` file SHA-256 values are nevertheless
different (`51DA3B02…F2F6` uninterrupted, `B9A0761F…2B39` resumed). These are
container-byte hashes, not the equality gate: serialization bytes are not
required to be canonical, while the loaded state trees and tensors passed
exact comparison. Preserve this distinction when citing the report.

Both configs have only `alpha_kd=1.0` as a nonzero numeric `alpha_*`; the
student remained known-only and used the registered standard-logits-KD recipe.
The fixed teacher checkpoint SHA-256 is
`07FC429C…0DC4CD7`; the split SHA-256 is
`23AC875E…6845481`. Best known-validation accuracy was `0.738` at epoch 7,
recorded descriptively only and not used to select a treatment. The report
confirms that no unknown/test dataset was constructed and no downstream
discovery was run.

This establishes an actual CIFAR-100 epoch-boundary engineering replay for this
runtime and recipe. It is not evidence that longer training helps, that KD
improves over CE, or that representation/new-class discovery improves. The
machine report is gitignored at
`analysis/team_a_student_resume_replay_20261203_s2190.json`; run checkpoints
remain local and are not committed. Do not repeat this seed/recipe or promote
the descriptive accuracy to a method claim. A future training-budget study
needs its own pre-registered question and fresh split.

