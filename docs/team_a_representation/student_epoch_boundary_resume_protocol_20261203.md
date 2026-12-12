# Known-only student epoch-boundary continuation (2026-12-03)

## Motivation and scope

The checkpoint audit found that model-only student checkpoints cannot support
a genuine continuation: they omit AdamW state, data-loader RNG and process RNG
state. The deterministic fixed-horizon CE/KD comparison has since answered a
different question and is stopped. This protocol addresses only the missing
training-state capability needed for a future, separately registered budget
experiment; it does not reopen the seed-2189 comparison.

The first implementation is intentionally narrow: CIFAR-100 known-only
student training, `num_workers=0`, no student EMA, no discovery/joint training,
no calibration/open validation, and no auxiliary objective beyond CE and
optional standard logits KD. It supports exact resume at completed epoch
boundaries only. It does not promise mid-epoch recovery, cross-device or
cross-version replay, or support for arbitrary `fit_student` configurations.

## Required state and safety checks

An opt-in resumable run saves, after each completed epoch and its known-only
validation/checkpoint selection:

- the online student state and AdamW optimizer state;
- the next epoch index, current run configuration fingerprint, accumulated
  history, best-selection score/epoch, and best student state;
- the dedicated shuffled DataLoader generator state;
- Python, NumPy, CPU Torch, and all available CUDA RNG states.

Resume must validate the known/novel class lists, training recipe fingerprint,
split and teacher-checkpoint content hashes, runtime version/device/determinism
signature, data settings, and checkpoint structure before mutating training state.
The target epoch count may increase; all other training-recipe settings must
match. The ordinary model-selection checkpoint remains separate from the
continuation snapshot. Existing behavior remains unchanged unless the new
save/resume options are explicitly supplied.

## Validation gates

1. Unit tests validate state serialization/restoration, optimizer momentum
   restoration, RNG restoration, fingerprint mismatch rejection, and refusal
   of unsupported configurations.
2. A tiny deterministic training fixture compares an uninterrupted run with
   an epoch-boundary save/reload/resume run. Final model and optimizer tensors,
   sample/order-sensitive loss history, and RNG states must match exactly on
   CPU. A second integration smoke exercises `fit_student` itself using an
   in-memory known-only fixture and monkeypatched tiny model/data provider; it
   must reproduce the same two-epoch history and final checkpoint after a
   one-epoch save/reload/resume. These test continuation wiring, not CIFAR-100
   performance.
3. Existing student and core tests, Python compilation, CLI parsing, and
   `git diff --check` must pass.
4. No production training, new split, unknown/test construction, discovery
   evaluation, or hyperparameter selection occurs in this infrastructure
   change. A later empirical budget study requires a fresh protocol.

## Interpretation boundary

Passing equivalence establishes only that the supported epoch-boundary resume
path reproduces its uninterrupted trajectory in the tested deterministic
fixture. It is not evidence that longer training improves CE/KD or novel-class
discovery. No default, previous result, or stopped branch is changed.
