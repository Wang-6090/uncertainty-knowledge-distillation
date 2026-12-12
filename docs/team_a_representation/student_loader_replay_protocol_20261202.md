# Student train-loader replay audit (2026-12-02)

## Question and motivation

The 15-epoch known-only budget screen did not reproduce the registered
four-epoch trajectory, so its apparent later KD/CE convergence cannot be
attributed to epoch budget. Source inspection found the student shuffled
loader used the global PyTorch RNG stream for permutation and worker base-seed
draws. This audit tests one narrow control: whether two fresh, same-seed,
same-config CE-only student fits replay when the shuffled train loader receives
its own seed-derived `torch.Generator`.

This is a reproducibility control audit, not a KD or method comparison. It
does not change the default loader behavior. It does not train a teacher,
construct an unknown pool, or evaluate test/unknown data.

## Registered procedure

- Fixed split: semantic-hard CIFAR-100 60/40, seed `2189`, SHA-256
  `28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67`.
- Use the existing four-epoch ResNet-18 known-only student recipe, CE-only
  (`alpha_kd=0`), with the same initialization/data seed, optimizer, batch
  size, augmentations, and known-accuracy checkpoint selection in both runs.
- The registered recipe uses `num_workers=0`: the dedicated generator
  isolates shuffled sample order (and DataLoader base-seed draws), while CPU
  augmentation randomness remains on the seeded process RNG. This audit
  therefore tests full repeated fits empirically; it does not claim that the
  generator itself owns the augmentation RNG stream. Multi-worker loader
  worker-seed behavior is covered separately by a synthetic unit test.
- Enable only the opt-in `--dedicated-student-loader-rng`; run two fresh fits
  into separate new output directories. No resume and no overwrite.
- Compare per-epoch known-validation accuracy and train CE/KD histories at
  absolute tolerance `1e-6`; also require exact equality of all saved student
  checkpoint tensors for a full replay pass.
- A failed replay means the loader RNG isolation alone is insufficient. Do
  not scan seeds, epochs, or methods from this result. Further isolation of
  model/CUDA nondeterminism would need a separately registered protocol.

Runner: `scripts/run_student_loader_replay.py`. First invoke `--dry-run`; only
after checking the split, source config, teacher checkpoint hash, four-epoch
recipe, data isolation flags, and output paths should the two fits be started.
The teacher checkpoint is only supplied because the shared student-fitting
entry point expects its path; with CE-only objective it contributes no loss.

## Result

Both four-epoch CE-only fits completed on the same fixed known-only data and
GPU. They did **not** replay within the registered tolerance:

| Epoch | Δ known accuracy (B−A) | Δ train CE | Δ train KD (unweighted diagnostic) |
|---:|---:|---:|---:|
| 1 | +0.033 pp | −0.000557 | −0.008115 |
| 2 | −0.767 pp | −0.007154 | +0.004478 |
| 3 | +0.033 pp | −0.001766 | −0.008165 |
| 4 | +0.133 pp | −0.006095 | +0.018656 |

The checkpoint tensors were not equal; maximum absolute parameter difference
was `0.156913`. Thus the registered replay gate failed. The raw train-KD
diagnostic is logged by the shared training loop but `alpha_kd=0`, so KD did
not contribute to either objective. No unknown/test data was constructed or
iterated, and the result is not a method comparison.

Post-run controls confirmed that a fresh reconstruction with the same seed
produces exactly identical student initialization, the same complete 27,000-row
shuffled sample order, and an identical first augmented batch. The runtime had
`torch.use_deterministic_algorithms=False` and
`torch.backends.cudnn.deterministic=False`. These checks narrow the remaining
suspects toward later augmentation/RNG interactions or CUDA kernel
nondeterminism, but do not establish a sole cause. The dedicated loader
generator alone is therefore insufficient evidence of full training replay.

Machine report (git-ignored):
`analysis/team_a_student_loader_replay_20261202_s2189.json`. Both trained
checkpoints and histories are retained under
`runs/team_a_student_loader_replay_20261202_s2189_replay_{a,b}`. Next, if a
budget comparison is reopened, separately register an opt-in deterministic
kernel replay control before spending compute; do not infer budget effects
from the failed 15-epoch screen.
