# Known-only SimCLR teacher candidate screen (2026-12-05)

## Question and scope

This screen asks whether adapting a teacher with SimCLR-style unlabeled
known-train images is sufficiently distinct and protocol-compatible to justify
a CIFAR-100 Team A pilot. It is a literature, code, and synthetic-throughput
audit only: no CIFAR image or label was read, no split was generated, and no
model was trained on project data.

## Literature and implementation evidence

- Chen et al., *A Simple Framework for Contrastive Learning of Visual
  Representations*, arXiv:2002.05709, [paper](https://arxiv.org/abs/2002.05709).
- Google Research [SimCLR repository](https://github.com/google-research/simclr)
  and its CIFAR single-GPU configuration in `README.md` / `data_util.py`.
  The official example is CIFAR-10, ResNet-18, batch 512, 1000 epochs,
  temperature 0.5, learning rate 1.0, weight decay 1e-4, color-jitter strength
  0.5, with blur disabled. The repository notes that the original method was
  tuned at much larger batch size and that small-batch training needs different
  hyperparameters. Official augmentation uses random crop-resize, horizontal
  flip, color jitter, and grayscale; CIFAR's example omits Gaussian blur.
- Local `novel_discovery.losses.discovery_contrastive_loss` implements
  SimCLR-style two-view NT-Xent, but it is currently wired only to the
  discovery-pool branch. The known-label `supervised_contrastive_loss` uses
  class positives and is a different objective. No known-train-only SimCLR
  pretraining runner or two-view known-only dataset was found.

## Fit against Team A's current question

The central open issue is not whether an encoder can be adapted to CIFAR
images; it is that the EMA teacher's paired known-only quality improvement on
seeds 2188 and 2189 did not transfer to a better student on seed 2189. A
SimCLR-only teacher screen would first need to choose an adaptation protocol
not established by the cited CIFAR recipe: ResNet-34 versus ResNet-18,
ImageNet-supervised initialization versus scratch, 60-class known-only data
versus full CIFAR-10, and long official training versus the short Team A
teacher budget. Any choice would bundle substantial, unvalidated optimizer,
augmentation, and compute-budget differences. Teacher quality alone also does
not demonstrate improved KD transfer.

A local synthetic CUDA timing check (no CIFAR access) used ResNet-34 at 64x64,
two concatenated views, an MLP projection head, the current NT-Xent loss, and
FP16. Batch 128 took about 0.094 seconds/step (estimated 0.55 h for 100 epochs
over 27,000 rows); batch 512 took about 0.215 seconds/step (estimated 0.31 h
for 100 epochs). Peak allocated memory was about 0.59/1.62 GiB. These are
synthetic kernel timings, not end-to-end training estimates; they exclude data
loading/augmentation and do not establish convergence or a suitable recipe.

## Decision

Do not generate seed 2195, implement a SimCLR runner, or train this candidate
under the current Team A screen. The decision is about inadequate protocol fit
and weak connection to the observed EMA-to-student failure, not evidence that
SimCLR is ineffective. Reconsider only with a distinct question and a
pre-registered compute-matched design that fixes initialization, architecture,
augmentation, optimization, and a known-only student-transfer gate in advance.

The next registered action is a read-only known-only attribution audit of the
existing seed-2189 online/EMA teachers and CE/online-KD/EMA-KD students. It
directly checks whether the teacher's neighborhood quality or the student's
learned geometry is associated with the observed transfer outcome. It does not
reopen the stopped EMA transfer path or authorize downstream detection or
discovery evaluation.
