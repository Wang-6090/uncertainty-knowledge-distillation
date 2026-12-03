# Contrastive Representation Distillation candidate screen (2026-12-03)

## Question and scope

After rejecting DINOv2 for CIFAR-100 discovery because its pretraining-data
construction includes CIFAR-100 retrieval, this screen asks whether a
non-foundation-model representation transfer mechanism offers a distinct
known-only signal for Team A. It reviews Contrastive Representation
Distillation (CRD) against local losses and evidence. This is literature and
repository review only: no code, model, split, or data was changed, and no
training or unknown/test evaluation was run.

## Method reviewed

Tian et al., “Contrastive Representation Distillation,” ICLR 2020,
[arXiv:1910.10699](https://arxiv.org/abs/1910.10699). CRD maps teacher and
student representations into learned embedding spaces, treats the two
representations of the same training instance as a positive pair, and uses
other instances as negatives. To avoid requiring huge current batches, the
paper keeps a memory buffer of per-instance latent features from prior batches.
Its training objective combines the supervised task loss, conventional logit
KD, and a contrastive representation term. The paper reports closed-set model
compression and other transfer settings, including CIFAR-100; it does not
establish a gain for semantic-hard generalized category discovery.

The authors' [RepDistiller repository](https://github.com/HobbitLong/RepDistiller)
identifies CRD and lists a BSD-2-Clause repository license; the arXiv paper
version states CC BY-NC-SA 4.0. No code was copied or vendored.

## Local de-duplication and evidence

Local Team A code already includes logits KD, per-sample and centered feature
KD, class-center feature KD, and within-batch relational distance KD
(`relational_distance_distillation_loss`). CRD is not identical to these:
the local relational term matches pairwise feature distances within the
current batch, while CRD explicitly aligns same-instance teacher/student
embeddings against a cross-instance memory of negatives. Its mechanism is
therefore distinct enough to name as a candidate, not merely a renamed loss.

The available evidence does not currently support advancing it to training:

- The fixed-horizon seed-2189 standard-KD student was `1.27 pp` below CE-only
  on known-validation accuracy; its stop decision remains in force.
- Teacher/CE rank complementarity failed the predeclared broad-rank gate:
  among CE-error known-validation rows, teacher top-5 true-class rate was
  lower than CE in all three formal splits.
- In the corrected two-split support-distance diagnostic, the teacher had
  lower prototype- and empirical-centroid-distance AUROC than the standard
  student on both splits. This is not a direct test of CRD, but it cautions
  against assuming the current teacher's embedding geometry is a useful
  target for preserving unseen-class support.
- The general KD retrospective finds that current known-label transfer
  objectives do not encode the structure of the unseen classes. CRD's
  instance-discrimination term still uses only known training instances; it
  does not create novel-class supervision.
- There is no unused fresh split plus split-matched teacher in the current
  input inventory. Seed 2190 is reserved for engineering-only continuation
  replay and must not be repurposed as a performance test.

There is also an engineering constraint: the new opt-in epoch-boundary
continuation path deliberately accepts only CE and standard logits KD and
does not serialize a CRD memory bank. A future CRD run could not claim
uninterrupted/resumed equivalence without explicitly saving/restoring the
memory-bank contents, update position, and any CRD-specific RNG state, then
passing a separate replay test.

The existing read-only `scripts/diagnose_teacher_student_geometry.py` uses
known validation only, but reports pairwise-distance correlation, linear CKA,
and teacher/student neighbor overlap rather than whether each model's
neighbors share the known fine label; its run paths are also fixed to the
older `structure_representation_pilot_s{seed}_{teacher,student}` layout. The
other local scripts that compute label-conditional neighborhood summaries are
not eligible substitutes: `scripts/diagnose_classconditional_local_density.py`
builds train, calibration, and test loaders and reads test labels for its
retrospective metrics, while `scripts/analyze_error_neighborhoods.py` groups
rows using test labels. The separate support-geometry audit likewise
constructs the fixed test split. None answers this CRD precondition within the
current known-only boundary. No existing artifact was reinterpreted as a
class-neighborhood-quality result.

## Decision and future boundary

Do not implement or train CRD now. It is a mechanistically distinct candidate,
but the available evidence does not show that this teacher supplies the
instance-level geometry the student should preserve, and there is no eligible
fresh split/teacher pair. Do not use seed 2189 or engineering seed 2190 to
screen it.

The follow-up known-only fine-neighborhood audit is now complete on the older
formal teacher/CE pairs (seeds 42, 123, 3407). On every pair, the teacher was
below CE on macro same-label purity@5 by `9.06–11.34 pp` and hit@5 by
`6.33–7.97 pp`; the predeclared screen passed `0/3` seeds. These are descriptive
known-validation results on overlapping class splits and cannot establish
novel-class behavior, but they remove the current teacher as a plausible
positive CRD neighborhood anchor. Stop CRD with the available teachers rather
than implementing its memory bank or reallocating another old seed. Full
protocol and limits are in
[`known_class_neighborhood_quality_audit_20261203.md`](known_class_neighborhood_quality_audit_20261203.md).

If the input inventory later changes, the first permissible step is a
read-only known-validation audit of same-class neighbor purity and local
neighborhood structure for the matched teacher and CE student, with sample
identity and split provenance checked. This can only establish whether a
known-class representation signal is plausible; it cannot establish novel
class transfer. Only a separately allocated fresh split and a passing
predeclared prerequisite would justify implementing a known-train-only CRD
pilot with CE, standard-KD, and one CRD+KD treatment. The memory bank must be
strictly indexed by known-train instance IDs; unknown/test rows and labels must
never enter it, selection, or calibration. Any downstream GCD claim would
require its own authorized evaluation and cannot be inferred from the
closed-set CRD paper.

## Related local records

- `student_deterministic_horizon_pair_protocol_20261203.md`
- `teacher_ce_rank_complementarity_protocol_20261127.md`
- `selective_kd_feature_overlap_20261123.md`
- `kd_method_retrospective_20261123.md`
- `student_epoch_boundary_resume_protocol_20261203.md`
- `team_a_input_availability_audit_20261203.md`
- `known_class_neighborhood_quality_audit_20261203.md`
