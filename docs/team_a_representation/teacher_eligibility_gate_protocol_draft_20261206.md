# Team A teacher eligibility gate protocol draft (2026-12-06)

## Status

**Draft only; not registered and not authorization to generate a split or train.** This proposal follows the stopped seed-2197 student-transfer screen. It is written to decide whether the current supervised ResNet teacher family provides enough reliable and complementary known-class information to justify another student-transfer experiment. No result from seed-2197's sealed monitor may be used to tune this design.

## Why this gate comes before another KD loss

The EMA teacher improves over the online teacher in three recent transfer comparisons, but EMA-KD failed the preregistered comparison with CE-only on accuracy/NLL in the independent seed-2197 monitor. Earlier quality and complementarity audits also found the formal teacher weaker than its CE student and unable to provide broad true-class rank advantages on CE errors. LUD's logit-rank mechanism is technically distinct, but it depends on teacher-quality/complementarity assumptions. Changing the student loss before checking that prerequisite risks spending another fresh split on a teacher signal that is not useful.

This protocol therefore asks only: **does a freshly trained, fixed-recipe known-only teacher exhibit both acceptable known-class probability quality and predeclared complementary true-class ranking relative to a matched CE student?** It is not a test of KD benefit or novel-class discovery.

## Proposed design

- Dataset/split: one new semantic-hard CIFAR-100 60/40 class split, with all model fitting and evaluation restricted to the 60 known classes' CIFAR-100 *train* images. Do not use CIFAR test, unknown-class images, discovery pools, or hidden labels.
- Within each of the 60 known classes, partition its 500 training images before fitting into:
  - 440 teacher/student train images (`26,400` total);
  - 25 shared checkpoint-selection images (`1,500` total);
  - 10 independent teacher-eligibility gate images (`600` total);
  - 25 sealed monitor images (`1,500` total).
- Train the fixed known-only teacher recipe and a matched CE-only ResNet-18 student. Select each checkpoint only on the shared 1,500-row selection set using known top-1 accuracy. The gate set is not used for fitting, checkpoint selection, calibration, or recipe changes.
- After those two checkpoints are frozen, evaluate both once on the 600-row eligibility set. The decision metrics and thresholds must be written into the final registration before any model fitting. No metric from the 600 rows may be used to tune a recipe or choose between additional candidate teachers.
- If the teacher gate passes, proceed only with the already specified CE-only, standard-KD-online, and standard-KD-EMA matched student arms; train all planned arms to completion and freeze checkpoints before the first sealed-monitor inference. The monitor is evaluated once for all arms, only if the gate permits continuation. If the gate fails, stop and leave the monitor unopened.

The smaller train role (26.4k rather than the recent 27k) is an intentional cost of adding an independent teacher gate while retaining disjoint selection and monitor sets. It must be held identical across teacher and student training and explicitly accounted for when comparing with earlier runs. An alternative role allocation may be proposed during protocol review, but must be fixed before data generation.

## Gate metrics to preregister

Report on the independent eligibility set:

1. Teacher and CE-student known accuracy, NLL, multiclass Brier, fixed 15-bin ECE, class-balanced accuracy, and per-class distributions.
2. Teacher-versus-CE paired correctness transitions and confidence on jointly wrong samples.
3. On the subgroup where the frozen CE student is wrong, true-class rank, MRR, top-1/top-5/top-10 rates for both models; include subgroup size and class distribution. If the subgroup is too small for a stable descriptive comparison, classify the gate as inconclusive/fail rather than relaxing it.
4. A simple, preregistered calibration/reliability summary; do not fit a temperature or calibrator on the gate set.

The final registration must define one joint teacher-quality rule and one complementary-ranking rule. Starting proposal: carry forward the existing CE-relative non-inferiority margins of no more than 1 percentage point accuracy loss and no more than `+0.05` NLL, and require a useful teacher-rank signal on CE-error examples. The exact rank effect threshold and minimum subgroup count remain **open design decisions**; they must be fixed with a rationale before execution. Do not pick the threshold after viewing gate-set results. This draft is not an approved statistical test and makes no population-level claim.

## Analysis and stopping logic

- If quality fails, complementarity fails, or evidence is inconclusive: do not run student KD arms, do not open the sealed monitor, and do not try another teacher/loss on the same split.
- If both gates pass: this establishes eligibility only, not KD efficacy. Run the predeclared matched student arms without changing weights, temperature, architecture, training budget, or checkpoints based on the gate results. Evaluate the independent monitor once after all arms are frozen; compare against CE using the existing registered gates. A monitor failure stops the transfer line and blocks downstream discovery.
- Do not proceed to unknown/test/discovery evaluation on the strength of teacher eligibility alone. Any discovery study requires a separate registration after the student-transfer gate passes.

## Required preflight before registration

1. Verify the fresh semantic-hard class split is unique against prior split files; hash the split and each ordered data-role source-key list.
2. Dry-run role assignment, class balance, pairwise disjointness, and teacher/student source-key equality. The code must make the gate role inaccessible to fit, selection, and calibration loaders; the monitor must stay unopened until the final conditional stage.
3. Freeze teacher/student recipes, initialization, RNG/data order, augmentation, checkpoint rule, all metrics, minimum subgroup count, numerical thresholds, runtime plan, artifact paths, and failure handling.
4. Have the design reviewed before registration. If threshold rationale or role isolation cannot be made precise, stop before split generation.

## Why no teacher recipe changes are included

This first gate should test whether a teacher from the current fixed known-only recipe is eligible, not simultaneously introduce MixUp, longer training, a different backbone, a new calibration stage, or a new KD loss. Existing teacher-budget and candidate screens already show that changing these ingredients can alter accuracy, NLL, and geometry in different directions. If the fixed-recipe teacher fails, a new teacher recipe is a separate hypothesis and needs its own fresh protocol; it must not be silently substituted within this screen.

## Current decision

At creation, this draft proposed protocol review and threshold justification. The later design review below supersedes that proposal: this draft is paused, no threshold is finalized, and no split generation or training/inference is authorized. See [`teacher_eligibility_gate_design_review_20261206.md`](teacher_eligibility_gate_design_review_20261206.md) for the current decision and [`team_a_kd_evidence_ledger_and_next_gate_20261206.md`](team_a_kd_evidence_ledger_and_next_gate_20261206.md) for the evidence synthesis.

### Design review update (2026-12-06)

This draft is **paused and not to be registered or executed**. Review of already documented seed-2195/2196 matched student-transfer results, the existing non-2197 rank audits, and the seed-2197 stop decision found that another fresh run of the same fixed teacher recipe would add limited decision value. The 600-row gate also lacks a precision rationale for a 1 pp accuracy margin; the CE-error ranking subgroup and its required effect threshold are not yet defined adequately. See [`teacher_eligibility_gate_design_review_20261206.md`](teacher_eligibility_gate_design_review_20261206.md). Any future fresh experiment needs a distinct, explicit teacher-recipe hypothesis and a completed sample-size/endpoint design before split generation.
