# Known-class neighborhood quality audit (2026-12-03)

## Question and scope

CRD transfers instance-level teacher/student relations. Before considering any
new CRD training, this audit asks a narrow prerequisite: do the frozen formal
teacher features provide better same-fine-class local neighbors than the
matched CE-only student features? This is a descriptive, read-only
known-validation analysis. It is not a CRD test, a discovery evaluation, or an
independent estimate of generalization: these checkpoints and validation rows
already participated in their original training/checkpoint-selection
protocols.

## Fixed inputs and isolation

Use only the registered formal CIFAR-100 semantic-hard teacher and CE-only
student pairs for seeds `42`, `123`, and `3407`. Each seed uses its own
registered split, `27,000` known-train rows as the labeled feature bank, and
`3,000` known-validation rows as queries. Both models receive the same
deterministic CIFAR evaluation transform; sample IDs and mapped labels must
match for each teacher/CE pair. The runner refuses other seeds, mismatched
config/split provenance, subsampled train/validation runs, non-CE student
checkpoints, class-list mismatches, overlapping bank/query IDs, and report
overwrite.

Only `OpenSetCIFAR100(train=True, include_unknown=False)` is constructed.
Validation labels are used after feature extraction for same-fine-class
neighbor metrics only. Unknown/test datasets, rows, and labels are not
instantiated, iterated, or used for training, calibration, checkpoint
selection, or method/hyperparameter selection.

## Predeclared metrics and interpretation

Normalize each model's classification features and rank the known-train bank
by cosine similarity for every known-validation query. Report same-label
neighbor purity and any-hit rate at `k=1,5,10`, plus reciprocal rank within
the top 10; report per-class macro purity to guard against class imbalance.
Compare teacher and CE on the exact same query IDs. No `k`, feature layer,
checkpoint, or weighting scan is allowed.

The candidate-screen gate is descriptive: the teacher must be no worse than
CE on both macro purity@5 and hit@5 in at least two of the three splits to
count as plausible evidence for a separate future CRD pilot. If it fails,
do not prioritize CRD using these teachers. If it passes, that only motivates
a separately registered fresh-split study; it does not show novel-class
transfer or authorize reusing these seeds for training. The class splits
overlap, so report all three split-level outcomes without significance claims.

## Runner and output

Runner: `scripts/audit_known_class_neighborhood_quality.py`.
Focused tests: `tests/test_known_class_neighborhood_quality.py`.
Machine output is local and git-ignored at
`analysis/team_a_known_class_neighborhood_quality_20261203.json`.

## Results and decision

The report passed its isolation assertions: for each seed, it used exactly
`27,000` known-train bank rows and `3,000` known-validation queries, with
`test_split_instantiated=false` and
`unknown_or_test_examples_iterated=false`. Teacher and CE features/labels were
aligned on the same row IDs. Results are descriptive and the three class sets
overlap:

| Seed | Teacher / CE macro purity@5 | Δ (pp) | Teacher / CE hit@5 | Δ (pp) | Gate |
|---:|---:|---:|---:|---:|---|
| 42 | 58.14% / 69.47% | −11.34 | 79.43% / 87.40% | −7.97 | fail |
| 123 | 60.60% / 70.69% | −10.09 | 80.60% / 86.93% | −6.33 | fail |
| 3407 | 58.74% / 67.80% | −9.06 | 79.97% / 86.43% | −6.47 | fail |

The teacher also had lower top-1 and top-10 purity/hit and lower top-10
reciprocal rank on all three pairs. The predeclared gate passes `0/3` splits
for both macro purity@5 and hit@5. Thus the current teacher features are not a
plausible positive fine-neighborhood anchor for CRD. Stop this CRD candidate
with these teachers: do not implement the memory bank, train on these old
seeds, or interpret this audit as evidence about novel classes or all possible
teachers. A future CRD study would need a new split-matched teacher whose
known-only neighborhood signal first survives a separately registered
prerequisite.

Machine report SHA-256:
`F41867B5DE00F17A6F2BFA9CC0ACEED8C9E989759C68E93EF1CED2353D23D77A`.
