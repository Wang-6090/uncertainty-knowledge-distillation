# Team B/C branch review and selective integration (2026-12-05)

## Scope and safety

Read-only review of `origin/lky` at `fb6775f77b2a501dd81696f3519f3c0974e8688f`
and `origin/qiyuhan` at `575b3d6e5d19b9d2348775aa742b54f49f0aadd7`, compared
with the local WXY branch `codex/wxy-3407-audit` at `16d5303270d7203913bc461aff29a431bf609b46`.
The WXY branch contains `origin/main` (`09f6145`) as an ancestor and is 148
commits ahead, so no mainline merge/rebase was needed. Branch inspection and
reproduction used detached temporary worktrees; no branch was switched in the
main checkout. This work did not train models, alter experiment inputs, merge,
cherry-pick, commit, or push.

## Team B / `lky`: risk scoring and candidate rejection

The formal report describes three seeds and a paired `scratch_cnn` versus
`shared_backbone` rejector comparison. It reports AUROC `0.5370 ± 0.0061` vs
`0.5324 ± 0.0144`, with no stable shared-backbone advantage; candidate unknown
recall declines for the shared initialization on all three seeds. It attributes
the stronger bottleneck to weak known/unknown score ranking (AUROC around 0.53)
and notes that roughly 13% of test candidate flags flip across seeds, mostly
near the threshold. These are the branch report's results, not a fresh numeric
reproduction in this review.

Important protocol qualification: the report says students actually used a
16-epoch budget because of GPU interruptions, and explicitly says these values
must not be pooled with historical 30-epoch results. The checked-in formal
runner's defaults/dry-run instead request 60 teacher and 60 student epochs;
its runbook also advertises 60. Therefore the report is not reproduced by the
default formal command: a reproduction must recover the actual per-run config,
including the 16-epoch student budget, selected epoch/checkpoint restoration,
and teacher budget, as well as the matching ImageFolder split and dataset.

Reusable reasoning:

- compare paired configurations with the same seed, checkpoint budget, score,
  threshold source and candidate budget;
- separate score ranking quality from threshold variability, and distinguish
  a stable threshold value from unstable sample membership near that threshold;
- state whether the discovery pool is pure-unknown or mixed before proposing
  NNPU; the branch correctly leaves NNPU unrun for its pure-unknown protocol;
- treat pool purity, unknown recall and clustering as different quantities,
  and keep labels restricted to retrospective evaluation.

The local WXY branch already has substantial overlapping audit capability,
including `scripts/audit_validation_threshold_stability.py`,
`scripts/audit_discovery_candidate_pool.py`,
`scripts/audit_candidate_pool_class_composition.py`,
`scripts/audit_candidate_pool_posthoc.py`, and
`scripts/summarize_candidate_pool_audits.py`. The LKY branch versions of the
first two key audit scripts show no content diff against WXY. Its runner,
reports, threshold-bootstrap, and paired summaries are useful references, but
copying this bundle would duplicate tooling and introduce a mismatched older
protocol. No LKY source file was transplanted.

## Team C / `qiyuhan`: frozen candidates and clustering diagnostics

The frozen-pool protocol is methodologically useful: freeze one candidate
membership set; hash the artifact, arrays and source indices; run feature/PCA/
clustering comparisons on the same pool; keep labels out of selection; report
candidate purity and unknown recall alongside clustering metrics; and mark
post-hoc oracle-K/algorithm comparisons as diagnostic rather than confirmatory.
Its report gives candidate purity `0.3482 ± 0.0080` and candidate unknown
recall `0.0404 ± 0.0033`; neither PCA nor a clustering algorithm is promoted
as a stable default. These are reported results, not re-computed metrics here.

There is an end-to-end reproduction gap at the reviewed commit: the protocol
requires `train.py discover --save-candidate-pool`, but searching the branch's
code found no implementation of that option or candidate-pool exporter. The
analysis scripts consume `candidate_pool.npz` and metadata which were not
present in the local runs inventory. Thus the offline analysis unit tests can
be reproduced, but candidate export and the numeric three-seed experiment
cannot be reproduced from the checked-in source/artifacts alone.

WXY already has retrospective pool contamination and class-composition
analyses, but not the same clearly separated reusable NPZ frozen-pool
interface. Still, transplanting C's consumers without the missing producer
would leave an unusable workflow; adding a new exporter to the discovery
pipeline would need a separate interface and leakage review. No C source file
was transplanted. The frozen-pool protocol, hash invariants, and naming of
diagnostic versus confirmatory comparisons are retained here as design
guidance for a future coordinated interface change.

## Reproduction performed

- On a detached worktree at the exact Qiyuhan tip, ran
  `python -m pytest tests/test_frozen_candidate_pool_analysis.py tests/test_frozen_candidate_pool_summary.py -q`:
  **11 passed**.
- On a detached worktree at the exact LKY tip, ran uncertainty-KD and core
  behavior tests: **283 passed**. One additional test was blocked because the
  detached worktree did not contain its expected `data/` CIFAR-100 files;
  rerunning with that one dataset-dependent test deselected again gave 283
  passed. This is a local fixture-availability limitation, not evidence that
  the test itself passes.
- Ran the LKY formal runner with `--dry-run` and an existing data-root path:
  it emitted the expected paired commands and completed without launching
  training. The dry-run confirms command construction only, not numeric
  reproduction or correctness of every downstream analysis.
- No source test suite for either branch was copied into WXY, and no experiment
  report numbers were regenerated because the branches' run checkpoints,
  frozen-pool NPZs and matching run artifacts were not available in the local
  checkout.

## Integration decision

Absorb the reported negative/qualified results and the audit principles above,
but do not cherry-pick or merge code from either branch at this time. WXY's
current audits already cover the B line's main diagnostics; C's strongest
reusable workflow lacks its producer and source run artifacts. Reconsider a
small code transfer only after (1) Team C supplies or implements the frozen
candidate export contract, (2) B's actual 16-epoch/config provenance is
reconciled with the runner defaults, and (3) the proposed interface is compared
against the current WXY audit API with a testable fixture. This is a selective
non-transfer decision based on duplication and reproducibility, not a claim
that B/C work has no value.
