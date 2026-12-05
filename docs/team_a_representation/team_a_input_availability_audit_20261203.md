# Team A experiment-input availability audit (2026-12-03)

## Question and scope

After validating the opt-in known-only student epoch-boundary resume path, the
next candidate was to determine whether a genuinely unused semantic-hard split
and a split-matched teacher already exist for a separately registered
continuation study. This is a read-only inventory, not an experiment. It must
not reopen the stopped seed-2189 fixed-horizon KD screen or the earlier
uninterpretable budget-extension screen.

## Inventory method

- Listed directories under `splits/semantic_hard` and checked the seed folders
  from the beginning of the recent Team A series through its latest seed.
- Listed `runs/team_a*` teacher-named directories and inspected available
  `train_teacher_config.json` provenance fields (seed and split path).
- Compared the recent seeds with the run history recorded in
  `EXPERIMENT_LOG.md` and `docs/team_a_representation/`.
- Did not read unknown/test labels or metrics, create datasets, change code,
  train a model, or generate a split.

## Finding

The newest semantic-hard split present in the inventory is seed `2189`; there
is no seed-`2190` directory or later fresh split. Recent available split seeds
are already associated with logged Team A pilots, confirmations, audits, or
the stopped seed-2189 work. Teacher-named run directories likewise map to
existing documented experiments; the presence of a checkpoint is not evidence
that it is an unused, transferable teacher. No unused fresh split plus
split-matched teacher pair is available for the proposed next study.

Therefore no empirical continuation experiment is eligible to start from the
current local artifacts. In particular, do not substitute another existing
seed, treat a model-only checkpoint as continuation state, or train a teacher
on an unregistered split. The previous stop decisions remain unchanged.

## Next-step boundary

The epoch-boundary resume feature is infrastructure-only and has CPU fixture
equivalence evidence, not CIFAR performance evidence. A future empirical study
requires a separate protocol with a newly allocated split and an explicit
teacher/student plan. Before that, verify the split and teacher provenance,
known-only isolation, baseline/control, estimand, stopping gates, and output
paths. This audit itself changes no defaults and makes no claim about KD or
novel-class discovery quality.

## Follow-up inventory after DINO-v1 screen (2026-12-05)

After the registered seed-2194 DINO-v1 screen completed, I repeated a
read-only inventory of `splits/semantic_hard` and recent Team A teacher
configs. Seed 2194 is present but consumed by the completed DINO-v1/ResNet-34
package comparison; seed 2193 is associated with the interrupted earlier
DINO screen, seed 2192 with the ResNet-50 candidate screen, and seed 2190
with the engineering-only student-resume replay. No seed-2195 split or
split-matched teacher config is present. Older split directories are
previously registered or used and are not substitutes for a fresh input.

Conclusion is unchanged: no empirical Team A continuation is eligible from
current artifacts. A new performance study still needs an explicitly
registered fresh split and provenance-matched teacher. This inventory did
not inspect unknown/test labels or metrics, load training datasets, or run
models.

