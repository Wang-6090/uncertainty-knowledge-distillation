# Recent GCD representation literature screen (2026-12-05)

## Question and scope

Following the completed and rejected DINO-v1 frozen-teacher package, this
screen asks whether recent GCD representation methods provide a genuinely new
Team A teacher/representation experiment that can be tested using only known
labels and known-class geometry. It is a literature and repository review;
there is no training, split generation, unknown/test access, code import, or
method-selection experiment in this screen.

## Sources reviewed

1. Liu et al., *InfoSculpt: Sculpting the Latent Space for Generalized Category
   Discovery*, arXiv:2601.10098v1 (2026-01-15), full arXiv HTML paper.
   [Paper](https://arxiv.org/abs/2601.10098)
2. Caselli et al., *SpectralGCD: Spectral Concept Selection and Cross-modal
   Representation Learning for Generalized Category Discovery*, ICLR 2026,
   arXiv:2602.17395v2 (2026-02-19), full arXiv HTML paper and the
   [official repository](https://github.com/miccunifi/SpectralGCD) README.
   [Paper](https://arxiv.org/abs/2602.17395)

The arXiv API was used to identify the records and publication versions; the
method scope was checked against the full paper text. For SpectralGCD, the
official README confirms that spectral filtering consumes dataset examples,
known/novel class-name splits, and a text-concept dictionary, and that training
uses the GCD mixed labeled/unlabeled protocol. No repository code was copied or
run. No official code link was found during this limited InfoSculpt paper-page
check; this is not an exhaustive code-availability search.

## Method fit

### InfoSculpt

InfoSculpt combines category-level conditional mutual information on labeled
known-class data with instance-level conditional mutual information on all
data to suppress augmentation-induced noise. Its instance-level objective
explicitly uses the unlabeled set, which in the paper contains both remaining
known-class images and novel-class images. Therefore the proposed joint
representation is not a known-only teacher objective: reproducing its
distinctive contribution requires the mixed GCD data path and discovery-side
ownership. Reimplementing only its labeled-data CMI term would remove half of
the stated method and would be a new, unvalidated adaptation, not a faithful
Team A screening candidate.

### SpectralGCD

SpectralGCD constructs cross-modal image/concept representations from a CLIP
teacher, selects concepts using a covariance/spectral filter over dataset
examples, and trains with forward and reverse distillation in the GCD mixed
known/unlabeled setting. It is not a drop-in teacher-quality loss for the
current CIFAR-100 known-only teacher pipeline. Its distinctive claims depend
on a text-concept dictionary, cross-modal supervision, and mixed-pool
representation training. The official repository is available, but code
availability alone does not make the approach in-scope or establish an
independent known-only teacher benefit.

## De-duplication and decision

The local Team A record already covers known-label SupCon, proxy/center and
prototype objectives, feature/relational KD, CRD, ReLKD, CloSeR, spectral
routing, frozen ImageNet ResNet teachers, and the completed DINO-v1 package.
InfoSculpt and SpectralGCD add useful ideas for the discovery workflow, but
neither supplies a distinct, faithful known-only Team A experiment that can
pass the existing precondition gates. In particular, the DINO-v1 result is
not reopened: no temperature adjustment, adapter variant, or post-hoc metric
selection is proposed to reverse its preregistered failure.

Decision: do not implement or train either method in Team A, and do not use
the consumed seed 2194 or another existing split to create a performance
claim. Treat these papers as cross-team references. Reconsider only after
explicit workstream coordination and a separately registered experiment
whose inputs include an unused fresh split and a provenance-matched teacher;
any mixed-pool method must also define ownership and the allowed unlabeled-data
boundary before implementation.

## Evidence limits

This is a fit/scope screen, not an independent reproduction or a claim that
either method is ineffective. The arXiv versions and current project README may
change. No benchmark results were extracted for comparative ranking, and no
unknown/test data or metrics were accessed. Current local records still show
no available unused split–teacher pair for a new empirical Team A study.
