# Can a pupil learn which demonstrations to ask for?

## Before choosing one short exam for each argument type

The [pupil](traced-teaching-by-example.md#the-ordinary-solver-learns-the-same-functions-and-saves-work)
can recover a large part of what a stronger
machine learned. It starts by running a teacher
on many inputs. What if only a few queries are
available for each new lesson? Can the pupil use
its **own** programs to pick them in advance,
before the identity of any teacher is known?

An example can separate two hypotheses if both
answer and disagree. Prefer examples that would
separate hypotheses left indistinguishable by the
previous questions. This uses the idea of
[tests that distinguish alternatives](https://users.dimi.uniud.it/~giuseppe.lancia/psdir/TestCover.pdf)
and [active learning by disagreement](https://www.cs.jhu.edu/~jason/papers/zhong%2Bal.arxiv22.pdf).
Here the alternatives are programs already
available to the pupil. They may all be wrong.
Use the selected inputs over and over for any
unknown function with the same argument types.

* Start with the smaller pupil and the original
  teacher `lost-ordinary-after`. Freeze the same
  fresh panel pairs and shuffled courses as
  `original0`, `original1` and `original2` of the
  previous study. Use the exact original
  assessment even for lessons with too few valid
  demonstrations. The common unlabelled inputs
  are supplied externally as in the earlier study.
  They were generated with the intact initial
  vocabulary and made available to every selector. No teaching on the new panel.
* Before querying any teacher, run every available
  nonconstant pupil operation on every compatible
  argument assignment including repeats, plus
  individual input reads. Collapse identical
  columns. Count pairs of programs that both
  return a result but disagree on an input.
  Greedily maximize that count, downweighting
  already separated pairs by 75% per separation.
  Compare first in shuffled order, highest valid
  coverage and highest static separation. Ties
  favor earlier examples. Do it once per input
  signature. The pupil receives only the answers
  to the selected questions. Charge for undefined
  answers too.
* Allow 4 or 8 teacher queries per lesson, with 8
  primary. Retain the full-panel version as a
  reference. Require varying defined answers to
  start, then use the ordinary count-and-call
  learner up to 25k proposals per lesson. Grade
  every submitted function on fresh inputs as in
  the earlier study. Measure recovery, erroneous
  submissions and teacher calls saved. Predict
  three points over random at 8, also beating
  highest validity and static separation. Over
  random alone warrants checking different
  teachers if the gain is at least three points
  on average and positive on all orders. Check
  a new language if this replicates. No claim of
  cheaper compute from fewer teacher calls alone.
  Training only. Under
  `checkpoints/learning-value-20261221/` use
  prefix `exa`, 2026-12-27 Pacific.

## The most disagreements give a biased exam

| Rule | Recovery at 4 | Recovery at 8 | Wrong at 8 |
|---|---:|---:|---:|
| Shuffled | **71.98%** | **80.92%** | 9.18% |
| Most valid | 57.00% | 59.90% | 17.63% |
| Most disagreements | 48.79% | 57.25% | 23.67% |
| Discount earlier disagreements | 65.22% | 74.64% | 16.91% |

At eight queries the greedy choice lost to shuffled
examples in every order. It elicited answers to
91.55% of lessons, compared to 90.10% for shuffled.
The main failure was choosing an incorrect function.
The full version reproduced earlier programs and
grades with 91.30% recovery **over all lessons** and
1.93% wrong. The earlier 90.62% concerned inventions
only. The short versions used 1.64% or 3.29% of
teacher calls. Accepted functions count as wrong
if fresh variation is insufficient to confirm
them. Assessment was available on 99.28%.

See `launch/exa.py`, `launch/exacheck.py`,
`exa-choices.json`, `exa-frozen.json`,
`exa-report.json`, `exa-fit.log` and
`exa-check.log`. 2026-12-27 Pacific.

### Before covering the different ways programs can agree

Seeking disagreement may omit situations where
two routines agree. Cover the input space using
the partition each input induces on the pupil's
programs. This uses [facility location](https://submodlib.readthedocs.io/en/latest/functions/facilityLocation.html)
for representative selection.

* Keep the pupil alternatives, pool, teachers,
  budgets and scoring above. Describe each input
  by the behavior of every pair of operations.
  Record agreement, disagreement or at least one
  missing. Similarity between inputs is the share
  of matching descriptors. First maximize average
  similarity to all inputs. Then greedily maximize
  improvement in similarity to the nearest selected
  representative.
* Compare with choosing the input least like its
  nearest representative after the same start.
  Also try greedy test cover with no credit for
  repeated disagreements, and coverage of both
  first agreement and first disagreement. Break
  ties by original order. Use shuffled and discounted
  selection above as controls. Predict representative
  selection beats shuffled by three points at eight
  queries. Require that margin and an advantage
  in each order for any rule to proceed to new
  teachers. No repeated tuning of the geometry.
  Prefix `exb`, 2026-12-27 Pacific.
