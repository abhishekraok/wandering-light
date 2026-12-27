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
