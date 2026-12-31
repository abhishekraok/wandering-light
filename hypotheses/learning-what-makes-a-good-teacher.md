# Which part of a more successful teacher can make its students worse?

## Before separating the effects of changes in practice

In a [training comparison](learning-to-correct-action-memory.md#before-changing-how-the-solver-finds-practice-programs)
a teacher learned during practice, found
more correct answers, and trained a weaker
student on tune. A search run supplies
several kinds of supervision. Even when
successful requests and the programs shown
to the student are identical, a change to
the vocabulary or to training examples for
early stopping can change the next search.

* Follow the [comparison of requests and
  answers](search-learning-across-machines.md#a-bias-in-which-requests-get-solved-can-survive-retraining).
  Use the frozen ordinary and checked runs
  from the practice study. Compare all
  combinations of four decisions. Choose
  the source of the successful requests.
  Choose whose path to use for requests
  both teachers solved. For a unique success
  use the only available successful path.
  Separately choose the source of the
  learned library and the source of the
  fitted early stopping predictor. These
  last two come unchanged from the respective
  full practice histories. Recompress selected
  paths in the chosen vocabulary before
  fitting prices. Keep the original order.
* Repeat for the other teachers from the
  same study, each against ordinary. No
  new practice or labels. Reproduce both
  endpoint models and the 175k training
  tune searches. Check all recompressed
  trajectories by expanding them. Regrade
  every answer after submission. Drop no
  stratum of tune. Preserve the compiler
  and every other deployment setting.
* Attribute the endpoint change in solves
  by switching one decision at a time from
  ordinary to the alternative, averaging
  over all switch orders. Compute the same
  contributions for wrong answers and work.
  Sum to the observed change for every
  request. Resample whole tune sources
  together across all choices. Also report
  changed paths and library overlap. Use
  the other teachers to check direction,
  since they use the same population.
* Predict a negative effect of changing the
  library in the primary comparison, larger
  than changing the path for common lessons.
  Pursue an alternative if any component
  loses at least half a point with a paired
  95% upper bound below zero, or if it loses
  at least half a point on average and has
  the same sign in at least 80% of teacher
  comparisons. These contrasts explain a
  particular set of tune results. Check any
  remedy without training on the scoring
  sources. No timing, dev or locked test.
  Prefix `d28vv`, 2026-12-30 Pacific.
