# How much can the solver learn by asking for just one check?

## Before measuring the value of a question

A solver that tests its whole answer against an
external source can [learn from corrections](traced-learning-from-corrections.md).
A solver that can only [test itself](traced-counterexample-teacher.md#cheaper-practice-explains-most-of-the-gain-from-internal-tests)
has only the information in the original request.
Suppose the environment offers new inputs, and the
learner can ask for **one output**. Does it know
which one would expose a mistake? Does asking pay
for itself on different requests?

Use the idea of [selecting informative inputs](https://arxiv.org/abs/2006.12638).
The learner here has only a single hypothesis. Look
for an input on which that hypothesis would have to
do something unlike what it did in the examples.
Diversity is cheap. An alternative is to test where
the *predicted* response falls outside prior experience.
Neither measures information gain directly.

* Only for training on the mining split, offer the
  inputs from additional training pairs, with their
  labels concealed. Start from the actual first fits
  of the ID-only, [25k ungraded learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  Use all the existing orders. Replay independently
  against the original training grade. Check **all**
  potential choices separately for this diagnostic.
  No selection on tune, dev or locked test.
* On each submitted answer choose the most novel
  input by distance to its nearest shown example.
  Use one minus Jaccard overlap of consecutive pairs
  of characters with boundaries on the serialized
  input. As a control try the longest input and the
  first input in the original file. Use the mean over
  all choices as the exact expected return for a
  random choice.
* Also try the response. First look for an input on
  which the submitted program fails to run or produce
  one result. Otherwise choose maximum distance of
  the **output** from the nearest demonstrated one.
  Try average input and output distance too. Break
  ties by starting order in the list. Use actual
  execution and charge for it if this proceeds.
  Report how many errors the learner can tell without
  any further labels purely because the program fails
  on an unlabelled input.
* Predict a single random check catches at least 50%
  of erroneous submissions, and novelty on either
  side adds five points to recall. Check against the
  longest input too. Keep the cheapest method among
  those meeting the recall gain, favoring input over
  output and a single ordering over combining them.
  Test a single check in practice if it catches at
  least half of errors. Require more than 90% of the
  value of complete checking to recommend replacing
  it on detection alone. Report the fraction of
  additional labels actually requested. A better
  error detector still needs a test on later requests.
  Prefix `qax` in `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-27 Pacific.
