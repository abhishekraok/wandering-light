# Do predicted calls help price the operations inside them?

## Before passing predictions down to the components

An [anonymous planner](learning-a-plan-before-its-functions.md#a-plan-can-tell-the-learner-which-names-to-ask-about)
chose better questions when it counted uses
inside predicted calls. In ordinary search
the planner already knows every name, but
a useful procedure may have relatives. For
example, a strong prediction of a function
that sorts and then selects an element might
also support sorting before other selections.
[Changing the training targets](traced-recoding-solutions.md#masking-internals-loses-to-random-thinning)
also changes predictions for the invented
functions. Here keep those predictions fixed.

* Use the 100k verified practice and the
  trained model of the [combined learner](traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev).
  On every price request, including generated
  subproblems, add to each primitive half the
  probability of each learned function that
  uses it. Count once per distinct component.
  Rescale primitive probabilities together to
  keep their total mass and leave all learned
  probabilities as they were. Test full
  strength too.
* Control for giving more credit to common
  primitives by replacing the predictions on
  learned functions with the training prior
  over learned functions, keeping total
  predicted mass. Separately permute the
  probabilities among learned functions
  with the same number of distinct components
  before passing them down. This keeps the
  total size of the adjustment for that
  request. Use seed 941304. Check prices
  independently and count changed answers.
* On training tune use compiled loops, early
  stopping with learned verification,
  indexed and affine proposals as usual.
  Test 10k and 175k, the latter primary.
  Regrade every submission. Seek half a
  point over ordinary prices, gains over
  both controls and a gain on longer
  programs at 175k, with at most a point
  more wrong, at most 5% extra attempts and
  at most half a point lost at 10k. Prefer
  half strength if both qualify. Only then
  check excluded training sources with the
  cost of practice and deployment included.
  No dev or locked test. Prefix `d28tz`
  under `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
