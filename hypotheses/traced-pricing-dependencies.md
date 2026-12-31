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

## The same credit loses ground when every operation is known

![Passing predicted function use down to the components](../reports/learning-value-20261221/credit-for-the-parts-of-a-function.png)

**Keep ordinary prices.** A planner needs
to identify the components to compile a
function. Once it can use the function,
the evidence for trying its components
separately is weaker.

* At 175k on training tune, giving each
  component half the predicted mass of the
  function before rescaling lowered solves
  from 77.32% to 76.29%. The change was
  −1.03 points [−2.60, 0.35]. At four or
  more steps it was 68.14% vs 69.03%.
  Wrong answers rose from 17.87% to
  18.90%. Attempted calls rose 1.14%.
* The intervention changed 37.86% of
  request and operation prices and 7.22%
  of submissions. Shuffling which functions
  got which predictions yielded 77.32%.
  Substituting the prior in this step
  gave 76.29%. Full strength reached
  75.26% vs 76.98% for the shuffle and
  76.63% using the prior.
* At 10k half and full strength gave
  71.13% and 69.76% vs 73.20% normally.
  Full strength lost 3.44 points [0.65,
  6.46]. Both rules missed the screen.
  The failures give no reason to expect
  that reversing the rule would help.
* Rebuilt the fit, checked prices separately
  from the trees, checked early decisions
  and baseline parity, and regraded all
  submissions. Paired 95% intervals by
  source. No new cost, dev or test claim.
  Registered in `1cf3c319`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28tz-frozen.json`, `d28tz-results.json`,
`d28tz.log` and `d28tzscore.log`. Under
`launch/` see `d28tzentry.py`, `d28tzcell.sh`,
`d28tzgrid.py` and `d28tzscore.py`.
