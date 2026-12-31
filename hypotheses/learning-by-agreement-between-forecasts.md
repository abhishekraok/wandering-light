# Can predictions teach a solver without learning a translation?

## Before matching requests by their forecasts

An unfamiliar policy can describe what
two tasks have in common without identifying
a single operation of the local language.
Try transferring **which problems are alike**.
Can we eliminate the [sequential credit assignment
across names](learning-to-use-a-foreign-policy.md#before-transferring-anonymous-advice-across-machines)
and summarize earlier problems with addition alone?

Use a [probability product kernel](https://www.jmlr.org/papers/volume5/jebara04a/jebara04a.pdf)
with a reference measure. Let p and r be two
forecasts by an external solver, and q its
smoothed prior. Compare them by

    K(p,r) = sum_i p_i r_i / q_i.

This scores sharing an unexpected preference
more strongly than sharing a common one.
A forecast equal to q has similarity one
to every request. Splitting a coordinate
in fixed proportions throughout p, r and q
does not change any similarity.

For each local action a accumulate the
earlier forecasts weighted by how often the
solver used a in its answer. Include one
initial vote q. Predict a multiplier for the
local probability of a by averaging K across
these votes. Normalize after multiplying
the existing local probabilities. The state
is one matrix and its column totals, independent
of stream length. Updates add outer products.
They can be combined in any order given
the same history of local answers.

* Use [the Python to stack streams](learning-to-use-a-foreign-policy.md#advice-from-python-helps-short-stack-searches)
  with shuffled requests, same anonymous
  forecasts, fixed solver, 10k and 100k
  attempts. No new tests or grades during
  learning. Count calls in the program the
  search actually submits. Verify agreement
  with direct summation, splitting coordinates,
  and reversing the order of a fixed history.
  This does not imply search is order independent.
* Compare the primary prior to a uniform q,
  the original online translation with uniform
  reference, and its fixed baseline. Isolate
  the effect of **rare** agreement by keeping
  the forecasts intact and using uniform q.
  To test whether learning the foreign policy
  matters, keep the sorted probabilities
  unchanged and assign ranks using shuffled
  training targets or permuted feature weights.
  Use uniform q for these controls and compare
  with the real uniform method. Also test
  weighting only by how often a local function
  occurred. Measure predictive lift on calls
  from the fixed solver with common history.
* Predict at least a point over fixed at
  10k, an advantage over the translation
  in either solves or wrong answers without
  losing solves, no loss on long requests
  or at 100k, at most 0.5 points more wrong
  than fixed, and no more executions. Use
  95% intervals pairing whole streams after
  averaging the two foreign policies. Require
  a positive lower bound over fixed to
  pursue transfer and an advantage against
  both matched controls to credit the learned
  rankings. For promising results check the
  reverse direction and the costs of learning.
  This comparison excludes fitting and update
  time. No tune, dev or test. Prefix `d28wl`,
  2026-12-30 Pacific.
