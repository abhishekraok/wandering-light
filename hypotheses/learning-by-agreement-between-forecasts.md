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

## Before reversing transfer and comparing a sum with a mean

[Earlier Python search](learning-to-use-a-foreign-policy.md#counting-local-python-calls-beats-advice-from-the-stack)
benefited from local counts. Multiplying
the mean similarity by the same local count
gives the **sum** of those similarities,
including the initial unit. This removes
the division per action. A normalized
sum with uniform local costs predicts
actions by a kernel average, implementable
by the same ordering of matrix products as
[linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html).
A mean instead estimates how much
the *current* request resembles the history
of a given action, independent of how
much history it has.

* Before seeing the previous comparison,
  commit to this test on Python regardless
  of the result on the stack. Keep the old
  anonymous stack donor trained on ungraded
  submissions. Use the identical typed Python
  streams of distinct roots, at 256 attempted
  applications per request. Verify equal
  costs, counting and the old translation.
  Compare averaging and summing against each,
  using both the donor prior and uniform
  reference. Primary sums with the prior.
* Repeat with the original probabilities
  assigned by the ranks from shuffled labels
  or permuted axes. Compare with uniform
  reference on all three. Check direct
  summation, the application charge and
  every returned program. Compare predictive
  lift on equal-price paths and report solve
  and work with the learner's own updates.
* Seek 0.5 points over counting, a positive
  stream-paired 95% lower bound, a gain on
  long paths and no higher application use.
  Require an advantage over both scrambled
  rankings to credit training the donor.
  This test charges no time for the initial
  donor or online updates. No stack dev
  or test. Prefix `d28wm`, 2026-12-30 Pacific.

## Stronger prediction loses to counting on Python

![Transfer to Python by adding or averaging similarities](../reports/learning-value-20261221/weighing-python-solutions-by-stack-agreement.png)

**The strongest result came from the
shuffled control.** Summing agreement
relative to the donor prior gave 35.59%
solved. It gained 2.02 points [1.37, 2.77]
on equal prices but lost 0.27 [−0.21, 0.79]
to counting. Averaging with uniform reference
and ranks learned on shuffled targets
beat counting by 0.53 [0.16, 0.95].
This control was one of several comparisons.

| Weights for previous calls | Solved | 4+ | Budget used | Forecast lift |
|---|---:|---:|---:|---:|
| Equal prices | 33.56% | 1.58% | 73.11% | 0.00% |
| Count | 35.85% | 4.32% | 71.22% | 8.37% |
| Translate | 34.95% | 3.65% | 71.65% | 16.53% |
| Mean | 34.95% | 3.57% | 71.83% | 15.30% |
| Sum | 35.59% | 4.07% | 71.07% | 20.35% |
| Mean, uniform reference | 35.74% | 4.40% | 71.07% | 19.92% |
| Mean, shuffled targets | 36.38% | 4.90% | 71.05% | 6.05% |
| Mean, permuted axes | 35.53% | 4.40% | 71.13% | 11.50% |
| Sum, uniform reference | 35.37% | 5.07% | 71.51% | 0.23% |
| Sum, shuffled targets | 35.69% | 4.90% | 71.53% | −15.61% |
| Sum, permuted axes | 35.80% | 5.32% | 71.43% | −8.90% |

* The sum gained 0.64 points [0.10, 1.16]
  over the mean using the donor prior. With
  uniform reference the sum lost to both
  scrambled rankings. Lift compares geometric
  mean probability on fixed-solver calls to
  equal prices. It favored the sum using the
  prior. The best solve rate instead used a
  weak predictor. Each learner consumed its
  own answers during search.
* Checked actual application charges, previous
  controls, programs and updates using direct
  summation. The first run tried to hash a
  donor before writing it. Corrected before
  deployment. Paired intervals by stream,
  excluding donor and update costs.
  Registered in `3960a26c`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28wm-frozen.json`, `d28wm-results.json`,
`launch/d28wmfix.py` and `launch/d28wmverify.py`.

## Before discarding the external forecasts

If every similarity equals c, the sum over
earlier calls with the initial vote becomes
1 + c n for n uses of a local function.
The mean becomes (1 + c n) / (1 + n).
A weak predictor can therefore give each
used action a bounded discount. Does the
first use of an action already tell us
most of what we need?

* Use the same Python streams and budgets.
  Commit to c = 4 for the primary mean.
  Compare c = 2 and 8, sums, ordinary
  counts and equal prices. Replace n by a
  single bit for ever used. At c = 4 the
  first vote gives 2.5, so use that same
  multiplier for every familiar function
  in the one-bit variant. Test also a
  shuffled mapping from recorded counts
  to affected actions, fixed throughout
  the stream. Seed 0 per block. Replay
  all prices from histories and exposures.
* Compare with the previous best scrambled
  forecast, with ties judged on the simpler
  rule. Predict the primary mean gains 0.4
  points over counting, with a positive
  paired 95% lower bound and at most 0.2
  points behind the previous best. Expect
  a gain on 4+ and no increase over counts
  in the share of the application budget
  used. Require a gain over shuffled
  assignment. Compare later requests to
  early ones within each stream. This
  diagnoses the earlier result on the same
  data. It cannot confirm a new best rate.
  If a simple rule passes, price the updates
  and repeat with a fresh order. No stack
  dev or test. Prefix `d28wn`, 2026-12-30 Pacific.
