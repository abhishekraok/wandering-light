# When has a search taught enough to stop practising?

## Before measuring what late discoveries teach

**The useful event in practice might be learning an operation
that shortens other solutions.** Counting new answers treats
all of them alike. Expensive tasks may supply the only evidence
for a new procedure. Or the learner may already know how to
express most of what future practice will find.

[Library learning](https://arxiv.org/abs/2006.08381) and
[compressing program collections](https://arxiv.org/abs/2211.16605)
suggest a simple transfer test. Measure how cheaply we can
describe programs discovered **elsewhere**, using the new
procedures and the frequencies learned with them.
[Optimizing compression on the training solutions](traced-choosing-reusable-functions.md)
and [trying to keep the submission rate in a target range](traced-practice-horizon.md#the-savings-were-real-but-the-shorter-practice-lost)
have not sufficed to improve search. The question here is how
much expensive practice a learner can do without.

* Use the [same 100k practice trajectories](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  and source folds. Take a snapshot of verified solutions
  whose recorded search work is at most 1k, 5k, 10k, 25k, 50k
  or 100k attempts. Per request clip the recorded work at that
  threshold to estimate a work fraction. This is a proxy.
  A shorter actual attempt cap also moves the switch to backward
  search, so it can yield different programs.
* From each snapshot induce the standard library with up
  to 96 definitions. Apply the same shortest-token rewrite to
  the held-out sources' verified **practice** programs written
  in the base language. Check parity for training rewrites
  and invert every held-out rewrite before counting it. Measure
  fractional savings in actions including reads, relative to
  the raw programs. Independently estimate a code length from
  unigram frequencies with add-one smoothing. Include end and
  copy symbols, with a uniform index for each copy. Report
  savings relative to a uniform distribution over the original
  alphabet. Show frequency learning alone without rewriting.
  Condition on the learned library being available to both
  sides. These measures test generalization of the code. They
  omit learning cost and are proxies for search utility.
* Compare to the same volume of verified programs sampled
  uniformly in each training complement, keeping file order.
  Average over seeds 0 through 4. Also measure the share of
  function calls in correct [150k deployments](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  whose definitions remain available. Count occurrences, verify
  the full library against the archived fits and keep folds
  separate until aggregating. Deployment is used only for this
  retrospective check on excluded training sources.
* Expect the first 25k to retain over 90% of the full coding
  benefit while using at most 60% of the attempts. I expect
  **more** of the savings from frequency learning to survive
  than of the savings in action count. Test the 25k cap live
  if it meets those work and coding thresholds and retains at
  least 80% of the full reduction in actions and 85% of calls.
  Otherwise test 50k if it meets the same retention criteria
  with at most 80% work. No solve claim until then. If neither
  qualifies, examine the source of irrecoverable losses before
  changing practice. No tune, dev or test. Prefix `d28q` under
  `checkpoints/learning-value-20261221/`. 2026-12-28 Pacific.

## Early programs predict frequencies and miss useful procedures

![Fractions of coding gains and useful calls retained against search attempts](../reports/learning-value-20261221/practice-compression.png)

**Neither snapshot qualifies for the live test.** At 25k the
early solutions retain 99.26% of the reduction in code length
from learning base operation frequencies, but just 74.19% of
the reduction in action count from rewriting programs. They
also miss definitions behind 28.84% of the calls in correct
deployments. At 50k the retained share of calls is still
below the 85% target.

| Keep through | Work | Verified paths kept | Frequency benefit | With library | Actions saved | Calls retained |
|---|---:|---:|---:|---:|---:|---:|
| 1k | 2.49% | 40.47% | 96.45% | 91.95% | 27.86% | 27.83% |
| 5k | 9.82% | 61.20% | 98.50% | 95.29% | 45.89% | 44.96% |
| 10k | 17.13% | 71.18% | 98.89% | 96.15% | 58.21% | 56.42% |
| 25k | 35.03% | 80.46% | 99.26% | 97.57% | 74.19% | 71.16% |
| 50k | 59.51% | 85.42% | 99.36% | 98.21% | 83.14% | 79.97% |

The last four columns are percentages **of the full benefit**.
With all practice, learned frequencies alone reduce the uniform
code length by 42.30%. With the library that becomes 44.59%.
The library shortens the held-out action sequences by 11.75%.
Input references pay for their positions. Every rewrite expands
back to the original expression after the solver's normal
ordering of commutative children. All full libraries matched.

**The choice of programs matters.** At the same volume of
training solutions as the 25k snapshot, random subsets retain
97.04% of the action reduction and 88.14% of calls. Across
folds the 25k snapshot retains 69.75% to 79.07% of the action
reduction. This is conditional on having done the longer
search. Random selection from the answers gives no free way
of avoiding the work to find them.

The initial diagnostic stopped on a missing symbol in the
zero-data frequency map. Made unseen counts zero as intended
and reran. See `d28q-results.json`, `d28q.log`, `d28qfix.log`,
`launch/d28q.py`, `launch/d28qfix.py` and
`launch/plot-practice-compression.py`. No solver change.

## Before locating the missing procedures

A search that tries a second method late may look much more
expensive to learn from than it is. Our teacher reserves a
tenth of its attempts to work backwards. A snapshot through
25k of a 100k search can therefore drop an entire class of
programs that the shorter search could have discovered.

* Split late verified solutions into answers found by a
  backward join and other answers. At 25k and 50k add back
  either group separately. Attribute the change in the
  earlier action and call measures by averaging both
  orders of addition. Count missing call weight by whether
  the definition had no earlier support, insufficient support
  for positive savings, or was outcompeted for a slot.
  A restoration is diagnostic, never free supervision.
* For the same training complements, run 25k and 50k practice
  **only**, with the real forward and backward budgets,
  both scheduler options and selective verification. Require
  independent grading of complete attempts. No deployment yet.
  Report what share of late join solutions are rediscovered,
  how many solved requests earlier snapshots missed, the two
  measures of code length, action compression and retention of
  useful definitions against the same other sources as above.
  Include a single measurement of practice and fitting time
  for orientation. No timing claim.
* Predict the backward group explains at least half the
  missing call weight and that an actual shorter search
  beats the snapshot. If the actual 25k or 50k practice
  passes the original criteria for retained coding benefit,
  compression, calls and work, take the shorter qualifying
  limit to a live cost comparison. Otherwise investigate
  where late ideas first appeared. No tune, dev or test.
  Prefix `d28r`. 2026-12-28 Pacific.
