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

## A short search can teach more than the start of a long one

**Use the real 25k practice for the next comparison.** It
passed the earlier screen on 34.80% of recorded attempts.
In a long search, the backwards phase starts after most of
the budget has been spent on forward work. A short search
still gets that alternative route.

| Practice | Attempts | Solved in practice | Frequency benefit | With library | Actions saved | Calls retained |
|---|---:|---:|---:|---:|---:|---:|
| Stop observing at 25k | 35.03% | 56.16% | 99.26% | 97.57% | 74.19% | 71.16% |
| Run at 25k | 34.80% | 64.98% | 99.81% | 99.31% | **98.09%** | **87.78%** |
| Stop observing at 50k | 59.51% | 59.62% | 99.36% | 98.21% | 83.14% | 79.97% |
| Run at 50k | 59.12% | 67.17% | 99.98% | 100.07% | 100.88% | 96.85% |
| Full 100k | 100.00% | 69.80% | 100.00% | 100.00% | 100.00% | 100.00% |

The final four columns use the full run's benefit as above.
The actual 25k run spent 60.96 CPU s and 18.86 elapsed s
on practice and fitting summed over folds. At 50k this was
87.16 and 22.52. Single measurements. The public training
command used selective verification. Every practice grade
checked independently.

* Of the solutions found after 25k, 52.50% came from
  backward joins. The shorter search solved 80.95% of
  those requests, with the identical program on 72.11%
  of them. It also solved 45.11% of the late forward
  group. At 50k, the corresponding recovery rates were
  93.20% and 37.10%.
* Restoring each kind of late solution in both possible
  orders attributes 61.14% of the lost calls and 73.01%
  of the lost compression at 25k to joined solutions.
  At 50k the shares rise to 77.67% and 93.04%.
  These are contributions to rediscovering a definition.
  Alternative ways to solve the same task can still exist.
* Of the calls missing in the 25k snapshot, 19.65% had no
  earlier support. For the other 80.35% the definition had
  already appeared but had not yet saved enough to justify
  its length. In the actual 25k run, 22.68% were absent,
  72.16% weakly supported and 5.15% displaced by other
  definitions.

See `d28r-results.json`, `launch/d28rgrid.py` and
`launch/d28qfix.py`. No fresh deployment here.

## Before testing shorter practice at a fixed job cost

* Train the same verified learner at 25k on each complement.
  Use all the scheduling options from [the recent comparison](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources),
  the same backward fraction, no correction, selective
  verification, 96 invented functions, one batch fit and
  ordinary grading on deployment. Verify the full practice
  and fit against the screening run. Time in fresh processes
  and use the established repeated 100k practice plus
  **150k deployment** on excluded sources as reference.
  Also remeasure its deployment to check cost drift.
* At equal 150k search, measure the cost and accuracy loss
  of shorter practice. Try 200k, 250k, 300k, 350k, 400k,
  500k, 600k and double further to exceed both costs.
  Use medians of full bills over orders. Require every
  repeat also to fit on both clocks for the primary cap.
  Check that it fits against both the earlier jobs and
  the refreshed deployment bills. Report the median choice,
  error rates, 4+ and source-paired 95% intervals. Freeze
  choices on costs alone. Regrade all submissions.
* Predict trimming practice hurts at equal attempts but
  the last strictly affordable deployment beats the
  reference. Proceed to the smaller dev job for at least
  +0.20 points with positive lower bound, nonnegative 4+
  change and at most 1.50 points extra wrong. Also consider
  a pure savings result if a predeclared **200k** limit
  saves at least 10% on both clocks, stays above −0.50
  points at the paired lower bound and loses at most 0.5
  points at 4+. Distinguish the two criteria. This is a
  test of the accuracy of the existing learner with less
  practice. A matched forward-only practice control would
  be needed to claim a specific benefit from keeping the
  second search method. Prefix `d28t`. No tune, dev or test.
  2026-12-28 Pacific.
