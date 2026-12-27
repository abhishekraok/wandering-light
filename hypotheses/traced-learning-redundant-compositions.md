# Can exploration teach a solver which compositions repeat work?

## Before testing action pairs, 2026-12-25 Pacific

The [work filter](traced-expression-grammar.md) suppresses
expensive combinations absent from verified answers. That
can also remove useful computations whose first successful
application is still ahead. Try learning a reason to skip
an edge. A composition that always fails or copies one
argument should seldom add anything to an existing chart.

[QuickSpec](https://www.cse.chalmers.se/~jomoa/papers/Automated_Conjecturing_in_QuickSpec.pdf)
and [Ruler](https://arxiv.org/abs/2108.10436) suggest looking
for equalities among programs by experimentation. Here a law
is a conjecture. It can be wrong on a new task. The policy
can prune a promising branch, and every submitted answer
still needs ordinary verification.

* Start with [self-generated operands](traced-learning-without-requests.md).
  Use the lifted vocabulary with or without the corrected
  student's extra functions. Use only their definitions,
  with no solution archive during discovery. For each possible
  child call and parent argument slot collect up to 32
  well-typed parent applications. Use another exploration seed
  and fresh inputs for confirmation. Reuse child executions.
  Track distinct tuples, failures, constant outputs and
  equality to a particular operand of the composition or
  of the child itself. Count only successful child calls.
  Pool orientations conservatively for commutative operations.
* First compare requiring agreement in both runs versus one
  run, minimum 8 or 32 trials where supported. Contrast
  always failing, fixed projections, fixed literals and
  constant results. Separate trivial constants and avoid
  assuming projections when an argument never varied.
  Also try a permissive threshold of 95%. Keep reads and
  terminal joins. A skipped forward application costs wall
  and CPU and uses no VM attempt. Contrast with a shuffled
  decision by signature and the original solver.
* Use 10k and 50k on tune. Begin with the corrected student,
  lifted words, caching, delayed evaluation, 10% handwritten
  joins. Also try the equal-price learner with simple learned
  joins if the evidence transfers cheaply. Require at least
  10% lower search CPU with higher or equal solve rate or a
  point gain with positive 4+ at a cap and no more than half
  a point lost at the other. Count all learning costs, report
  first-use and steady-state separately, rotate close timings
  and give the cheaper method 25%, 50%, 100% more attempts
  then double to cover both job CPU and elapsed time.
  Compare to suppressing costly pairs solely from training
  searches before recommending a rule. Require a positive
  paired interval across source groups before dev. No fitting
  on tune, dev, or locked test.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout.

## Before comparing learning from actual calls, 2026-12-25 Pacific

Also collect the evidence for a composition while solving
earlier requests. An operation that only copies an input in
every trial is a candidate for removal even without a solved
program. This complements synthetic exploration. It also
distinguishes branches that never do anything new from
branches that only rarely reach an accepted solution.

* Profile 10k and, if needed, 50k mining searches of the
  fixed corrected student. Record immediate failures, trial
  and fuel counts, projections and successful promotion of
  distinct effects. Keep never-completed columns separate
  from proven failures. No hidden examples or grades enter
  the filter. Require identical attempts and submitted programs.
  Detector overhead counts toward training time.
* Keep the cheap pair mask from the earlier comparison.
  Test minimum support of 8, 32 or 128. Compare exact
  agreement with 95% and 99% thresholds. Separately keep
  all edges used by submitted training programs, or by
  verified training programs to compare to the earlier
  work filter. Test never retaining a distinct value
  versus always failing or copying a fixed operand.
  Use the same promotion criteria, equivalent unfiltered
  and shuffled controls, and report changes to attempts
  as well as actual compute. The main question is whether a
  semantic signal improves on suppressing expensive edges
  unseen in answers at matched work.

## Frequent wasted work beats the proposed semantic rules

**Only the existing cost filter passes the timing
screen.** In tune searches with the corrected
student, suppressing pairs that directly fail or
copy an input sometimes gives the solver fewer
attempts to make, but those attempts are cheap.
The ordinary filter suppresses expensive pairs
missing from the training answers.

| Learning rule | 10k | Solver CPU | 50k | Solver CPU | 50k attempts | 50k VM calls |
|---|---:|---:|---:|---:|---:|---:|
| Original | 71.48% | — | 73.88% | — | — | — |
| Synthetic failure, copy or literal | 71.13% | −2.53% | 74.23% | −6.46% | −1.67% | −1.92% |
| Also any measured constant | 71.13% | +0.88% | 74.23% | −8.24% | −1.68% | −1.99% |
| Actual failure or projection | 70.79% | +4.63% | 73.88% | +5.62% | −1.08% | −0.52% |
| Never retained a new value | 71.82% | +3.20% | 74.23% | +1.94% | −4.70% | −4.54% |
| Work filter, protect submissions | 71.48% | −12.78% | 74.23% | −10.18% | +2.09% | +2.06% |
| Work filter, protect verified only | 72.16% | −7.81% | 74.23% | −17.06% | +2.36% | +1.46% |

* The synthetic rule suppresses 11.38% of eligible
  edges. Even the steady-state result misses the 10%
  CPU criterion. Discovery and packaging alone added
  58.36 elapsed seconds. No case for repeating on the
  stream learner. At 50k the shuffled rule gives
  73.88%, saving 4.5% solver CPU.
* The 10k mining profile matches the uninstrumented
  search on 100% of submissions, attempts, executions
  and grades. Recording adds 5.14% CPU and 9.09%
  elapsed. The actual failure or projection mask at
  support 32 covers 6.44% of work. Targeting just as
  much work by cost saves 5.7% solver CPU at unchanged
  50k accuracy. No support threshold or protection
  variant of a semantic rule qualifies.
* At 50k the cost-only mask protects every submitted
  example, suppresses 35% of the remaining work in
  training and saves 5.6% CPU and 7.1% elapsed on
  the evaluation job. These are single timing orders
  with a frozen policy. Running a separate mining
  pass can cost much more than it saves. Keep the
  [previous dev evidence](traced-expression-grammar.md#dev-test-with-a-frozen-filter)
  and the [fixed-vocabulary result](traced-stream-learning.md#filtering-transfers-across-training-groups)
  separate.

See `launch/{eqmaskext.py,selflaws.py,derive-eqm.sh,edgefeed.py,profile_masks.py,profile-ef.sh,prune-eqt.sh,prune-eft.sh}`,
`eqm.npz`, `eqm-package.log`, `ef-proof.json`,
`efm-fit.log`, `{eqt,eft}{10,50}-proof.json` and
`audit-{ef*,eqt*}.json`. 2026-12-26 Pacific.

## Can one search teach shortcuts and exclusions together?

Registered 2026-12-26 Pacific. The [library can wait](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
until deployment without losing much of its measured
benefit. That leaves stable action identities throughout
practice. Use that opportunity to record which pairs
consume work and how often they enter an answer.

* Start with the same ID-only 25k practice as the
  previous comparison, using all submitted programs
  without grades. Learn the library and primitive
  statistics, making calls available only at deployment.
  Accumulate primitive work counters separately in
  each worker. The [earlier online collector](traced-stream-learning.md#filtering-before-the-next-batch)
  changed task dispatch. Keep dynamic scheduling.
  Suppress the costliest 35% of unprotected work
  using the existing rule, protecting every submitted
  path. Never mask new function edges. Verify exact
  trajectories and final weights against unprofiled
  practice, including the earlier launches. Recheck
  the mask against a separate reconstruction.
* On the same excluded sources compare with delaying
  calls without filtering (primary) and the original
  growing learner. Price projection, discovery, all
  training, recording and mask fitting, deployment and
  grading. Rotate order. Run 100k and 1M, without the
  indexed fallback. At each cap measure solver CPU,
  both whole-job clocks, attempts, VM calls, solves,
  errors and 4+. Try 10%, 25%, 50% and 100% more search,
  then double, to find the largest cap within the
  unfiltered bill and the first covering it. If the new
  policy overspends at the same cap, cover that bill
  with more unfiltered search too.
* Expect a gain at the longer cap. Screen on order
  zero. Proceed across orders if at either budget the
  mask saves at least 5% on both full clocks with at
  most half a point lost overall and a point lost at
  4+, or adds half a point with positive 4+ at affordable
  cost. If only the longer cap qualifies, include the
  shorter one for sensitivity. Use medians across orders
  after summing folds. Show each order. To claim an
  improvement require positive source-paired 95% lower
  bounds over both alternatives and better 4+ at
  covered cost, or 10% savings on both clocks at equal
  caps with interval ruling out a half-point solve loss.
  This is a test on training data. No dev or locked
  test. Evidence prefix `aw`.

### The long search just clears the screen

On order zero the learner delayed function calls until
deployment. Recording work and fitting the filter added
2.02% CPU and 1.53% elapsed **during practice**.
In deployment the filter saved 7.41% solver CPU at
100k and 7.26% at 1M against the same unfiltered
learner. Programs, learned prices and call definitions
before filtering matched exactly. The separate mask
reconstruction agreed, including which actions were
protected and how arguments were tied.

* At 100k solves stayed at 75.06% with 1.93% less
  total CPU and 2.10% less elapsed. At 110k the
  filtered learner reached 75.26% but overspent CPU
  by 0.08%.
* At 1M solves moved from 76.57% to 76.47% and
  4+ from 62.64% to 62.50%. CPU fell 5.59% and
  elapsed 5.07%. At 1.1M solves reached 76.57%
  for 0.15% more CPU and 0.60% more elapsed than
  the reference. Against using calls throughout
  practice at 1M (76.72%), savings were only
  3.30% CPU and 2.59% elapsed.

Continue both budgets across orders as registered.
See `aw0-results.json`, `practice-traffic-aw.log`,
`launch/{afterwork.py,awlearn.py,awtest.py,awcheck.py}`,
`aw-preflight.log` and `audit-aw*.json` in
`checkpoints/learning-value-20261221/`. 2026-12-26 Pacific.

## Filtering rarely changes which requests get solved

**Keep the simpler growing learner.** The filter reduces
deployment CPU for search but fails both registered tests.
Recording and filtering add 1.41% CPU and 1.88% elapsed
to practice, compared with delaying calls without the
filter. The median mask covers 31.49% of measured work.
It never blocks an edge used by a training submission.

| Limit | Delayed calls | Delayed and filtered | Growing | Filter vs delayed, points, paired 95% | Total CPU | Total elapsed |
|---|---:|---:|---:|---:|---:|---:|
| 100k | 75.01% | 75.00% | 75.13% | −0.02 [−0.26, 0.15] | −3.06% | −1.77% |
| 1M | 76.55% | 76.42% | 76.83% | −0.13 [−0.36, 0.02] | −5.18% | −4.60% |

* Against delaying alone the search uses 7.51% and
  6.47% less CPU. Attempts change by +0.19% and
  −0.17%, VM calls by +0.53% and +0.92%. At 100k
  the 4+ solve rate moves from 59.97% to 59.93% and
  errors from 17.96% to 17.99%. At 1M these move
  from 62.69% to 62.45% and 19.37% to 19.45%.
* At 110k the filter reaches 75.11%, ahead of
  delayed by 0.10 [−0.15, 0.29] and behind growing
  by 0.02 [−0.54, 0.50]. It fits on medians by
  less than 1% and exceeds each reference in some
  orders. At 125k it exceeds both. At 1.1M, 76.47%
  already costs more than both unfiltered options at 1M.
* Solve changes against delaying alone by presentation
  order were 0.00, −0.05 and 0.00 points at 100k,
  −0.10, −0.24 and −0.05 at 1M. CPU / elapsed savings
  were 1.93% / 2.10%, 1.98% / 0.98%, 3.26% / 1.77%
  and, for 1M, 5.59% / 5.07%, 3.44% / 0.58%,
  5.18% / 4.60%.
* Included order zero from the screen. Verified identical
  trajectories and learned estimates, independently rebuilt
  every mask and checked deployment grades. Training folds
  only. See `aw012-results.json`, `transfer-traffic-aw.log`,
  `aw*-work.npz`, `aw*.filtered.npz` and `audit-aw*.json`
  in the same directory. 2026-12-26 Pacific.

### Before using different filters for different questions

A pair of operations might be useful in one kind of
question and costly in most others. Can the learner
identify that distinction from its searches alone?
The [previous conditional library](traced-conditional-library.md)
removed an operation altogether. Test choosing one
of a few **pair** filters from the same request
features that the learner already computes. The
solver still has every original operation.

* Fit on `aw00-filter` above. Its primitive search
  work, ungraded submitted paths and visible practice
  examples are enough. The library becomes available
  after practice. Protect every edge in a submitted
  path within the corresponding group and every
  read. Pool the two slots of a commutative parent
  and leave new functions unrestricted.
* Split using a request feature threshold wherever
  doing so makes more work eligible. Estimate work
  in a child by its fraction of all requests times
  the global profile. Try quartile thresholds and
  midpoints between the extremes. Stop at depth two,
  with no child below 10% of all requests. Compare
  with global protection and with three independent
  shuffles of the features within practice and
  evaluation. All filters first suppress the
  costliest unprotected pairs by the practice
  profile, as before.
* On training tune use the same frozen model at
  100k. Record its unfiltered work per request and
  the pairs used in its submitted answers. How
  much measured work could each policy block
  while leaving 99% or 98% of **submitted paths**
  intact? Compare the best fraction in increments
  of 1% of unprotected mass in each leaf. Use
  neither correct grades nor the held-out examples
  for this diagnostic. Fit no parameters on tune.
  These are optimistic opportunities. A changed
  search can get an answer another way, or lose
  one even if the path is still available.
* The global filter already has about 90% of
  the traffic unprotected. Require 10% more
  removable work relative to both global and
  mean shuffled at either retention point before
  timing live jobs. Check longer paths separately.
  Prefix `cra`. 2026-12-27 Pacific.

### Different filters offer little beyond one global profile

**Stop before timing.** On training tune, targeting
99% intact paths gave the routed filter 9.72% of
all measured work against 9.54% globally and 9.89%
for shuffled features. At 98% the corresponding
figures were 25.89%, 30.05% and 21.88%. Neither
clears the 10% relative improvement over both
comparisons. At the original 35% cut within the
unprotected pairs, routing could suppress 18.33%
of work against 17.24% globally. Both kept 98.88%
of submitted paths intact, falling to 93.33% for
paths with four or more non-read operations.

These are profile weights, counting both operand
slots when applicable. Joins bypass the filter,
so checking every edge of a final path is conservative.
The measurements predict neither elapsed time nor
new solve rates. The first script indexed the
wrong branch on its high route. Its wrapper also
left an occupied log name. Neither attempt returned
a result. Corrected both and repeated from scratch.
See `cra-screen.log`, `launch/cra2.py`,
`cra2-screen.log` and `cra-results.json`.
2026-12-27 Pacific.
