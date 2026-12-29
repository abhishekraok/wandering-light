# Can a learner price the work of executing an operation?

## Before changing the odds of expensive actions

The [temporary guide](traced-feedback-and-discovery.md#the-temporary-guide-favors-paths-that-it-already-likes)
spent 60.64% more CPU per attempt on later requests.
An action that appears in many solutions may still be
too costly to try indiscriminately. The [earlier
correction](traced-learning-from-attempts.md) counted
attempts relative to uses. Here estimate work per
attempt, including calls made to complete a delayed
calculation. Adjust the next policy once, before
serving new requests.

This borrows the distinction between evaluations
and their costs from [cost-aware optimization](https://arxiv.org/abs/2003.10870).
Here the score is the probability of an action in a
verified solution. The solver's search over compositions
means dividing that score by a cost is only a heuristic.

* Profile the `d28z` 100k verified practice on each
  training complement. Require the same programs,
  grades and work counters. Collect applications by
  operation and VM fuel charged on actual execution
  including deferred evaluation and excluding top-level
  cache hits. Use the existing 16 units of work per
  application plus the observed fuel. Smooth the mean
  with 32 applications at the pooled mean. Price
  operations learned after practice at the pooled mean.
  A VM charge is a proxy, so measure real CPU and
  elapsed. No changes to the VM, ordinary cost bound
  or treatment of a solution.
* With the fixed learned dictionary and model, subtract
  half the log of relative cost from each logit. Repeat
  with the opposite sign. Compare to zero correction,
  shuffling the correction within argument signatures
  and assigning the same costs in order of increasing
  expanded program length within signature. Hold the
  distribution of corrections fixed in those last
  controls. Check actual changes in integer prices and
  ordering. Use one training history per fold as in
  the fit. At deployment never observe grades, work
  measurements or other requests.
* First screen at 200k on excluded sources, warm
  builds, end-only deployment, 10% backward steps and
  the usual scheduler. Rotate the arms. Regrade
  independently. Verify ordinary model parity. Assess
  4+ and overall solve and wrong rates paired by
  generating program. For this diagnostic compare
  deployment cost. Predict 10% less CPU with at most
  0.25 points lost in solves, 0.50 on 4+, and greater
  savings than the length rule.
* Proceed for at least 8% savings of both deployment
  clocks within those loss limits, or 0.50 points
  gained overall, no loss at 4+ and at most 3% higher
  CPU and elapsed. Allow a simpler passing length
  rule as a secondary result. Only then measure costs
  including training and learning the correction,
  repeat across orders and reinvest as in the
  [live comparison](traced-pricing-answers.md#before-reinvesting-the-savings-from-predicting-mistakes).
  For transfer require either a positive paired 95%
  lower bound with improvement at 4+ at covered cost,
  or 5% whole-job savings on both clocks with lower
  bounds above −0.50 overall and −1.00 on 4+. Keep
  comparing to the length and shuffled controls.
  No tune, dev or test. Evidence prefix `d28aj` in
  `checkpoints/learning-value-20261221/`. 2026-12-29 Pacific.

## Paying attention to execution saves time and loses longer solutions

![Execution work and results on longer programs](../reports/learning-value-20261221/pricing-execution.png)

Charging for measured effort saved **15.40% CPU**
and **14.95% elapsed** in a single deployment sweep.
It missed the limit on losses at 4+. Reassigning the
same measurements in order of program length saved
as much time and lost less at 4+. That rule still
uses the measured cost distribution by signature.

| Cost assigned to the action | Solved | 4+ | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| None | 76.42% | 62.92% | 18.07% | Reference | Reference |
| Measured | 76.38% | 61.80% | 17.83% | −15.40% | −14.95% |
| Reordered by length | 76.33% | 62.22% | 17.97% | −15.69% | −15.15% |
| Shuffled within signature | 76.23% | 61.94% | 18.02% | +4.81% | +3.90% |
| Opposite sign | 75.50% | 61.38% | 18.46% | +29.60% | +28.16% |

The measured correction changed 77.19% of integer
prices and the set of ten cheapest actions on 94.74%
of requests. It made 3.39% more attempts and 8.52%
more uncached calls while reducing solver CPU by
18.68%. Some actions applying a function to a list
cost over 14 times the mean per proposal in every
fold. The measured rule lost 0.05 points [−0.77,
0.64] overall and 1.12 [−2.49, 0.14] at 4+. Ordering
by length lost 0.70 [−2.10, 0.68] at 4+. Neither
qualifies for a full cost sweep.

Practice decisions and counts agreed, ordinary
deployment reproduced its earlier answers and work
and independent regrading passed. These are warm
deployments at the fixed 200k search limit and
exclude the cost of learning. See `d28aj-results.json`,
`d28aj.log`, `launch/d28ajentry.py`,
`launch/d28ajentry.sh`, `launch/d28ajnative.py`
and `launch/d28ajgrid.py`. 2026-12-29 Pacific.

## Before predicting how the price of an action changes with the request

An operation that loops over an argument can be
expensive on one problem and cheap on another.
A fixed surcharge might discourage the very action
needed on the cheap problem. Can we predict *relative*
execution costs before searching, using the request
description the policy already computes?

* Reuse the instrumented 100k practice traces above.
  Recover one observation per request, checking all
  repeated observations. On each training complement
  fit the cost table exactly as before. On top of it
  regress the log ratio of observed cost per application
  to this table separately for each action. Use the
  same input and output features as the policy, centered
  and scaled on the complement only. Weight by attempts
  normalized to one per operation, use a ridge penalty
  of 0.1 on mean squared error and clip predicted cost
  multipliers to [0.25, 4]. No correction for unobserved
  actions. Compare a regression on log mean and maximum
  displayed pair length, the length-ordered cost table,
  a constant price for all actions and shuffling the
  full conditional corrections between requests.
* On excluded sources predict the distribution of
  execution work *within each request*. Multiply
  estimates by the actual attempts at scoring only.
  Normalize predicted and actual work to shares.
  Use half the sum of absolute differences, weighted
  by total work across requests. Record any charge
  outside observed applications. This tests the
  distribution of work given the mix of actions.
  It cannot predict how many attempts the solver
  will make or how it will change its mind.
* Expect a relative error reduction of 10% over
  the measured table. For a deployment trial require
  that reduction in aggregate and an improvement in
  each fold over the table and shuffled requests.
  Include the simpler regression if it passes.
  For a survivor separate the effect of the varying
  component by also changing prices relative to each
  operation's own average. Keep the original screen
  on 4+ and cost, measuring fresh deployments before
  any timing extension. Same training sources, no
  tune, dev or test. Evidence prefix `d28ap`.
  2026-12-29 Pacific.

## The same operation can have a predictable change in cost

Using the displayed inputs and outputs cut the error
in *relative work* by **31.98%** compared with giving
each operation its average cost from practice. Using
only the length of the request cut it by 11.95%.
Both improved on every fold. The conditional estimates
lost their advantage when assigned to a different
request.

| Cost per attempt | Share of work assigned to the wrong action |
|---|---:|
| Constant | 61.67% |
| Match cost to operation length | 26.32% |
| Average from practice | 17.24% |
| Also use request length | 15.18% |
| Shuffled request length | 18.05% |
| Use full request features | 11.72% |
| Shuffled full features | 20.29% |

For this diagnosis the prediction knows the number of
attempts per action when scoring. All observed charges
had an attempt. No measured work on a new request is
available when choosing the policy. These are the
untrained solver's practice searches, so moving to a
search with an expanded library is a further change in
distribution. No speedup implied by the diagnosis.
See `launch/d28apgrid.py`, `d28apgrid.log` and
`d28ap-results.json`. Low-priority, single-threaded
analysis on separate logical CPUs during the dev
timing sweep. 2026-12-29 Pacific.

### Before using the predicted change inside search

A penalty for being expensive *on this task* might
avoid the loss from penalizing every use of an
expensive action. The original pricing model already
computes the full features. Reuse them.

* Keep the [execution study](#before-changing-the-odds-of-expensive-actions)
  split, 100k verified practice, action model, 200k
  deployment, controls on replay, costs and thresholds.
  Reproduce ordinary search and the measured global
  correction on exactly the same solver. Keep length
  ordering as a control. For the new rules only use
  the corresponding fitted coefficients from the
  training complement, with the same clipping as in
  prediction. No observation of deployment work.
* Multiply the global per-action cost by the predicted
  ratio, then apply the previous half-log adjustment.
  Also try the **ratio alone** relative to the original
  learned policy. A value of two means the action is
  predicted to take twice its usual work on this task.
  Run both with full features and the simpler request
  length. Reverse the sign of the full ratio as a
  control for direction. Leave novel actions alone.
  Check the actual prices against an independent
  reconstruction, including rounding. Compare to the
  global rule to identify what conditioning contributes.
* Expect the full ratio alone to preserve 4+ better
  than the unconditional correction, at a smaller
  CPU saving. Extend only under the earlier eligibility
  rules, against ordinary deployment and on these
  excluded training groups. Further claims require
  the comparison with appropriate simpler alternatives.
  No tune, dev or test. Prefix `d28aq`. 2026-12-29 Pacific.

## A better estimate of cost still loses longer solutions

![Predicting and pricing execution work](../reports/learning-value-20261221/conditional-work.png)

The full request helped the forecast but using it
to adjust every cost lost **1.54 points** on 4+
[−2.97, −0.14]. Using just the predicted deviation
from a typical request reduced that loss to 0.42
[−1.27, 0.41] and saved only 3.67% CPU. Neither met
the joint target. Keep the original action model.

| Adjustment, 200k | Solved | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| None | 76.42% | 62.92% | 18.07% | — | — |
| Action average | 76.38% | 61.80% | 17.83% | 17.12% | 16.45% |
| Order by code length | 76.33% | 62.22% | 17.97% | 16.13% | 15.24% |
| Average and full request | 76.18% | 61.38% | 18.02% | 18.14% | 17.57% |
| Average and request length | 76.47% | 61.94% | 17.73% | 16.26% | 15.54% |
| Change with full request only | 76.38% | 62.50% | 18.07% | 3.67% | 3.07% |
| Change with request length only | 76.23% | 62.36% | 18.22% | 2.73% | 2.26% |
| Reverse full change alone | 76.33% | 62.22% | 18.12% | −1.69% | −1.68% |

The deviation by itself changed 17.85% of integer
prices on average across folds. Compared with the
fixed action averages it saved fewer executions
(3.57% versus 19.69%). Moving work away from
expensive calls may leave the solver unable to make
progress on requests that need just those calls.
Predicting *where a costly action will help* remains
open. No basis for changing search on dev.

One warm order per split on excluded training
groups. Timing covers deployment and grading alone.
The original policies matched the previous searches.
All price and grade audits passed. A preliminary
inspection could not save provenance until the
shell wrapper existed. It was repeated before
timing. See `d28aqpre.log`, `d28aqprecheck-inspect.json`,
`d28aq-results.json`, `d28aq.log`, `launch/d28aqgrid.py`
and `launch/d28aqentry.py`. 2026-12-29 Pacific.

## Before learning a limit on repeated work inside one operation

The [earlier limits](traced-open-search.md#learn-how-much-computation-to-give-a-candidate)
assigned a maximum cost to each named operation.
A call on a larger input may need more work.
The [size study](traced-learning-space-bounds.md)
changed which values could be expanded.
Can we learn how much **extra** execution to
allow inside a proposed operation, for this
request, with one parameter? Preserve prices.
A call that exceeds the allowance is a failed
proposal. This can change subsequent search.
The submitted program must pass ordinary
verification as before.

* Use verified 100k one-pass practice, with
  selective verification, PCG and 96 learned
  functions. Recover the compressed expressions,
  including their calls to new functions. For
  each task measure the maximum over calls and
  displayed rows of fuel beyond the expanded
  instruction count of that operation. Divide
  by the largest size of a visible input item
  or target on the task. Count a list root and
  all descendants, an integer as one. Use the
  upper 99th percentile across practice requests.
* In deployment allow the original instruction
  count plus that learned rate times the new
  request's scale, rounded up, up to the usual
  2,048 per call. Compare twice the rate,
  the 95th percentile, the absolute excess
  quantile at 99% without rescaling, fixed
  total limits 128, 256 and 512, the same code
  disabled and unmodified search. No limit on
  the full submission beyond normal grading.
  Check independent replay of practice and
  parity of the disabled path on search.
* Use training tune, 100k and 10k deployment,
  10% joins with delayed execution, three
  rotations of separate warm processes.
  Check paths against the original when
  disabled and independently regrade all
  submissions. Compare the ratios of medians
  for deployment including setup and grading.
  No practice savings assumed. Keep learning
  time separate in this screen.
* Expect at least 10% less CPU and elapsed
  at 100k, with at most 0.35 points lost
  overall at either budget and at most one
  point lost on 4+ at 100k. Take a passing
  rule to independent fits excluding the
  scored generators, favoring lower CPU then
  simplicity within 3% of the best. Compare
  to the best admissible fixed rule before
  crediting adaptation. Require covered cost
  including learning and independent checks
  on excluded training sources before dev.
  No locked test. Prefix `d28gf` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Scaling a call limit by the request misses expensive solutions

![Solves and time across execution budgets](../reports/learning-value-20261221/limiting-repeated-work.png)

**Keep the normal 2,048 steps per call.** On
training tune the learned rate lost 1.03
points and saved only 2.81% CPU at 100k. The
lower rate saved 12.92% CPU and 13.62%
elapsed but lost 2.41 points. Doubling the
rate and using a common excess retained the
score with little saving. No rule qualifies.

| Allowance on tune | Solved | 4+ | Wrong | CPU saved | Elapsed saved | 10k solves |
|---|---:|---:|---:|---:|---:|---:|
| Usual | 74.91% | 67.26% | 17.87% | — | — | 71.82% |
| New code disabled | 74.91% | 67.26% | 17.87% | 0.16% | 0.09% | 71.82% |
| Extra per visible node | 73.88% | 65.49% | 18.21% | 2.81% | 4.52% | 70.79% |
| Twice that rate | 74.91% | 67.26% | 17.87% | 0.00% | 1.52% | 71.82% |
| Lower rate | 72.51% | 62.83% | 18.21% | 12.92% | 13.62% | 69.76% |
| Common excess | 74.91% | 67.26% | 17.87% | 1.65% | 1.39% | 71.82% |
| Fixed 512 | 68.38% | 55.75% | 19.93% | 22.48% | 17.62% | 64.60% |
| Fixed 256 | 60.14% | 46.90% | 21.65% | 24.86% | 22.32% | 57.39% |
| Fixed 128 | 54.30% | 38.94% | 24.74% | 32.15% | 28.22% | 51.55% |

* Measured excess at the upper 99th percentile
  as 914 steps per visible node and 1,235
  without scaling. The lower rate was about
  200 steps per node. Even on scalar requests
  the 95th percentile reached 850 extra steps
  in practice. In 15.70% of practice solutions
  at least one call needed over 512 total steps.
  Native and reference charges agreed on 100%
  of measured calls and replay also checked the
  complete recoded programs.
* At 100k the fixed 512 rule increased attempts
  by 42.24%. It saved 12.74% of search CPU,
  less than the saving including grading. The
  lower learned rate increased attempts by
  14.32% and saved 12.68% search CPU. Reported
  times are ratios of deployment medians.
  Reconstructing the training paths cost
  0.18 CPU seconds and measuring and checking
  them another 4.39, omitted from the screen.
  With the change disabled, all untimed fields
  matched. Independent grades agreed throughout.
* Registration `40f21692`. The first private build
  omitted a header after saving the training
  measurements. Added it before any timing.
  See `d28gf-learn.json`, `d28gf-results.json`,
  `d28gfgrid.log`, `launch/d28gflearn.py`,
  `launch/d28gffix.py`, `launch/d28gfgrid.py`
  and `launch/d28gfentry.py`. 2026-12-29 Pacific.
