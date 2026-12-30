# Can a learned property delay a whole family of calls?

## Before charging now and executing only on demand

One observation from successful searches might be
worth more than one prediction at a time. An
operation has two queues of eligible arguments
at a given price. If it produces only lists and
we need a number, **none of their combinations
can finish the search now**. Represent that whole
product by a single promise. Charge its size in
the usual place. Expand it in order only if
the price reaches a possible consumer of lists.
The backward phase cannot use a list as the
missing argument of a scalar sum either.

An [earlier delay](traced-learning-completion-costs.md)
also moved the attempt charge, replacing cheap
attempts with expensive ones. [Another](traced-open-search.md#can-demonstrated-invariants-safely-defer-work)
still allocated each proposal. [Delaying
later examples](traced-refining-examples.md)
already pays. Try postponing even the first.
The intended comparison changes representation
and scheduling alone.

* Recover possible result types from calls in
  verified `d28ax0` practice programs, including
  which type the caller accepts. Attribute a
  learned function the result kind of its root.
  Separately execute each operation on small
  synthetic operands, including lists of lists.
  Delay on agreement among successes. Try the
  union of the evidence, the synthetic trials
  alone and the trace alone. Leave unknown and
  ambiguous kinds alone. This is empirical.
  Check against every actual proposed result
  in a separate diagnostic before trusting a
  timing. Check actual decision changes too.
* Keep ordinary prices, attempts, ties, input
  order and calls that can serve an inverse.
  When an integer pair is requested both
  kinds may be needed. Compare charging and
  remembering a group with remembering each
  proposal separately. Include an unchanged
  build and the public solver. Disable extra
  instrumentation for timings. Freeze any
  exceptions before measuring. No filtering
  based on the grades.
* On training tune use the ordinary one-pass
  PCG model and 100k attempts. Inspect what
  fraction of attempts can go in a group, how
  many never run, VM executions, proposed
  outputs, attempt counts, decisions, grades,
  solver CPU, whole deployment CPU and elapsed.
  Rotate orders. Prefer the combined evidence.
  Charge the marginal cost of learning separately.
  No dev or locked test. If at least 10% of
  attempts never run with no decision changes
  and at least 5% median solver CPU saved against
  both unmodified controls, try a version with
  checked result types, including practice and
  the full cost. Otherwise inspect how often
  the deferred work came due. Evidence prefix
  `d28iv` under `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## Charging for proposals before executing them saves work

![Postponing groups of calls](../reports/learning-value-20261221/waiting-to-expand-a-group.png)

**The delay worked. Grouping added little.**
With both kinds of evidence, 15.59% of attempts
waited. Only 19.70% of those came due. The rest
never ran. Grouping removed 88.60% of the pending
entries for those calls, yet saved little over
individual delays. Every schedule gave the same
programs and 74.91% solved on training tune.
The 5% solver CPU target missed against the
unchanged copy at 4.91%.

| Type evidence and schedule | Never ran | VM executions saved | Solver CPU saved | Deployment CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Verified practice | 13.14% | 4.35% | 7.08% | 4.53% | 2.37% |
| Synthetic calls | 12.51% | 4.24% | 3.83% | 2.21% | 1.31% |
| Both, individual | 12.52% | 4.25% | 5.09% | 3.39% | 2.79% |
| Both, grouped | 12.52% | 4.25% | 5.61% | 3.03% | 2.08% |

* Savings against the public solver. The
  changed build with the delay off used
  1.11% more solver CPU. Median fresh
  timings with cached builds. The deployment
  includes grading. Charged once, marginal
  estimation on loaded examples including
  a cold probe in the learner left grouped
  deployment with 1.86% less CPU and 9.44%
  more elapsed. No training charge here.
  Used the monotonic wrapper for elapsed.
  The system time utility reported implausible
  wall times on some cells.
* **The inference can be wrong.** On the
  ordinary calls before changing the schedule,
  types from practice alone disagreed on
  0.017% of checked results. They changed
  the attempts or join attempts on 0.34%
  of problems. The combined evidence
  disagreed on 0.004%, from reading a fourth
  or fifth item. The probe panel included
  nested lists too short to expose those
  cases. Combined evidence preserved every
  decision and attempt count on this run.
  Independent regrading passed. No general
  soundness claim. Keep the ordinary schedule.
* Registration `2c4be075`. See `d28iv-frozen.json`,
  `d28iv-diag.json`, `d28iv-results.json`,
  `launch/d28ivtypes.py`, `launch/d28ivdefer.hpp`,
  `launch/d28ivcreate.py`, `launch/d28ivprime.py`,
  `launch/d28iventry.py`, `launch/d28ivcell.sh`
  and `launch/d28ivgrid.py`. 2026-12-29 Pacific.

## Before learning what to delay before practice

[Following each memoized call](traced-preserving-distinctions.md#a-conflict-delays-many-attempts-and-few-executions)
suggests that in a learner's first search
much more work is unnecessary. Could the
solver teach itself when to delay a whole
group of operations without solving any
tasks first?

* Use the same individual and grouped delay
  builds. Infer result kinds from a short
  synthetic panel only, once per process
  before forking. Include longer nested
  lists and mixed values, given the earlier
  type errors. No learned program, earlier
  requests or names in the prediction.
  Check successes on a second input panel
  and against actual calls without scheduling.
  Log all disagreements and keep unknowns
  eager. No general safety claim.
* Use the ordinary verified practice job
  on non-tune training at 100k, with
  selective verification. Measure avoided
  attempts, residual VM executions, grades,
  program, action and attempt identity.
  Refit prices, check the library and compare
  the resulting training tune deployment.
* Compare to stock, an unmodified private
  build, and disabling the schedule in the
  experimental build. Charge learning the
  types in every timed practice process
  that uses them. Rotate repeated timings
  on warm builds in fresh processes. Expect
  grouped delay to save 5% on both median
  practice clocks compared to stock and
  the unmodified build, with unchanged
  submissions, grades, model and search
  attempts. If so, test reinvesting the
  savings on excluded sources before dev.
  If grouping fails but individual delay
  meets both thresholds, try that schedule.
  No dev or locked test here. Prefix
  `d28ks`. 2026-12-29 Pacific.

## Probing before practice makes the first search cheaper

![Cost of predicting result kinds before the first search](../reports/learning-value-20261221/probing-before-practice.png)

**Practice saved 12.39% CPU and 10.47% elapsed
with the same lessons.** The solver probes its
available operations on synthetic values once,
before seeing a problem. If the observed result
kind cannot finish the job directly, charge the
proposals now and execute them only when later
search first needs their results. This estimates
a property of operations without inspecting
their names or any example answers.

| Schedule | CPU saved | Elapsed saved | Tune solved after fitting |
|---|---:|---:|---:|
| Ordinary | 0.00% | 0.00% | 74.91% |
| Unmodified copy | 0.18% | 0.28% | 74.91% |
| Delay disabled | 0.04% | 0.15% | 74.91% |
| Individual delays | 10.65% | 8.66% | 74.91% |
| Grouped delays | 12.39% | 10.47% | 74.91% |

* Practice on non-tune training, 100k, selective
  verification. Median fresh process costs include
  probing and checking lessons, before fitting
  or deployment. Grouped saved 12.23% CPU and
  10.22% elapsed against the unchanged copy.
  Both schedules delayed 34.17% of proposals,
  leaving 29.82% unexecuted and saving 10.04%
  of VM executions after caching. Grouping
  avoids visiting each operand pair separately.
* The panel includes mixed and nested lists long
  enough to exercise the earlier failures. It
  predicted 95.10% of the vocabulary, with 100%
  agreement on checked successful calls on both a
  fresh panel and ordinary practice. Unknowns
  run normally. This finite check can miss other
  exceptions. Observed programs, actions, attempts,
  grades and decisions all matched. Refitting
  with PCG gave identical libraries and prices
  and identical deployment decisions. Independent
  regrading passed. No dev or locked test.
* Registration `dc0d3d6a`. See `d28ks-panel.json`,
  `d28ks-checks.json`, `d28ks-results.json`,
  `d28ks.log`, `launch/d28ksprobe.py`,
  `launch/d28ksgrid.py`, `launch/d28ksentry.py`,
  `launch/d28kscell.sh` and the delay builds above.
  2026-12-29 Pacific.

## Before reinvesting a faster first pass

Practice is the expensive place to be wrong
about how long to search. Can the learner
reduce the physical cost of each lesson
without changing what it learns? Try the
grouped schedule on the full job, including
the probe in each training process. Keep
selective verification, 100k practice, 96
learned functions and PCG. No change to
deployment. No reference to the original
answers when deciding what to delay.

* On each training exclusion compare ordinary
  and grouped practice, then fit each from
  its own solutions. Rotate the order across
  repeated timings. Check equal proposals,
  actions, grades, vocabulary and prices.
  Also check forecast errors on every
  observed call in ordinary practice in a
  separate audit. Exclude these audits and
  native compilation from the costs as before.
* Run ordinary deployment once per fitted
  model at 100k. Charge practice, fitting,
  deployment and grading. Increase only
  deployment for the new learner, trying
  112.5k, 125k, 137.5k, 150k, 175k, 200k,
  250k, 300k and doubling until both median
  clocks cover the original. Choose the
  largest consecutive limit fitting both
  clocks, without inspecting the new grades.
  Check also the limit fitting every repeat.
  Regrade and pair by generating program.
  The outcomes at some limits are known
  from earlier experiments on these sources.
* Expect at least 5% savings in practice on
  both clocks, reaching 125k in the full job
  and a gain of at least 0.25 points without
  a loss at 4+. Advance to the public option
  and a frozen dev comparison if the equal-cap
  job preserves the submissions and saves at
  least 3% on both clocks, practice has no
  observed type errors and reinvestment meets
  the solve target. Require a positive paired
  lower bound to claim the solve gain is clear.
  Budget stops when the clocks no longer fit,
  never based on solve results. No dev or
  locked test here. Prefix `d28kt`.
  2026-12-29 Pacific.

## Extra search gains less than a quarter point

![What a cheaper first search can buy](../reports/learning-value-20261221/spending-the-probe-savings.png)

**Keep the measured saving. The solve gain
missed the target.** The limit chosen by cost
gave +0.244 points [0.00, +0.53] against the
ordinary learner, below +0.25. It had only
0.008% median elapsed room. At 4+ it gained
0.56 points [+0.14, +1.14]. At the limit
fitting every repeat, the overall gain fell
to 0.15 points [−0.05, +0.38] and the 4+ gain
to 0.42 points [0.00, +0.97].

| Practice | Deployment | Solved | 4+ | Wrong | Total CPU | Total elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100k | 75.74% | 61.52% | 17.29% | base | base |
| Probed | 100k | 75.74% | 61.52% | 17.29% | −7.44% | −5.02% |
| Probed | 112.5k | 75.79% | 61.66% | 17.54% | −5.59% | −3.44% |
| Probed | 125k | 75.89% | 61.94% | 17.54% | −3.12% | −1.43% |
| Probed | 137.5k | 75.99% | 62.08% | 17.58% | −1.21% | −0.008% |
| Probed | 150k | 76.04% | 62.22% | 17.73% | +1.00% | +1.76% |

* Excluded training sources in turn. At 100k
  the same practice actions, answers, attempts,
  grades, library and prices cost 12.27% less
  CPU and 9.24% less elapsed during practice,
  including probes. No observed prediction
  errors in ordinary practice. At equal limits
  every deployment decision matched. The table
  charges practice, fitting, deployment and
  grading. Rotated, repeated timings with
  warm builds. Independent regrading passed.
* The interval is a paired 95% bootstrap by
  generating program. Previous experiments had
  already used some of these limits. Extra
  deployment time raised incorrect submissions
  too. The 150k row cleared the solve threshold
  but went over both budgets. Keep this version
  off dev. Test whether the same information
  can also save time on deployment.
* Registration `c6306deb`. See `d28kt-bills.json`
  for choices fixed by cost, `d28kt-results.json`,
  `d28kt.log`, `launch/d28ktgrid.py` and the
  practice scripts above. 2026-12-29 Pacific.

## Before using the first observations twice

A function invented after practice can inherit a
prediction from the operation that produces its
answer. Can the learner reuse what it already
paid to observe, even for new operations?

* Reuse the verified fits and charge the recorded
  practice and PCG costs above. Use the probed
  learner's table confirmed by the digest from
  each corresponding practice process. Look up
  the outermost operation of each new definition
  without testing any new calls. Carry unknowns
  through. Charge loading and transferring this
  information in each fresh deployment process.
* On the same exclusions run ordinary search and
  grouped delays at 100k and 150k. Compare to
  retaining only the base table at 150k. Check
  every predicted kind on observed successful
  calls in a separate ordinary 150k audit.
  Compare calls avoided, decisions, attempts
  and grades. Regrade independently. This is a
  timing and transfer question with known scores.
* At 150k expect the inherited schedule to save
  at least 3% of deployment CPU and elapsed
  versus ordinary search. Expect at least 1%
  on each beyond just retaining base predictions.
  Compare the whole job at 150k with ordinary
  practice and deployment at 100k. Report
  medians and each repeat. Require the whole
  job to fit both median clocks, the earlier
  0.25 point target without a loss at 4+,
  identical same-limit decisions and no observed
  type errors before a public dev test. Prefer
  the simpler base table if it also meets those
  requirements and inheritance misses its 1%
  target. No dev or locked test. Prefix
  `d28kv`. 2026-12-29 Pacific.

## Inheritance saves calls and misses the larger budget

![The cost of using a prediction twice](../reports/learning-value-20261221/inheriting-the-last-operation.png)

**Keep ordinary deployment.** At 100k,
probing once and reusing the result throughout
saved 8.94% CPU and 6.44% elapsed at 75.74%
solved. It still could not pay for 150k and
76.04%. Each repeat fit CPU and missed elapsed.

| Probes used at 150k | Deployment CPU | Deployment elapsed | VM executions | Whole CPU | Whole elapsed |
|---|---:|---:|---:|---:|---:|
| None | base | base | base | +8.21% | +6.66% |
| Practice only | 0.00% | 0.00% | 0.00% | +1.37% | +2.07% |
| Also for original operations | −3.01% | −1.96% | −2.78% | −0.06% | +1.23% |
| Also for invented functions | −3.95% | −2.93% | −4.21% | −0.51% | +0.82% |

* Deployment columns compare to 150k. Whole
  columns compare to ordinary practice plus
  100k deployment, including fitting and grading.
  Reused and charged the preceding practice
  timings. Timed fresh deployments, including
  reading and transferring predictions. The
  practice-only comparison charges ordinary
  deployment on the identical model. Unmodified
  clocks varied between repeats. At 150k with
  inheritance CPU changed by −0.38%, −0.51%
  and −0.05% and elapsed by +0.52%, +0.82%
  and +1.29%. The additional deployment saving
  over just the original predictions was 0.970%
  CPU and 0.985% elapsed.
* Depending on the training exclusion, 97.92%
  to 100% of new functions inherited a prediction.
  No observed mismatch among checked results in
  the ordinary 150k audit. Decisions, attempts
  and regraded answers agreed throughout at
  equal limits. The previously measured scores
  hold. This was a test of cost on those same
  exclusions. No dev or locked test.
* Registration `864370d1`. See `d28kv-bills.json`,
  `d28kv-results.json`, `d28kv.log`,
  `launch/d28kvgrid.py`, `launch/d28kvcell.sh`,
  `launch/d28kventry.py` and the original probes
  and fits above. 2026-12-29 Pacific.

## Before deferring work and verifying early answers together

Two general ways to avoid work during learning
may overlap. A probe predicts that a whole
family of calls cannot finish yet. A verifier
can establish that the results are no longer
needed. [Checking an early candidate](traced-when-to-stop-practice.md#more-search-after-verifying-early-answers)
saved practice time and changed the lessons.
Does delaying calls still help once the search
ends earlier? The combination has to improve the
final answers at the original cost.

* On the same training exclusions fix practice
  at 100k with selective verification. Fit the
  same library and prices by PCG. Compare
  ordinary practice, a single verified early
  check, and that check with grouped delays.
  Use the earlier measurements above for delays
  alone. Every group spanning the check runs
  individually. On a failed check resume the
  live search. Probe at the start of each
  combined run, with no access to examples.
* Require the combined schedule to reproduce
  all early decisions, feedback, final answers,
  charges in attempts, library and prices of
  the check alone. Audit the predicted types
  on the undelayed calls. Regrade independently.
  Measure repeated whole jobs with order
  rotated. Charge practice, fitting, search
  and grading. Exclude builds and audits.
* Compare all three at 100k deployment with
  the ordinary solver. The two new methods
  should deploy the same model, so share and
  charge the same deployment timings higher
  up. Try 125k, 150k, 175k, 200k, 225k,
  250k, 300k then double until both median
  costs exceed the original budget for the
  combination. Freeze the largest consecutive
  affordable limit using only costs. Report
  both medians and the choice fitting every
  repeat. Pair outcomes by generating program.
* Expect combined training to save at least
  5% on each clock beyond checking alone
  and fund at least 175k deployment. Advance
  the combination only if it buys a higher
  limit than the check alone across all repeats
  and gains at least 0.50 points overall at that
  limit with positive paired lower bound and
  no loss at 4+ against the original. Report
  wrong answers and what the check buys on
  its own. Prior work used these same sources,
  including some nearby limits. This is a test
  of cost and complementarity. No dev or locked
  test. Prefix `d28lc`. 2026-12-29 Pacific.

## Early verification and delayed execution save different work

![Complementary savings during practice](../reports/learning-value-20261221/verifying-before-delayed-work.png)

**Combining the methods saved 23.74% CPU
and 17.40% elapsed in training.** At fixed
total cost the solve gain against the original
was 0.58 points [0.00, +1.20]. Its lower
bound was exactly zero. Keep this version
off dev. At 4+ it gained 1.26 points
[+0.14, +2.51]. Wrong answers also rose
0.73 points [+0.10, +1.38].

| Practice | Deploy | Solved | 4+ | Wrong | Total CPU | Total elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100k | 75.74% | 61.52% | 17.29% | base | base |
| Check | 100k | 75.50% | 61.10% | 17.44% | −8.15% | −7.16% |
| Both | 100k | 75.50% | 61.10% | 17.44% | −14.92% | −11.51% |
| Check | 125k | 75.74% | 61.66% | 17.73% | −4.11% | −3.42% |
| Both | 175k | 76.33% | 62.78% | 18.02% | −3.17% | −1.48% |
| Both | 200k | 76.42% | 62.92% | 18.07% | +0.86% | +1.99% |

* The check alone bought 125k. Adding delayed
  execution bought 175k, gaining 0.58 points
  [+0.29, +0.93] over checking alone with no
  displaced correct answers. At 175k total CPU
  savings ranged from 2.28% to 3.86%, elapsed
  from 0.12% to 2.26%. Both median and strict
  limits were the same. The 200k result is
  outside the budget. No adjustment for earlier
  use of the same training sources.
* Including probes, delays saved 13.46%
  CPU and 8.30% elapsed during training beyond
  verifying early. They avoided 10.69% of the
  remaining VM executions. Both methods solved
  70.04% during practice against 69.80% for
  ordinary practice. Their early proposals,
  labels, final programs, charged attempts,
  learned functions and prices matched. No
  observed type error on checked calls.
* Timed at 100k separately. Charged the same
  fresh deployment to the identical models
  above 100k. Regraded independently. Intervals
  are paired by generating program. Registration
  `351c0883`. See `d28lc-bills.json`,
  `d28lc-results.json`, `d28lc.log`,
  `launch/d28lcgrid.py`, `launch/d28lcpractice.py`,
  `launch/d28lccreate.py`, `launch/d28lcdefer.hpp`,
  `launch/d28lcentry.py`, `launch/d28lccell.sh`,
  `launch/nativez.py` and `launch/d28ksprobe.py`.
  2026-12-29 Pacific.

## Before predicting a narrower set of possible answers

The solver learned that some operations
produce lists and others integers. Could
it also learn that a call only produces
nonnegative integers, or always a short
list? If a whole family of calls looks
unable to produce the target, [delay
evaluation](#probing-before-practice-makes-the-first-search-cheaper)
until its results are needed as inputs.
Unlike [filtering by output](traced-open-search.md#invariants-and-shortest-first-control),
leave every call available to later
computations. A backward question can
still need the results, even when the
forward search never uses them.

* Use the same synthetic examples and
  minimum support as the result kind probes.
  Restrict only operations with a predicted
  result kind. Record the union of observed
  bins. For integers first distinguish
  negatives, zero, one and larger positives.
  For lists distinguish empty, flat and nested.
  Also try splitting integers by parity and
  lists by lengths through four with an
  overflow bin. An unseen bin in any
  target element rules out finishing by
  this operation under the estimate. These
  are conjectures. Test them on the second
  synthetic panel and every actual evaluated
  result, including those used in answers.
* Instrument ordinary combined 100k
  practice, including the existing type delays
  and verified exits. No actual change to
  decisions. For each proposed operation at
  a particular cost, count the first screens
  excluded from finishing by these predictions
  on top of current type delays. Debit the
  entire group when its result kind comes
  due in forward search. Also debit a group
  if backward search visits that cost and
  kind for a known operand, or any missing
  operand query after a lookup miss has
  compatible bins. Include early checks.
  Measure the extra share of proposals, VM
  executions and fuel initially flagged and
  remaining after each debit. Charge fuel
  only on actual cache misses. Count only
  the first execution at a screen as a
  potential saving. Reuse can move a miss
  to another call, so this is an opportunity
  measure.
* Confirm identical work, programs,
  decisions and grades. Expect at least
  5% of all VM executions still available
  to defer after both debits. Try live
  scheduling only on meeting that floor
  with no incompatible winners, less than
  0.01% disagreement among checked results
  and full agreement on ordinary decisions.
  Prefer the coarser rule if both qualify.
  No timing, tune, dev or locked test.
  Prefix `d28nb`. 2026-12-30 Pacific.

## Output ranges exclude valid answers and leave little work to avoid

![Possible savings shrink with later demand and the rules reject verified answers](../reports/learning-value-20261221/when-the-output-rule-breaks.png)

**Keep type delays alone.** The synthetic
panel never saw addition or subtraction
return one. Both did in verified solutions.
More broadly, the first rule disagreed on
0.81% of successful practice calls with
a prediction but excluded the final step
of 5.49% of all verified solutions.

| Bins and work | Initially | After forward | After known operand | After missing operand |
|---|---:|---:|---:|---:|
| Coarse proposals | 11.34% | 9.89% | 8.36% | 4.56% |
| Coarse executions | 6.05% | 4.65% | 3.84% | 2.78% |
| Coarse fuel | 4.28% | 3.21% | 2.49% | 1.42% |
| Fine proposals | 18.85% | 16.41% | 12.51% | 5.47% |
| Fine executions | 9.10% | 6.87% | 5.20% | 3.21% |
| Fine fuel | 7.39% | 5.57% | 3.31% | 1.81% |

* Denominators are all attempts, VM
  executions and VM fuel respectively.
  Count only the first call at screening.
  After an unsuccessful lookup, any compatible
  backward query debits every cost of that
  operation. This conservatively estimates
  which groups stay unused. Caching can
  move work to later calls.
* On fresh synthetic probes the disagreement
  rates were 0.14% and 1.45%. The checks
  covered 96.07% of successful practice calls.
  With parity and length the disagreement
  reached 2.95% there and 12.93% of verified
  solutions ended with a contradiction.
  Among all submitted programs ending with
  a predicted operation the corresponding
  rates were 7.05% coarse and 15.71% fine.
* Reproduced all work, answers, decisions
  and grades at 100k practice. Recomputed
  both final flags independently from the
  displayed outputs. Neither rule meets
  the 5% opportunity or reliability criteria.
  No scheduling change, time claim or
  evaluation. Registered in `815d58b0`.
  See `checkpoints/learning-value-20261221/`
  for `d28nb-results.json`, `d28nb.log`,
  `d28nb-practice-panel.json`,
  `d28nb-practice.rows.jsonl`,
  `launch/d28nbgrid.py`, `launch/d28nbcreate.py`,
  `launch/d28nbprobe.py`, `launch/d28nbwatch.hpp`,
  `launch/d28nbentry.py`, `launch/d28nbcell.sh`
  and `launch/plot-when-the-output-rule-breaks.py`.
  2026-12-30 Pacific.
