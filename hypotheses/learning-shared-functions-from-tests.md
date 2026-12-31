# Can tests of ordinary code teach the functions inside it?

## Before implementing a test interface

The [repeated correction rule](learning-from-unreliable-callers.md#repeated-corrections-can-replace-the-initial-search)
can dispense with a graph of all possible
executions. Can it also dispense with knowing
how the caller works? Let an ordinary program
take a function for calling an unknown name
and return a Boolean. A lesson can run a loop,
choose a branch or stop early. There is no
need to know how to turn its code into a
search problem.

* Supply ordered candidate implementations for
  each name. A test observes only return values.
  All calls are deterministic on hashable inputs.
  Returning `NotImplemented` rejects this run
  of a test. Treat other exceptions as errors.
* Change one binding at every use. If a test
  does not call a name, changing just that name
  cannot affect the result. Try only replacements
  for names actually used in the unmodified run.
  Count the change in the number of passed tests
  for each replacement. A function that changes
  branches may read names absent from the first
  execution. Remember the union of dependencies
  over **all** trials, so a future change there
  reopens this test. Cache applications locally
  by function and arguments. Compare against
  rerunning all candidates from scratch, including
  unread names, on conditional tests.
* Choose only strict improvements, break ties
  by the menu, update simultaneously and stop
  on stability, repetition or eight passes.
  Return a callable implementation per name.
  A fixed point need not be correct. Check
  interference, cycles, refusals, boundaries,
  duplicate uses and changed dependencies.

## Before changing both language and tasks

* Use the Python [typed-list discovery streams](traced-where-to-spend-the-first-compute.md#before-changing-the-language).
  Use actual successful searches on the first
  stream with a 1,024 call allowance. Each test
  runs a sequence of opaque names and knows
  whether the final value is right. No names
  revealed to the learner, no intermediate
  targets. Keep the stable random renaming,
  full implementations and original ordering
  inside each menu. Also shuffle the candidate
  order. Hold out the same input roots across
  streams. Test on successful calls in the
  second stream with excluded roots, including
  one-call programs.
* Three teachers. Use the full successful
  programs and their original vectors, then
  the same programs with one randomly selected
  coordinate. To generate naturally unreliable
  tests also **search on one coordinate** using
  equal prices and the same allowance, but teach
  using a different desired coordinate. Use
  only starts with enough positions in that
  condition. The second coordinate can disagree
  with the successful program. Verify the original
  search fit and report the new disagreement rate.
  Compare lessons from just multi-call programs
  and all calls. Seeds 941280 through 941282.
* For the primary comparison provide candidate
  menus matching each name's input and output
  types. Remove all type hints in a separate
  case by offering the whole inventory at each
  name. Compare first pass with repeated
  revisions. Count unknown names as errors.
  Report call identities, whole programs and
  correctness when executing on different roots.
  Average within input before intervals paired
  by root. Mask answers until all assignments
  have been frozen.
* Seek at least 80% program identification
  with full typed multi-call lessons and
  at least ten points over the first pass.
  With unreliable callers aim for 70% and
  a five point gain. Check sensitivity to
  shuffling and whether types supply the gain.
  Count actual function calls including
  refusals. This is an identification test,
  with wiring inside the Boolean tests.
  No claim about solving from scratch.
  Prefix `d28tb`, 2026-12-30 Pacific.

## A reusable learner for opaque tests

[Run the example](../docs/GUIDE.md#learn-functions-from-noisy-python-tests).
The [implementation](../experiments/function_tests.py)
takes tests that can branch, loop or stop early.
It never reads their code. It uses the difference
in passes under a replacement. If a name is never
called in the original execution the difference
is zero. If it is called only by an alternative
it still needs to be tracked for a possible
later update.

[Tests](../tests/test_function_tests.py) compare
all passes to full replay on branching callers
with different desired outcomes. They also cover
a dependency read only during an alternative,
incompatible lessons, repeated calls, cycles,
memoization and a refusal. Lint and the tests
for both this and the existing choice learner
passed. Registration `9cd9379d`, 2026-12-30 Pacific.

## Opaque Python tests can teach the functions inside them

![Identifying functions through Boolean tests](../reports/learning-value-20261221/learning-functions-from-python-tests.png)

**Even with 53.78% of the multi-call programs
wrong on the new example, repeated changes
identified 73.38% of programs on other roots
and targets.** The first pass identified
45.28%. The gain was 28.11 points [25.53,
30.68]. The recovered implementations executed
correctly on 74.55%, and 89.25% of individual
calls had exactly the right function. The
learner gets a Boolean test using opaque names
and alternatives it can run.

* On clean multi-call lessons, identifying
  every function in a program improved from
  78.29% to 96.38% with full vectors and
  from 49.18% to 90.83% on single examples.
  The gains were 18.09 [15.44, 20.75] and
  41.66 [38.68, 44.63]. With simple lessons
  included the final results were 98.07%,
  92.76% and 76.04% on full, single and
  conflicting examples.
* **Knowing the interface mostly saves
  computation.** On full multi-call lessons,
  offering the complete menu for each name
  raised 5.19% after one pass to 96.14%.
  On conflicting lessons it reached 69.56%.
  Giving input and output types used 9.10%
  and 5.88% of the respective applications,
  including refusals. These costs are for
  inference alone. There is no speed claim.
* Shuffling the typed menus still recovered
  95.05% on full multi-call lessons and
  73.50% on conflicting ones. With typed
  menus 88.89% of the latter fits stabilized
  before the limit. The reported rates keep
  all fits. Unseen names accounted for 3.39%
  of evaluation calls with conflicting
  multi-call lessons and 1.39% with clean ones.
* A launch used the wrong source prefix and
  failed before fitting. Retried with the
  registered files. Verified search paths,
  disagreements and withheld roots separately.
  The teacher's wiring runs inside the tests.
  The learner never sees it directly. These
  are unary call chains. Branching and loops
  have no separate transfer result here.
  Paired 95% intervals by input root, averaging
  over draws first. Discovery streams only.
  Registration `9cd9379d`, code `a9e09948`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28tb-teacher.json`, `d28tb-frozen.json`,
`d28tb-results.json`, `d28tb.log`,
`d28tblearn.log`, `d28tbfit.log` and
`d28tbscore.log`. Under `launch/` see
`d28tbteach.py`, `d28tblearn.py`,
`d28tbfit.py` and `d28tbscore.py`.

## Before asking only passing tests that could veto a change

Can the positive and negative results do
different jobs? Only a failing test can
vote **for** a change. A passing test can
only subtract a vote. So the failures say
where trying changes might help. Use the
successes to check only promising candidates.

* Keep every ordered menu, caller, observation,
  update rule and stopping decision of the
  repeated Python learner. Get the changes
  from failing tests first. Ignore candidates
  without gains. For each name measure the
  losses for a candidate only until its
  maximum possible net gain no longer beats
  the incumbent. Keep ties in the original
  order. Use the previous dependency rule,
  including branches taken only by alternatives.
  Store alternative results for reuse on
  unchanged tests. Clear cached function
  outputs between passes.
* Compare removing just zero-gain proposals,
  stopping early on sufficient losses, and
  full replay. Check exact assignments at
  every step on branching examples, final
  assignments and convergence on the Python
  streams. Use the original menus on all
  draws. Check a shuffled order on the first
  draw. Measure applications including failed
  calls. Count the share of tests that escape
  a full scan.
* Seek 25% fewer applications on the clean
  and unreliable multi-call panels with types,
  and no increase over full checks with the
  entire menu. Reuse the same target and
  compare CPU and elapsed in fresh runs before
  deciding on a public change. No new truth
  or tuning data. Prefix `d28te`,
  2026-12-30 Pacific.

## Passing tests can veto changes without considering all proposals

![Savings from sparse checking of successful executions](../reports/learning-value-20261221/when-success-can-veto-a-change.png)

**The shortcut saved 41.93% of applications
on clean typed multi-call lessons, but only
16.15% on the unreliable ones.** That misses
the noisy target of 25%. It preserved every
assignment and stopping point. There is no
change in recovery and no speed claim.

* Ignoring replacements that solve no failure
  saved 41.76% on full vectors but only 7.61%
  on unreliable lessons. Stop checking once
  too many successes would be lost and the
  respective savings rise to 41.93% and
  16.15%. Single-position clean lessons saved
  38.45% with both rules.
* The method skipped at least one alternative
  on 94.84% and 85.68% of visits to passing
  tests on clean full vectors and different
  examples. With unreliable evidence the
  failures themselves cost much of the work.
  Without type hints the two rules saved 50.72% and
  20.77% vs the corresponding full checks.
  The shuffled order on the first draw also
  saved work without changing the answers.
* Checked the output of every pass against
  the existing procedure on conditional Python
  tests. Repeated on the discovery streams
  and compared the final assignments, convergence
  and number of updates. Measured applications
  including refusals. Keep the public code
  while checking simpler alternatives.
  Registration `2f2bff84`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28te-results.json`, `d28te-frozen.json`,
`d28te.log`, `d28tescore.log` and under
`launch/` see `d28tecore.py`, `d28telearn.py`
and `d28tescore.py`.

## Before sharing candidate results across tests and passes

The expensive part of noisy inference may be
the repeated tests of the same call with the
same arguments. A new assignment can reopen
a test without changing every call in it.
Many lessons can share those calls as well.

* Time separate fresh Python learners on the
  multi-call lessons with known signatures.
  Include the original public code, the method
  that stops checking when losses rule out
  improvement, and each with a single bounded
  cache for the fit. Cache by function and
  arguments, including refusals. Allow 8192
  entries and evict the least recently used.
  No clearing between passes, no sharing
  between fits. Do not cache the tests.
* Use both the full clean and unreliable
  panels, original order, seeds and roots.
  Rotate policies within draw and fold.
  Charge process launch, reading, inference
  and writing choices. Count actual executions.
  Compare every final result and number of
  passes against the original and check all
  work counts of the uncached controls.
  Measure both clocks for each panel by
  summing across each draw and then overall.
* Look for at least 25% reductions in both
  CPU and elapsed, plus 25% fewer applications
  on both panels. Prefer simple sharing if
  a combination saves less than another 10%
  of both clocks on either panel. Keep the
  public learner unchanged if the work units
  and times disagree. Discovery streams only,
  prefix `d28tf`, 2026-12-30 Pacific.

## Sharing candidate results pays off when lessons conflict

![Applications saved and both clocks on the same Python tests](../reports/learning-value-20261221/sharing-candidate-results.png)

**Keep the public learner simple.** Reusing a
call across tests helps most with unreliable
lessons, where tests change their answers and
get reconsidered. Checking failures first
helps most on clean lessons, where there are
few promising changes. Combining them saved
time on both panels but missed the 25% target
on clean lessons.

| Multi-call lessons | Shortcut | Applications saved | CPU saved | Elapsed saved |
|---|---|---:|---:|---:|
| Clean | Failures first | 41.93% | 16.08% | 16.01% |
| Clean | Shared cache | 4.71% | −14.78% | −14.84% |
| Clean | Both | 48.11% | 18.44% | 18.42% |
| Unreliable | Failures first | 16.15% | −6.52% | −6.41% |
| Unreliable | Shared cache | 80.43% | 24.50% | 24.46% |
| Unreliable | Both | 82.29% | 27.32% | 27.29% |

Every fit reproduced the original assignments,
stopping pass and convergence flag. The direction
of each timing change held on every draw. The
reference already reuses calls within a test.
Additional cache lookups cost more than they
save when calls are cheap and mostly distinct.
These measurements cover one fresh Python fit
per cell with known signatures, from launch
through writing the choices. They exclude
lesson collection and deployment. Registration
`167ea8a3`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28tf-results.json`, `d28tf-bills.json`,
`d28tf.log`, `d28tfscore.log` and under
`launch/` see `d28tfgrid.py`, `d28tfentry.py`
and `d28tfscore.py`.

## Before learning tests with loops and branches

A procedure that is hard to learn from
a Boolean decision might also be used in
a context that exposes its value. Can
sharing that code across roles teach a
learner to make the right decisions inside
new programs?

* Build a new synthetic test family from
  Python functions found by [search](../experiments/typed_prices.py)
  in the earlier numbers and text practice.
  Use the integer-valued chains and prefixes
  of `wxs-frozen.json`. Give a world its own
  random set of opaque names. Each name gets
  eight distinct candidates drawn without
  replacement and a hidden uniform choice.
  Names can share implementations. Keep
  varying candidates defined throughout the
  panels and merge exact duplicates on the
  training panel only.
* A program reads a sequence of arguments.
  On each, call one name and test the parity
  of the result. At the first match, return
  the value of a second name on that argument.
  If no match, return a third name applied to
  the last argument. Draw the three names
  without replacement. Randomize desired
  parity. Supervise only the final integer.
  Run with correct answers and with a 30%
  chance of replacing each answer by that
  of a different random program. Measure
  actual disagreement.
* Withhold entire combinations of names,
  including permutations of the same names.
  On these new programs score agreement
  with the original output and with the
  stopping position, counting fallthrough
  separately. Use fresh arguments and a
  second harder panel with a wider alphabet
  and longer sequences of arguments. Average
  within a world first. Use independent
  worlds and paired 95% intervals across
  them, seeds starting at 941310.
* Compare the [public learner](../experiments/function_tests.py)
  through eight passes with stopping after
  one. Compare to giving each name separate
  slots for decisions and return values,
  with identical menus, starts and tests.
  Track the work for the same limit on
  passes. Check every shared update against
  exhaustive recomputation from scratch
  with local caching. Also try refreshing
  tests only on changes to names the
  original execution read, to measure the
  risk of ignoring counterfactual branches.
* Primary is the noisy panel on familiar
  types of inputs. Seek a five-point gain
  over one pass and over separate names on
  outputs in both domains with positive
  lower bounds and a positive change in
  stopping position accuracy. Check sign
  on clean and harder panels. Seek at least
  25% fewer candidate applications vs
  exhaustive recomputation at parity.
  Count distinct applications within each
  test refresh, with precomputed deterministic
  outcomes. No wall time claim. These are
  new synthetic programs using old functions.
  No stack grades or held-out corpus in
  this experiment. Prefix `d28ua`,
  2026-12-30 Pacific.

## One implementation can teach two roles in a loop

![Learning conditional Python callers from noisy tests](../reports/learning-value-20261221/function-sharing-across-control-flow.png)

**When the same function controls a branch
and sometimes produces a final value, sharing
the implementation helped both roles.** On
unseen combinations of names and fresh
arguments the shared learner was right
**91.52%** of the time on numbers and
**91.08%** on text. The corresponding rates
with separate implementations were 60.33%
and 63.77%. That is a gain of 31.18 points
[28.84, 33.51] and 27.31 [25.01, 29.72].
Neither learner observed which branch to take.

* Supervision came from the last value only.
  Replacing labels with outputs from other
  programs introduced 27.65% disagreement on
  numbers and 27.31% on text. Stopping at the
  correct argument or falling through correctly
  improved by 24.44 points [22.73, 26.20]
  and 21.69 [19.85, 23.62]. After only one
  pass the shared learner had reached 52.36%
  and 54.75% output accuracy.
* Changing a function can make a test call
  another function it normally ignores.
  Refreshing only on changes to the original
  execution lost 1.15 points [0.51, 1.90]
  and 1.63 [0.75, 2.65]. The public learner
  tracked the alternatives too and matched
  exhaustive updates on every pass. It used
  68.22% and 66.13% of their candidate calls.
  Separate slots used 71.45% and 67.70%.
* With longer loops over a wider alphabet,
  shared choices still reached 90.67% and
  90.89%, vs 57.60% and 64.07% separately.
  With clean supervision and the original
  input distribution the shared choices
  gave 98.61% and 98.37% vs 83.99% and
  83.89%. Clean learning used 73.36% and
  73.75% of exhaustive calls.
* **Sharing is true by construction.**
  The new tests wrap Python functions from
  earlier search in synthetic control flow.
  Selection kept 99.21% and 98.44% of
  integer-valued candidates after requiring
  valid outputs throughout and distinct
  varying behavior on training arguments.
  Training and test arguments are disjoint.
  Re-executed the source chains, checked
  splits and labels and scored by independent
  evaluation. Paired 95% intervals across
  random worlds conditional on the function
  and argument pools. Calls count local
  cache misses on precomputed values.
  No timing or stack solve claim. Registered
  in `371fef63`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ua-sources.json`, `d28ua-frozen.json`,
`d28ua-results.json`, `d28ua.log`,
`d28ualearn.log` and `d28uascore.log`.
Under `launch/` see `d28uateach.py`,
`d28ualearn.py` and `d28uascore.py`.

## Before deciding whether two roles need different code

Can tests indicate when to specialize?
Sometimes the predicate comes from a fork
of the original function. Keep the same
candidate lists and the same hidden
implementation for computing actual values.
Independently for each name, sometimes
replace the predicate implementation with
a uniformly chosen other candidate. The
learner sees no change flags. Evaluate the
resulting control flow with the same tests
and procedure as [above](#one-implementation-can-teach-two-roles-in-a-loop).

* Use 25% probability of a fork, also
  checking 0%, 50% and 100%. Primary is
  twice the earlier training density with
  noisy answers. Include the original and
  quadruple densities as diagnostics.
  Build nested training sets without using
  a held-out combination of names. Keep
  the old probes and verify the 0% case at
  the old density. Reuse the same wrong
  programs to generate noisy labels.
* Optimize passed tests minus one per
  specialized name. At each update add the
  scores for each candidate across both
  roles. Compare the best shared choice to
  the sum of the two best independent
  scores, less the penalty. Keep a current
  optimum, then prefer sharing on ties.
  A test cannot read the same name in
  both roles, so the sums give exact local
  differences. Make simultaneous updates
  as before. Also try a penalty of two.
* Compare to always sharing, always
  separating and knowing which names were
  forked, without knowing their values.
  Include a random control with the same
  number of splits as the adaptive learner
  but random locations, frozen during
  training. Verify proposals against a
  separate calculation. Use the same
  limits and charge all training calls.
* Predict the adaptive policy beats both
  fixed policies by two points on program
  outputs at 25% forks. Require positive
  lower 95% bounds against each and the
  random allocation in both domains. Seek
  an improvement on stopping decisions
  vs full sharing, no more than 10% extra
  candidate calls vs separate learning,
  and at most two points lost when every
  name should be shared. Check the wider
  panel. Report errors at the extremes
  even if the mixture works. No time or
  stack solve claim. Prefix `d28ub`,
  2026-12-30 Pacific.

## A small penalty for specialization works when some functions change

![When to use separate implementations of one shared function](../reports/learning-value-20261221/when-to-specialize-a-shared-call.png)

**Maximize passing tests minus the number
of names with different implementations.**
A change away from sharing needs to gain
more than one test. At a 25% chance that
a name changed in the decision role, this
reached **94.95% on numbers and 94.47% on
text** on unseen programs. It used 88.05%
and 90.15% of the candidate calls of always
separating, with no information about which
names changed.

| At the primary training density | Numbers | Text |
|---|---:|---:|
| Gain vs sharing, points | +9.92 [8.76, 11.11] | +11.01 [9.82, 12.23] |
| Gain vs separating, points | +3.92 [2.71, 5.18] | +3.41 [2.31, 4.52] |
| Gain vs random splits, points | +8.39 [7.43, 9.35] | +8.97 [8.00, 9.95] |
| Gap to knowing where to split, points | −2.50 [−3.16, −1.87] | −2.25 [−2.89, −1.65] |
| Correct stopping position | 95.65% | 95.64% |
| Correct output on wider inputs | 94.54% | 94.23% |

* The learner correctly located 69.14%
  and 66.36% of actual changes. Precision
  was 98.25% and 99.17%. Some different
  implementations make the same parity
  decisions. The random control allows
  independent choices at as many locations
  as the adaptive rule split, but can still
  end up using the same function twice.
  The stricter penalty of two reached
  92.24% and 90.81%.
* On unchanged programs the rule reached
  99.29% and 99.11% vs 99.43% and 99.04%
  for sharing. With a 50% chance of change
  the adaptive choices reached 91.13% and
  91.17% vs 90.20% and 90.66% for separate
  choices. **When all names changed**, the
  penalty lost 8.16 points [6.85, 9.49]
  and 8.99 [7.50, 10.51] against separating.
* At half the primary density and a 25%
  chance of change, adaptive choices
  reached 80.15% and 77.89%. At twice
  the density, 99.77% and 99.52% left
  little scope over separating at 99.13%
  and 99.14%. Results depend on how much
  evidence is available for each role.
* Checked local proposals against exhaustive
  pair comparisons and recomputed scores
  from scratch on a separate replay of the
  first world per domain. Verified nesting,
  outputs, splits and parity with the earlier
  unchanged programs at the original density.
  The 95% intervals resample worlds. The
  conditional tests and changes of meaning
  are synthetic. There is no new solver
  or clock comparison. Registered in
  `63fa09e5`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ub-sources.json`, `d28ub-frozen.json`,
`d28ub-results.json`, `d28ub.log`,
`d28ublearn.log` and `d28ubscore.log`.
Under `launch/` see `d28ubteach.py`,
`d28ublearn.py` and `d28ubscore.py`.

## Before learning changes of meaning in actual search programs

Does the same penalty transfer from Python
conditionals to [anonymous stack programs](learning-from-unreliable-callers.md#repeated-corrections-can-replace-the-initial-search)?
Model a language update by reassigning a
subset of names in the second period. The
underlying submitted programs, imperfect
outcomes and desired examples come from
actual search. The language change is
simulated.

* Use the same masked programs, examples
  and training exclusions. Hold out a
  random 25% of the training sources in
  each complement as the later period.
  Also try 10%. Use the same partition
  across methods, nested by seed. Within
  each argument signature, rotate the
  labels of a randomly ordered 25% of
  primitives. Round up and skip singleton
  rotations. Repeat with 0% and 100%.
  No learner has the permutation.
* Test each possible change to a name at
  all its occurrences within a program.
  Use one charge per differing assignment
  as in [the Python comparison](#a-small-penalty-for-specialization-works-when-some-functions-change).
  A program uses just one language version.
  Separately force sharing or independence.
  Also give an independent fit the earlier
  choices as a starting point, keeping
  them when no better evidence arrives.
  Compare with knowing which names moved
  and with a random subset of the same size
  as the adaptive splits. Same limit of
  eight passes per fit, charge both stages
  when warm starting.
* Primary is recovery of **every** call
  in a program from an excluded source,
  using the later language, 25% allocation
  and 25% rotation. Keep unobserved names
  wrong if absent from both periods. For
  the independent fit initialize unseen
  later names with the first legal choice
  when the signature was observed earlier.
  Check the unchanged and changed subsets,
  individual calls, earlier period and
  total work. Verify the no-change shared
  case against the earlier fits. Average
  across draws before pairing by source.
* Seek at least a point and positive lower
  95% bounds over sharing, separate fits
  and random split locations. Require a
  positive point change against the warm
  start and no more than 10% more calls,
  and at most a point lost under no change
  vs sharing, to try a synthesis transfer.
  No tuning on dev or test. Prefix
  `d28uc`, 2026-12-30 Pacific.

## Starting from the earlier language beats charging per split

![Learning from earlier choices on changed names](../reports/learning-value-20261221/learning-functions-after-a-language-change.png)

**Start from the previous implementations.**
Revising them using just the later evidence
recovered every operation in **90.32%** of
excluded programs. The adaptive split rule
reached 89.52%, down 0.80 points [0.17, 1.44]
despite 8.76% more candidate applications.
This misses the requirement for a synthesis
comparison. The outcome measures identifying
what earlier search programs did.

* The simulated 25% change affected 30.78%
  of observed names after rounding within
  argument signature. Programs containing
  a change accounted for 43.81% of the
  evaluation. Specialization recovered
  81.69% of these programs vs 84.32%
  from the earlier choices. On unchanged
  programs it reached 95.63% vs 95.00%.
  Its detected changes were 98.99% correct,
  but it identified only 24.69% of changed
  names. It recovered 95.55% of individual
  calls vs 95.90%.
* Sharing without exceptions reached 75.34%.
  Learning independently gave 78.37%.
  Allowing random exceptions gave 77.41%.
  Knowing where to allow exceptions gave
  91.16%. The joint rule had a clear lead
  over both fixed policies. It also recovered
  94.58% on the earlier version vs 93.75%
  for learning the earlier version alone.
* With only 10% of eligible sources in the
  later period, specialization reached 76.72%
  vs 78.67% from the earlier choices. Without
  a change and with a 25% later allocation,
  shared choices gave 95.37%, specialization
  94.94% and starting from earlier choices
  94.17%. With all names reassigned, separate
  learning won at 78.37% vs 75.51% from
  earlier choices and 71.00% for specialization.
* Verified the split, masked data and estimates
  after freezing, including the choices and
  work of ordinary shared fitting without any
  language change. The first audit expected
  every source to yield a program. Corrected
  the coverage check to use only sources with
  submissions and separately verified exclusion
  of all held-out sources. No fits changed.
  Paired 95% intervals by training source,
  averaging observation draws first. No dev,
  test or speed claim. Registered in
  `c7df131a`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28uc-periods.json`, `d28uc-frozen.json`,
`d28uc-results.json`, `d28uc.log`,
`d28uclearn.log`, `d28ucscore.log`
and `d28ucfix.log`. Under `launch/` see
`d28ucteach.py`, `d28uclearn.py`,
`d28ucscore.py` and `d28ucfix.py`.

## Before giving new evidence priority over reuse

In the [language change](#starting-from-the-earlier-language-beats-charging-per-split)
the split penalty missed many actual changes.
The smallest possible improvement in test
accuracy may deserve priority. Can we apply
a single rule to both this situation and
[Python control flow](#a-small-penalty-for-specialization-works-when-some-functions-change)?

* Prefer fewer distinct implementations only
  among equal scores, keeping the current
  choice when it is already optimal on both
  criteria. With integer scores this is the
  previous update with a half-test cost.
  Verify against direct lexicographic
  maximization. Do not search over weights.
* Repeat the registered stack and Python
  comparisons with the same test data and
  starts. Focus on the same mixed primary
  settings with about a quarter changed,
  also checking scarce evidence, unchanged
  and full change. Reuse the archived
  comparisons. Check whole-program recovery
  against the warm start and the original
  penalty on stack, and output accuracy vs
  the original penalty and separate learning
  for the Python domains.
* Look for a positive lower paired 95% bound
  vs charging one test on stack without
  dropping more than half a point vs the
  warm start. Require gains vs both fixed
  policies in each mixed setting and at
  most a one-point drop vs the original
  penalty on either Python domain to
  recommend the common rule. Report work
  in candidate calls. A deployment test
  on stack would require a positive change
  vs warm start and at most 10% extra work
  too. No dev or test. Prefix `d28ue`,
  2026-12-30 Pacific.

## Reuse breaks ties across domains

![Using shared code to break ties in three settings](../reports/learning-value-20261221/sharing-as-a-tie-breaker.png)

**First maximize passed tests. Among equal
scores, prefer to share.** This simpler rule
worked across the mixed settings. It increased
whole-program recovery from 89.52% to
**90.75%** after a simulated change to the
stack language, up 1.23 points [0.67, 1.81]
vs charging one test for a split. Python
output accuracy rose from 94.95% to 95.86%
on numbers and 94.47% to 95.94% on text.

* On stack this gained 0.43 points [0.09,
  0.78] over starting from the previous
  implementations. **It cost 11.04% more
  applications**, outside the 10% allowance.
  Skip synthesis at this cost. With only
  10% of eligible sources in the later
  period it gained 0.22 [−0.24, 0.70] at
  4.36% extra work.
* On Python, gains over charging a test
  were 0.92 points [0.20, 1.59] and 1.47
  [0.86, 2.10]. Against learning independent
  functions, gains were 4.84 [3.82, 5.91]
  and 4.88 [4.00, 5.75] using 93.98% and
  97.07% of the applications. With half
  as much evidence this fell to 82.45%
  and 81.76% correct and took more work
  than learning separately.
* With no change, full sharing still led,
  most clearly with scarce data. At 10%
  later allocation in the unchanged stack
  language the new rule got 89.86% vs
  95.37% for full sharing. With all meanings
  changed in the primary settings, breaking
  ties gave 78.09% vs 78.37% for learning
  separately on stack, 90.57% vs 90.28% on
  numbers and 90.64% vs 91.14% on text.
* Verified the tie rule directly against
  ordering first by passes then by sharing.
  Regraded the earlier frozen controls.
  Paired 95% intervals by generating source
  for stack and by world for Python. These
  follow-ups reuse the same training sources
  and synthetic changes. No dev, locked test
  or clock comparison. Registered in
  `251493a9`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ue-frozen.json`, `d28ue-results.json`,
`d28ue.log` and `d28uescore.log`. Under
`launch/` see `d28uefit.py` and
`d28uescore.py`.

## Before using simple tests to initialize an update

Some callers depend on a single unknown
name. Testing its alternatives gives a
score table that can never go stale,
regardless of what happens to other names.
Can we use those scores to initialize
everything else for free?

* Repeat the [stack comparison](#reuse-breaks-ties-across-domains)
  with the same programs, masks, periods
  and candidate work accounting. Begin
  with only the tests of one distinct
  name, use the same update rule, then
  add the other tests with the same limit
  of eight passes. Reuse the single-name
  scores on all passes. Charge every
  operation, including initialization.
* Apply this schedule to both the joint
  tie rule and the earlier-then-later
  learner. In the latter, do the same
  initialization within each period,
  starting the later one at the final
  earlier choices. Include shared and
  separate learners with this schedule.
  Compare to ordinary simultaneous starts,
  verifying correspondence when the early
  update is suppressed.
* Seek 10% fewer applications vs the old
  tie rule and at most half a point lost
  on the primary mixed setting. For a
  deployment test require a gain vs both
  ways of starting from earlier choices,
  positive lower 95% bound against the
  stronger one and at most 10% more
  applications than the cheaper one.
  Report no-change and full-change
  controls plus scarce evidence. Exact
  recovery by program. Training only.
  Prefix `d28uf`, 2026-12-30 Pacific.

## Starting from simple tests saves work and loses some programs

![Candidate calls and whole programs identified with two different starting orders](../reports/learning-value-20261221/starting-from-simple-tests.png)

**The simple initialization missed the
primary target.** Tests involving only one
name represented 18.20% of the lessons.
Starting with them saved 28.32% of the
candidate applications of the tie rule but
dropped whole-program recovery from 90.75%
to 89.82%, down 0.93 points [0.55, 1.34].

* The same schedule with the previous
  language as the starting point reached
  90.06% vs 90.32% with ordinary timing
  of the updates, saving 23.84% of the
  applications. Comparing both methods
  with simple tests first, the joint rule
  used 4.51% more work and scored 0.24
  points lower [−0.64, 0.15].
* When only 10% of eligible sources came
  later, the tie rule gained 1.17 points
  [0.82, 1.54] from starting simple. This
  reached 80.07%, up 1.12 [0.70, 1.54]
  over the similarly initialized earlier
  choices. This was secondary.
* With the primary allocation and no change,
  learning one shared mapping from simple
  examples first reached 95.50% vs 94.23%
  for the joint rule. With a full change,
  separate learning reached 77.74% vs 77.13%
  jointly. No new synthesis run.
* Reused the single-name evidence throughout.
  With the preliminary update disabled, both
  learners reproduced the earlier assignment
  histories and all work. The checkout had
  concurrent edits to the Python test learner.
  This experiment used the separate native
  stack evaluator. Paired 95% intervals by
  excluded source. No time, dev or test claim.
  Registered in `b0598300`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28uf-frozen.json`, `d28uf-results.json`,
`d28uf.log`, `d28ufscore.log`, and under
`launch/`, `d28uflearn.py` and `d28ufscore.py`.

## Before verifying public paired inference

The [tie rule](#reuse-breaks-ties-across-domains)
only needs integer scores. Charging half
a test per split implements it for two
roles. Offer disjoint pairs of names in
the public Python learner. A caller may
use both members of a pair. For such
checks try their joint substitutions,
including branches reached only by
replacements. When no caller reads both
roles, use the sum of individual scores.

* Test interactions against exhaustive
  local optimization including overlapping
  reads, mixed paired and unpaired names,
  unequal menus and branches hidden from
  single substitutions. Check the default
  no-pair behavior with the existing tests.
* Refit the earlier Python programs for
  every observation density, probability of
  a change and domain. Require identical
  decisions, passes, application counts and
  stopping status at both the tie rule and
  the one-test penalty. Check the example
  in the guide. No new scores or timing
  comparisons. Prefix `d28ud`,
  2026-12-30 Pacific.

## Public paired inference reproduces every choice

![Accuracy by probability that a name changes meaning](../reports/learning-value-20261221/public-choice-of-shared-functions.png)

The [public Python learner](../experiments/function_tests.py)
matched **100%** of the reference final
implementations, work counts, pass counts
and stopping decisions. The replay used
every training density and change rate in
both Python domains, with the default
tie rule and a split cost of one. The
figure uses the earlier scores on new
callers. See the [example in the guide](../docs/GUIDE.md#learn-functions-from-noisy-python-tests).

* Supply disjoint pairs of names that
  might refer to the same function.
  If a test can use both, joint changes
  can matter even when no single change
  helps. Try joint substitutions for those
  tests and keep any difference from the
  sum of the single changes. This can
  require the product of the menu sizes.
* If no joint effects remain, the best
  shared option and the best separate
  choices suffice. The synthetic callers
  permit that shortcut. The overlapping
  case was checked separately against
  exhaustive local optimization with
  branching, different menu orders and
  unpaired functions. Existing unpaired
  tests and the example passed. No timing
  claim. Registration `254afd48`, code
  `6e5b881d`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ud-frozen.json`, `d28ud-results.json`,
`d28ud.log` and `launch/d28udpublic.py`.
