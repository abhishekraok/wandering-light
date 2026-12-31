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
