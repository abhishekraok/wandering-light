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
