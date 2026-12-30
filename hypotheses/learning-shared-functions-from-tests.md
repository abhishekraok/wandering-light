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
