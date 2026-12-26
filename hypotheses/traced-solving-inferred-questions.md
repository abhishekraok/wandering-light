# Can a solver improve by asking itself a simpler question?

## Before solving inferred goals, 2026-12-25 Pacific

An [early subgoal](traced-synthesizing-inverses.md#can-the-solver-act-on-its-subgoals-earlier)
could match a computation in a chart. It could not change the program
distribution that grew the chart. If we know how to remove a possible
last step, we have a new programming problem with its own examples.
Give that problem to the **same trained solver**. A solution can cost
less to find under the new question, even when the final program is
identical. This reuses a learner rather than requiring an expert
decomposition or a learned interpreter.

Related ideas include [execution decomposition](https://arxiv.org/abs/2307.13883),
[bidirectional program search](https://arxiv.org/abs/2110.11536)
and [choosing subproblems that a particular solver can solve](https://arxiv.org/abs/2608.03461).
Here the learner constructs possible subgoals from observed inverse
behaviors. Test the value of reconditioning on the subgoal separately
from spending more work on a new search tree.

* Begin with the corrected student and its learned inverses at
  10k and 50k on tune. On an ordinary miss only, form new goal
  columns by applying a learned inverse to the target and, when
  needed, a cheap known argument. Use task inputs and zero-argument
  bank entries as the initial known arguments. Check types, require
  exact forward agreement on every shown pair, discard duplicates
  and the original problem. Rank by price of inverse, last step and
  known operand. Keep the original input stack. Combine by substituting
  a returned path at the inferred hole, including repeated arguments.
  Replay the **whole** expanded program on all shown examples before
  any submission. Use ordinary grading independently. Neither solver
  receives a grade, held-out pair or source metadata.
* Screen one, four or sixteen distinct subgoals under one additional
  budget of 25% or 100%. Charge probes, candidate calls and final
  replay as well as solver attempts. Include generation, re-encoding,
  startup and extra checks on the CPU and monotonic elapsed clocks.
  Compare with continuing the original search at a higher cap, using
  the original costs on the child goal, and shuffling the valid goals.
  Try a short unconditioned fallback before any learned ordering.
  For a cost survivor, compare an integrated version that holds back
  the same fraction of its original attempts. Keep the original
  price and learned menu on the direct portion.
* A separate learned ordering may follow if good solutions exist
  well below the front of the queue. Collect the same proposals on
  mining questions. Reward decompositions that lead to verified
  solutions under a small cap, and distinguish fitting shown examples
  from generalization. Compare predicting solution probability,
  imitating accepted decompositions and ordering by price alone.
  Estimate generalization on excluded source groups. Include all
  labeling costs in the training bill. Never train on tune or dev.
* Predict that redirecting search recovers more 4+ solutions than
  spending the same compute on the original goal. Require a point
  gain and positive 4+ at one cap, no loss above half a point at
  the other, or at least 10% less solver CPU at equal or better
  solve rate. A claim for reconditioning needs a gain over using
  unchanged costs. Reinvest savings on the cheaper side at 25%,
  50%, 100% more attempts, then 200% and double as needed to
  cover both clocks. Compare the first covering budgets. Check
  order repeats and positive 95% intervals paired by generating
  program on held-out training groups before any dev registration.
  Keep the locked test closed.

Private pilots under `checkpoints/learning-value-20261221/` in the
main checkout.

## Can we teach the same solver to work inside a loop?

Registered 2026-12-26 Pacific. Also try deriving **new
examples for a function**. If an input list and the
target always have equal length, aligning their elements
makes many examples for the body of a map. In this case
the recursive call changes what the inputs represent as
well as what the result should be. Use the same policy
and search again on the resulting problem.

A previous [top-level map test](root-map-search.md)
had too few applicable problems on a different corpus.
[Substituting familiar bodies](traced-reusing-operation-contexts.md)
does not infer a problem for the body. This variant
takes the map and filter deductions of
[Feser, Chaudhuri and Dillig](https://www.cs.utexas.edu/~swarat/pubs/pldi15.pdf)
as a starting point.

* First look for opportunity on excluded **training**
  sources. Use the [ungraded 25k learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search)
  and 100k deployment. Count tasks where this route
  could apply, when the original solver has no answer,
  and when its answer would need correcting. Report
  shares of all requests, including 4+ separately.
  Compute eligibility solely from the shown pairs.
* Require a list input and a list output throughout.
  Check whether the aligned elements determine the
  outputs consistently. Also allow an extra argument
  shared across a list, the position, or a second list
  zipped to the shorter length. For filters require
  that a deterministic keep/discard label on an
  element can explain all appearances of that element
  and the resulting list in order. Try filters with
  and without a shared argument. Exclude empty sets
  of inferred examples. Check the deductions with
  synthetic data. Include trivially consistent targets
  and report the union as an optimistic bound for the
  specified routes.
* Predict at least 1% of all requests are eligible
  misses. If so, test solving the inferred problems
  on tune with an extra allowance of 10% or 25% on
  misses only. Recheck whole programs before submission,
  pay for every additional call and compare to extending
  the original search. Require a point of improvement
  at covered cost with no 4+ loss before repeating on
  excluded sources. If the opportunity lies mainly in
  wrong answers, first check the same bound after
  requiring each inferred output to arise in a
  consistent, varying mapping. No access to the grade
  during solving, no dev or locked test. Evidence
  prefix `elem` in `checkpoints/learning-value-20261221/`.
