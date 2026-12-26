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
