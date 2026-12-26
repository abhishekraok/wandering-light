# Can a learner make the functions it invents cheaper to run?

## Before optimizing the learned code, 2026-12-26 Pacific

Learning [when to use an invention](traced-inventing-small-functions.md#repeated-arguments-and-constants-account-for-most-of-the-gain)
changes which programs are found. There are two other
costs. The solver can call the function many times
**while searching**. The successful program can then be
run **after search**. Try a second search over how to
implement what the learner has already discovered.
A shorter expression need not be faster, so measure
execution on the same problems.

The [current generator](../experiments/traced_fragments/library.py)
keeps every argument live to the end of a call.
To double a value it copies the argument twice,
adds, and discards the saved argument. Keeping only
one copy would suffice. Following the idea of
[superoptimization](https://doi.org/10.1145/36204.36194),
search for implementations using a symbolic stack.
Treat the operations as opaque and preserve their
order and arguments. This is a much smaller question
than finding the fastest equivalent program.

* Use the frozen order-zero learner from [requests
  alone](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  It practised at 25k. Keep its functions, input
  types and prices. Compare stock code, **direct**
  (use the supplied arguments directly if they
  already form the entire prefix of reads in order),
  and **search** for how to supply the arguments.
  No task, grade or reference program enters this
  second search.
* In the second search the next operation can run
  when the right symbols appear on top of the stack.
  Otherwise the solver can copy, swap or discard.
  Minimize the number of movement instructions
  `dup`, `over`, `swap` and `drop` with fixed operation
  order. Cache schedules by operand positions and
  arities so unrelated functions can share them.
  Limit exploration to roughly 2k states per shape.
  Retain the original if no shorter verified result
  is found. Check operand identities and stack heights
  symbolically. Reproduce the old code before changing
  it. Record how much schedule search gets reused.
* On tune run fresh deployments at 100k and 1M,
  rotating the order. Keep lazy evaluation and 10%
  discovered joins. Include generating and writing
  the revised model. Expect at least 5% lower search
  CPU at one budget, with a smaller gain on the full
  job. Compare against the direct shortcut as well.
  Verify the returned actions, costs, work and grades
  against stock. A shorter program can relax the VM
  limits, so report any change in trajectories or
  answers. Independently regrade all submissions.
* Separately fix the original correct action paths
  and expand them under each compiler. Check outputs
  and measure total emitted tokens and fuel over the
  unseen grading examples of those **training** tasks.
  Report all correct answers and the subset using the
  library. Include the outer program's cost. No credit
  for improving a short function inside a program that
  computes the wrong answer. Fuel measures VM steps,
  not elapsed time.
* Repeat paired timings in rotated order if search
  CPU and job CPU both fall by 5% at one budget
  with nonincreasing elapsed, or if complete program
  fuel falls by 5% at either budget with the same
  answers. In the latter case also time the returned
  programs, one policy per fresh process. Use the
  median of three timings. Require the saving to
  persist before moving to source-disjoint training
  folds. A shorter library alone is insufficient.
  No dev or locked test. Prefix `wire` in
  `checkpoints/learning-value-20261221/`.

## Can practice teach a cheaper way to run whole solutions?

Registered 2026-12-26 Pacific. Removing redundant work
inside an invention can only affect programs that call
it. Try learning from the **shape** of an entire program.
For example, combining two inputs and then calling
a unary operation requires the same sequence of data
movements whatever the two operations do. Store an
implementation for this pattern once. On a later
request, instantiate it with the new operations.

* Use the same search answers at 100k on tune. Freeze
  the operations, including the original implementations
  of learned functions. No change to prices, search or
  selection. Run the same symbolic scheduling search on
  whole submitted programs, allowing surplus inputs and
  reads at arbitrary depths. Keep the original program
  if optimization fails or would lengthen it. Check
  operand identities, call order, the final stack and
  stack heights at every call. Check all returned answers
  on the visible **and** separate grading inputs and
  verify no grading or work-limit failures change.
* Compare the original emitter, a direct shortcut for
  simple readings of arguments, a frozen **table** built
  on ungraded submissions from the corresponding 25k
  practice run, and **fresh** search with the same cache
  across requests in this deployment. The table can use
  direct emission on misses. The key contains input
  height, which inputs were read when, and call arities.
  A successful transfer can involve entirely different
  operations. Record coverage on new sequences and the
  share of savings attributable to them. Include the
  time to build the table and look up schedules. The
  compiler never sees grades or example values.
* The main measure is total fuel saved on the grading
  inputs of correct answers, with outer and inner costs
  included. Time those programs in rotated order with
  one fresh process per policy, clearing the quotation
  cache between requests. Measure emission on **all**
  submissions. Report the cost for one and repeated uses
  including compilation. Compare execution alone too.
  This can improve the cost of using an answer, not the
  solve rate on this comparison.
* Predict at least 10% less fuel for fresh than stock
  and that the table captures at least half of the
  additional saving over direct emission. Require
  unchanged results and the fuel gain for fresh, or a
  10% median saving on both execution clocks, to repeat
  on excluded training sources at 100k with the same
  source-disjoint practice and all orders. Check whether
  full jobs still save time on reuse before recommending
  a method. No dev or locked test. Evidence prefix
  `outer` under `checkpoints/learning-value-20261221/`.
