# Can search learn which computations to make cheaper?

## Before locating expensive operations

[Compiling simple sequences](traced-optimizing-inventions.md#straight-line-calls-account-for-little-of-the-job)
had little opportunity. Most interpreter
time was in **programs that contain control
flow**. That category included almost every
complex computation. Can cheap measurements
during practice identify a small, transferable
set of targets for specialization? Compare
with picking frequent actions or just the
longest definitions. This draws on [tracing
interpreters](https://doi.org/10.1145/1565824.1565827).
The first test measures opportunity only.

* Use the fixed-price 100k practice searches
  on training outside tune. Record execution
  counts and fuel on each miss in the outer
  cache. Include failures and credit each
  operation for its nested calls. Do not use
  grades. Freeze the top 10% and 5% of the
  primitive menu, rounded up, by aggregate
  fuel, miss count, definition length and
  sampled time. Use original order for ties.
  Fuel includes work debited on internal
  cache hits.
* Use those rankings on training tune, with
  the existing one-pass learner and its new
  functions at 100k. Give those new functions
  their actual share of measured cost. They
  cannot be selected retrospectively. Compare
  with the best selection on the same profile
  as an optimistic reference. Profile the
  whole call after an outer cache miss up to
  the point of inserting the result. Sample
  using a seeded stream per question and
  subtract a neighboring empty thread-clock
  interval, randomizing the order. Break
  out failures and calls using all fuel.
* Check search paths, logical work and grades
  against ordinary runs. Use uninstrumented
  job CPU including grading as denominator.
  Repeat the transfer estimate with different
  sampler seeds. Expect the top 10% by fuel
  to cover at least 20% of whole deployment
  CPU, beating frequency by at least five
  percentage points of whole CPU. Test a
  general transformation if the opportunity
  is that large. A later live comparison
  would have to include observation, training
  and installation costs. No dev or locked
  test. Prefix `d28io` under
  `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.
