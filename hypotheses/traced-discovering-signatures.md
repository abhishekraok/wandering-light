# What inputs can an unfamiliar operation use?

## Before discovering signatures by experiment

[Delaying groups of calls](traced-delaying-families-of-calls.md#inheritance-saves-calls-and-misses-the-larger-budget)
learned the result kind and assumed the input
kinds. [Learning from call counts](traced-learning-from-call-counts.md)
can work with very little information about
which operations were used. Can a solver also
discover how to invoke unfamiliar operations?
For example, if a procedure constructs a pair
of numbers, could it also take lists?

[Learning Abstractions for Program Synthesis](https://arxiv.org/abs/1804.04152)
motivates inferring properties that guide
synthesis. Try an empirical interface for
black boxes. A signature specifies how many
arguments to pass and what kinds of values
to use. Discover it from trials through a
single-result interface. A finite experiment
can miss legal inputs and the solver's original
declarations can omit working signatures.

* Use the original operations and inventions
  of the verified 100k PCG learner. Hide
  names, bodies, arity, declared signatures
  and result kinds from the learner. It has
  access to execution and can make integers
  and lists. Try every input signature up to
  arity two on the same small synthetic panel
  used for [probing](traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper).
  Accept a signature with any well-formed
  result. Compare choosing all, the highest
  success fraction, and all with support from
  changing each argument while holding the
  rest fixed. Treat literals separately. Use
  a deterministic tie order from shorter to
  longer and then integer before list.
* On a separate panel with examples sharing
  no argument tuples with the original tests
  for that signature, measure repeatability
  and missed working signatures. Also measure
  recall on declared signatures, both uniformly
  and weighted by actions in the original
  verified practice solutions. Distinguish new
  arguments to familiar actions from learned
  functions. Check the last operation's result
  prediction on new signatures. Compare query
  effort against a full product.
* Expect at least 95% declared recall and 95%
  confirmation of additional signatures on new
  inputs, with additional signatures for at
  least 5% of operations. If at least 3% have
  additional independently working signatures,
  try search on training tune. If the gain is
  rare, check whether behavior alone recovers
  the existing interface using fewer probes.
  No changes based on tune outcomes here.
  Evidence prefix `d28kw` in
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-29 Pacific.
