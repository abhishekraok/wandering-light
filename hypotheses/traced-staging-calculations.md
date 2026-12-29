# How much computation depends on just one argument?

## Before tracing ordinary search

**Can a learner split a program into stages
by watching its execution?** A program of x
and y might do substantial work on x alone.
If x recurs with different partners, that
work can be done once. [Selective memoization](https://arxiv.org/abs/1106.0447)
motivates tracking finer dependencies than
the arguments of an entire call. Here the
interpreter supplies the evidence during
ordinary problem solving. A previous study
[remembered constants](traced-optimizing-inventions.md#remembering-constant-computations-preserves-the-solutions).
[Predicting one answer from other answers](traced-sparse-sets-of-answers.md)
left most work in the more expensive programs.

* Use 100k one-pass verified practice,
  PCG and 96 inventions. Observe deployment
  on training tune with delayed evaluation,
  caching, 10% joins and type delays at 100k
  and 25k. Separate calls avoided by the
  ordinary transition table. On misses, first
  give away the entire fuel charge for a binary
  call if either argument has already occurred
  in the same position of that function. This
  is an optimistic ceiling for staging individual
  arguments within a request. Include failures.
* Then mark which inputs contributed to each
  value at the outer level of the interpreter.
  Count the charges to successful steps seeing
  the same one argument a second time at that
  instruction, separating constants, operations
  on both inputs and unsupported effects.
  Treat calls with their own stack, such as
  mapping over a list, as one instruction.
  Stop inference at arbitrary changes of stack
  effect. Separate learned functions from the
  original ones. This is a diagnostic of fuel,
  including the original charges on inner cache
  hits. It ignores the cost of analysis, lookup
  and storing results, and is no timing claim.
* Predict repeated single-argument work above
  10% of total fuel at 100k. Require that and
  5% at 25k before implementing a live shortcut.
  Require identical attempts, executions, paths
  and grades versus ordinary search and independent
  replay. If only constants recur, keep the
  earlier conclusion. No dev or locked test.
  Prefix `d28gz` in the main checkout under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
