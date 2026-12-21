# Can search learn which inner computations to remember?

## Before the pilot, 2026-12-21 Pacific

The [solver](../experiments/traced_fragments/search.cpp) already
remembers the result of an entire operation on a particular
argument tuple. An operation such as a map can spend most of
its time applying the **same inner function** to inputs shared
by many apparently different calls. The [typed chain
experiment](search-learning-across-machines.md#sharing-repeated-work-recovers-part-of-the-loss)
found repeated work, but looking up every result cost too much.
Use a small, exact cache with a decision about when to use
it. Related principle in [Selective Memoization](https://arxiv.org/abs/1106.0447).

Test the hypothesis that measured cost and reuse within
search can pick useful subcomputations at low overhead.
Keep the scope of a table to one request. Target isolated
calls with one result on fresh arguments (map, filter and
fold) in the native exploratory solver. These have explicit
input dependencies. The learned policy and action order
remain fixed. Key by function body, depth, arity and all
argument IDs. Store only successful single-value answers.
Reproduce the fuel charge on hits. Preserve time checks and
the original limits. Record memory cost. No change to the
grader or the execution contract.

* Compare the original implementation, unconditional
  direct-mapped caching, storing expensive results and an
  adaptive version that predicts whether to try a cache
  from earlier costs or reuse. Include a disabled build.
  Start with 4096 and 16384 entries. No corpus-dependent
  whitelist. Check equivalence of first answers, work,
  charged fuel where available and independent grades.
  A disagreement at a deterministic cap needs investigation
  before claiming any saving.
* Use tune, the [corrected model](traced-counterexample-teacher.md),
  delayed execution, lifted words and 10% joins at 50k.
  Rerun promising comparisons in alternating order and try
  10k and 20 ms if CPU falls at least 10% on the first
  screen. Require median solver CPU and summed wall savings
  of 15% at 50k with identical answers, or at least a point
  higher at 20 ms with no loss on 4+ steps, before held-out
  confirmation. To credit selective learning require 5%
  lower solver time at equal accuracy than simply caching
  all results. If the pilot misses, stop there. No dev
  tuning and no locked test.

Evidence, including the experimental engine under
`launch/`, stays under
`checkpoints/learning-value-20261221/` in the main checkout.
