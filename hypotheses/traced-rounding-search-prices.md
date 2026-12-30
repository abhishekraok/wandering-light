# How finely should a solver price its actions?

## Before changing the scale of a learned code

[The policy](../experiments/traced_fragments/policy.py)
predicts real prices. The solver rounds each to an
integer, and traverses whole layers of equal price.
This can be much cheaper than tracking every exact
score. [Bee Search](https://arxiv.org/abs/2310.04327)
motivates testing how much the rounding changes.
Here we can change precision while preserving the
existing search code and the cost of reading an input.

**A change of units for trees.** A read has cost
3 and consumes no operands. A call with m operands
and price p gets a new price

    q = s p + (3 s − 3) (m − 1).

Summing m − 1 over the nodes of any complete
expression gives −1, since each node except the root
is an operand of exactly one parent. This includes
reads and nullary actions. A read still costs 3.
A tree costing C now costs 3 + s (C − 3). All
complete expressions have the same order before any
new rounding. This applies to rooted trees in
forward search, without extra fees or joins. The
maximum cost limit in the engine is finite.

* Reuse [the excluded groups and early policy](traced-asking-for-feedback.md#two-bits-leave-little-room-for-better-selection)
  for forward search at 10k and 50k. No teacher
  questions, no new inputs, no training on the
  evaluation sources. Start with the clipped real
  prices (3 to 24) that produced the integer
  charges. Verify original prices and every first
  answer against the archive. First check changing
  s to 2 **after** rounding, where no priority or
  tie should change. Check first programs,
  attempts and the 160 cost limit. If a limit
  binds, measure separately and qualify any
  differences before interpreting further results.
* Compare scaling **before** rounding, s = 2
  (fine), and s = 2/3 (coarse). All new prices
  are positive. At double precision also try
  reflecting the rounding correction about the
  doubled integer costs. This preserves the
  size of each perturbation with reversed sign.
  Price the same inputs once for all variants.
  Replay the programs and grade independently.
  Compare correct, wrong, 4+ and attempted work,
  as well as which solutions were gained and lost.
* To separate discovery from choice, rank just
  the archived programs at each cap by total
  clipped real price and separately break only
  the first integer tie this way. Resolve all
  remaining ties by arrival. Estimate the effect
  of selecting among the collected programs.
  The live search ends on its first proposal.
  Do not use extra-panel execution to choose.
* Predict more precise prices give at most
  0.50 points and coarse prices give up less than
  one point. For a live combined comparison require
  either at least 0.50 points averaged across caps,
  positive lower 95% bound by source, no 4+ loss
  and a lead over reflection, or at least 10%
  less search CPU with at most 0.25 points lost
  overall and at 4+. Use rotating execution order
  for the CPU screen. No system timing claim
  here. No tune, dev or test. Evidence in
  `checkpoints/learning-value-20261221/`, prefix
  `d28pr`. 2026-12-30 Pacific.
