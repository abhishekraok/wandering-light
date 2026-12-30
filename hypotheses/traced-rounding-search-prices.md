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

## The direction of the rounding error matters more than precision

![Search and rounding](../reports/learning-value-20261221/rounding-the-prices.png)

**Keep the original precision.** Fine prices
beat the reflected correction by 0.61 points
[+0.12, +1.10] but neither fine nor coarse
cleared the accuracy or CPU threshold against
the original. Ranking old fits exactly lost
0.10 points [−0.29, +0.07]. The search can change even when the best choice
among the original programs stays the same.

| Prices | Solved 10k | Solved 50k | Changed program | Change in solves, points | Search CPU |
|---|---:|---:|---:|---:|---:|
| Original | 63.47% | 69.02% | 0.00% | reference | 100.00% |
| Double after rounding | 63.47% | 69.02% | 0.00% | 0.00 | 100.36% |
| Fine | 63.61% | 69.26% | 3.65% | +0.19 [−0.15, +0.54] | 104.10% |
| Reflect correction | 63.27% | 68.39% | 3.19% | −0.41 [−0.79, −0.05] | 104.93% |
| Coarse | 63.76% | 69.26% | 5.21% | +0.27 [−0.15, +0.69] | 97.74% |
| Exact on saved fits | 63.42% | 68.87% | 2.26% | −0.10 [−0.29, +0.07] | — |
| Exact on first ties | 63.42% | 68.87% | 2.05% | −0.10 [−0.29, +0.07] | — |

* Across both limits, fine prices gained
  0.07 points [−0.65, +0.83] at 4+ and
  coarse gained 0.21 [−0.69, +1.12]. Fine
  recovered 0.66% and lost 0.46% of all
  outcomes, coarse recovered 0.93% and lost
  0.66%. Paired 95% intervals group both
  limits by generating program. Costs cover
  these forward searches only, in rotating
  order. Practice was already available.
* All original answers matched the archive.
  The exact change of units reproduced every
  program, attempt count, execution count and
  size of the retained chart. No observed
  trajectory reached the price ceiling. A
  direct read precedes the first pricing layer.
  Its expression price is 3 even when the
  solver reports no visited layer. Checked the
  price identities and expanded programs and
  independently regraded. Excluded training
  sources only. No combined solver run.
* Registration `ffd3eda6`. See
  `checkpoints/learning-value-20261221/` for
  `d28pr-frozen.json`, `d28pr-results.json`,
  `launch/d28prcode.py`, `launch/d28prgrid.py`
  and `launch/d28prscore.py`. 2026-12-30 Pacific.
