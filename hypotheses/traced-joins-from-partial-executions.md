# Can partial executions teach the solver to work backward?

## Before the pilot, 2026-12-21 Pacific

An operation that fails on a problem may have worked on
one example. That tells us **a pair of argument values
that produces the desired result** there. Many different
programs may produce each of those values. Look for
alternative arguments that still work together on the
first example and generalize to the others.

This uses the feedback available to [Probe](https://arxiv.org/abs/2010.08663)
and [the earlier partial fit experiment](traced-learning-from-partial-solutions.md).
Here the execution record describes the function's
action on particular inputs. Keep the prices unchanged.
Unlike [synthesized inverses](traced-synthesizing-inverses.md)
this needs no off-line inverse training, injectivity,
or access to operator definitions. It also cannot guess
a totally new pair of operand values without more work.

* Use the corrected student, lifts, delayed execution
  and 10% joins with 10k and 50k total attempts. Tests on
  tune only. Record distinct binary applications whose
  result on the first example is the desired value there.
  Keep them even when checking further examples fails.
  At the original join point index available expressions
  by first value. Spend the reserve trying the cheapest
  further combinations consistent with a recorded
  application. Keep the solver's usual VM semantics, early
  failure and policy costs. Charge all materializations,
  guesses, forward checks and indexing time. Require exact
  full-example execution. Log actual work and headroom
  before changing any setting.
* Check the disabled build against the original answers,
  work and charges. Score forward alone and handwritten
  joins, the new method alone, and giving it half or a
  quarter of the reserve before ordinary joins. Include
  a scrambled constraint control preserving types. Test
  a 25% reserve for the new method if exhaustion is
  common and recheck with the same fraction assigned to
  existing controls. Use rotated comparisons, fresh
  processes and independent regrading. Give cheaper
  comparisons 25%, 50%, 100% or 200% more attempts as
  needed to cover job CPU and elapsed.
* Predict at least two points over pure forward search
  at 10k. To carry to excluded groups require at least
  a one-point advantage at a covered budget with a gain
  on 4+ tasks and no more than half a point loss at the
  other budget, or 15% lower CPU and elapsed with at
  least the same score. Compare the generic solver to
  forward and scrambled constraints. Compare the hybrid
  to original handwritten joins. Also report the
  strength of [learning across problems](traced-synthesizing-inverses.md)
  under the same budgets. Require positive intervals
  on held-out training groups before a dev transfer
  study. No tuning on dev, no locked test. The feature
  may pay only on new vocabularies or tasks with more
  repeated values. A negative result here would favor
  learning a rule that generalizes to new operands.

Evidence in the main checkout under
`checkpoints/learning-value-20261221/`, including pilot
code under `launch/`.

## Many repeated calls, little benefit in combination

| Share reserved | Join method | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---|---:|---:|---:|---:|
| None | Forward | 64.95% | 51.33% | 70.79% | 61.95% |
| 10% | Observed pairs | 66.67% | 52.21% | 72.51% | 61.95% |
| 10% | Scrambled | 65.64% | 52.21% | 71.82% | 62.83% |
| 25% | Observed pairs | 67.01% | 52.21% | 72.51% | 62.83% |
| 25% | Scrambled | 65.64% | 51.33% | 71.13% | 62.83% |
| 10% | Handwritten | 71.48% | 59.29% | 73.88% | 64.60% |
| 10% | Half pairs, half handwritten | 71.13% | 58.41% | 74.91% | 66.37% |
| 10% | Half scrambled, half handwritten | 71.13% | 58.41% | 74.91% | 66.37% |

At 10k the procedure ran on 21.99% of requests and spent
the full 10% reserve on 85.94% of these. Raising the
reserve to 25% met the two-point prediction over forward.
Giving forward 50% more attempts gets 66.32% and 72.51%
in the initial order. The half and quarter hybrids
both give identical grades to scrambling at both caps.
The quarter hybrid scores 71.13% and 74.57%. Sharing
the larger reserve gives at best 70.79% and 74.57%.
The [learned backward procedures](traced-synthesizing-inverses.md)
reach 71.82% and 74.91% in a separate build.

With the mechanism disabled, the new binary matches
the original's programs, attempt and join charges and
grades on 100% of questions. All regrades agree. Finish
the rotated cost comparisons before deciding if there
is a lead for observed pairs alone.

See `launch/{fact.py,fact-src/,factrun.py,observed-pairs-fa.sh,observed-pairs-fb.sh}`,
`f{a,b}{10,50}-proof.json` and `audit-f{a,b}{10,50}.json`.

## Timing coverage in rotated order, 2026-12-25 Pacific

**Stop on tune.** At 10k the 25% reserve beats forward
search by 2.06 points at equal attempts. When both clocks
are covered the gain falls to 0.69 points and the 4+
change is negative.

| Attempts | Reserve | Solved | Covering forward cap | Forward | Gain in points | 4+ change in points |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 10% | 66.67% | 15k | 66.32% | +0.34 | −0.88 |
| 10k | 25% | 67.01% | 15k | 66.32% | +0.69 | −0.88 |
| 50k | 10% | 72.51% | 62.5k | 72.16% | +0.34 | −1.77 |
| 50k | 25% | 72.51% | 75k | 72.51% | 0.00 | −0.88 |

The extra 12.5k measurement with the larger reserve
reaches 68.38%, +2.06 points over 15k forward.
That is a control budget outside the original 10k and
50k decisions. At 62.5k it gives +0.69 points against
75k forward with −0.88 at 4+. Even the 10k handwritten
joins reach 71.48%.

The half-and-half method still ties the scrambled version
at both caps. Against handwritten joins alone it loses
0.34 points at 10k and gains 0.34 at 50k vs 62.5k. Its
4+ change for the latter is zero. There is no evidence
that the content of these extra constraints helps this
combination. All arms use the same student, without
nested call caching. Every rotation reproduced the
programs, work and grades. Regrading agreed throughout.
See `launch/{planned-observed-rotation-fc.sh,fctab.py}`,
`fc-paid.json`, `fc?b{10,50}-proof.json` and
`audit-fc?b{10,50}.json`.
