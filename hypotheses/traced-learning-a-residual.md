# Can a new program learn just what an old one gets wrong?

## Before fitting a correction to a partially useful computation

If an intermediate computation is almost
right, the unexplained part might be much
easier to compute than the original answer.
Borrow the idea of fitting an additive tree
from [Friedman's work on boosting](https://www.jstor.org/stable/2699986).
Use a different criterion for synthesis.
Require a single exact correction on the
shown examples. Look for both the computation
and its correction among operations learned
from earlier searches and other completed
expressions in the current search.

* Use the [same archived columns](traced-finding-an-output-transformation.md#before-learning-a-cycle-from-sparse-answers)
  from ordinary and indexed 100k search on
  excluded training sources. Report training
  tune separately. Retain all previous answers,
  including the affine fit with a price ceiling
  of twice the last layer. On the remaining
  blanks use only shown pairs. No new executions
  in the chart. Charge the fitting and replay
  costs in any subsequent live comparison.
* For a scalar or flat list, subtract a column,
  its negative or zero. If the residual has two
  values, the correction can be made by any
  test separating them. Index single threshold
  tests on all compatible columns by the
  partition they create. Keep both signs, use
  the threshold nearest zero that realizes a
  given cut and permit one column to serve as
  both the prediction and the test. For lists
  apply the same rule to aligned positions.
  Encode real programs and verify on every
  displayed pair before freezing. Independently
  grade only afterward.
* Rank by chart cost plus 6 per new operation
  and twice the natural log of two per bit for
  integer parameters. Keep the cheapest proposal
  for each combination of sign, evidence, use
  of raw inputs alone and shared expression.
  Require evidence from more than one shown
  **row** on each side and the previous price
  ceiling. Compare dropping these limits,
  fitting the test alone, testing the original
  feature itself and using raw arguments only.
  Report opportunity under perfect selection
  within the retained pool.
* Expect more than 0.25 points possible over
  the indexed and affine learner and a gain on
  longer problems. Require a positive contribution
  from correcting a nonzero feature beyond
  tests alone, and either 0.25 points actual
  or 0.50 possible overall, before live work.
  Prefix `d28ib`, existing archive and pairing
  seeds. No dev or locked test. 2026-12-29 Pacific.

## A single correction rarely recovers a missing answer

![The cost of loosening the evidence for a threshold correction](../reports/learning-value-20261221/learning-the-unexplained-part.png)

**The extra 0.05 points on excluded sources
needed only the input itself.** A correct rule
kept each item below 11 and subtracted 5
otherwise. Even perfect selection among the
retained corrections reached only 0.10 extra
points on indexed search, and none on tune.
Stop before timing.

| Correction on remaining blanks | Ordinary | Indexed | Indexed wrong | Tune | Tune wrong |
|---|---:|---:|---:|---:|---:|
| Leave blank | 76.62% | 76.86% | 17.88% | 76.29% | 18.21% |
| Require support and price limit | 76.67% | 76.91% | 17.88% | 76.29% | 19.24% |
| Remove price limit | 76.77% | 76.96% | 18.22% | 76.29% | 19.59% |
| Allow any perfect fit | 76.77% | 76.96% | 18.51% | 76.29% | 19.59% |

* The indexed change with both limits had
  a paired 95% interval of [0.00, 0.15] points.
  Using the test alone found no new correct
  answers. All gains here were for list
  outputs. Lifting the price limit admitted
  an expression that halved each input with
  integer division, then added 128 whenever
  the result reached 64.
* Search for a split was by the subset it
  selects. Keep the cheapest different test
  when excluding the feature itself, then
  compare with using the same expression
  once. A binary list expression uses zip
  and map. A scalar can produce a singleton.
  Checked signed arithmetic, alignment, branch
  boundaries and independent execution.
* Registration `b22a86ee`. See `d28ib-frozen.json`,
  `d28ib-checked.json`, `d28ib-results.json`,
  `launch/d28ibgrid.py`, `launch/d28ibunits.py`
  and `launch/d28ibscore.py`. 2026-12-29 Pacific.
