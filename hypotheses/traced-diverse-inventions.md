# Does variety in the library improve reuse?

## Before selecting by typical use, 2026-12-27 Pacific

The [earlier selection experiment](traced-choosing-reusable-functions.md#extra-matching-costs-more-than-extra-search)
paid to find overlapping replacements in old solutions.
A cheaper measure of redundancy is already in the
[learner](../experiments/search_prices.py). For each
candidate we know what the problems in which it occurs
look like on average. Can we cover a greater variety of
needs at a given library size? This should matter most
when there is little room to store functions.

- Replay the archived 25k ungraded practice stream in
  each order. Keep its lessons, candidate memory and
  intermediate policies unchanged. Only reselect at
  export, then estimate prices in the usual way. Check
  exact agreement with the original learner. Keep the
  usual order by estimated savings inside each export.
- Try 24 and 96 functions. Take estimated savings as
  quality. Greedily maximize the determinant with
  diagonal equal to quality and off-diagonal equal
  to 0.9 times the cosine of usage vectors times
  the geometric mean of qualities. Center and scale
  candidate means across positive-savings candidates
  with the usual 0.25 scale floor. Use a zero vector
  as independent. This adapts [Chen, Zhang and Zhou's
  greedy selection](https://arxiv.org/abs/1709.05135)
  to skills that solve different problems.
- Compare to savings alone, shuffled usage vectors
  and a simpler alternative inspired by [Mouret and
  Clune's use of niches](https://arxiv.org/abs/1504.04909).
  Divide savings by one plus the number of functions
  already selected with the same outer operation.
  Include a prices-only reference. Report overlap,
  retained savings, solve, wrong and solve on reference
  length four or more. Use 100k and 10k deployment on
  training tune. Audit the answers separately.
- I expect real contexts to help most at 24 names.
  Pursue a method on source exclusions if at 100k it
  adds at least 0.5 points overall and one on 4+
  over savings at the same size, with overall change
  nonnegative at 10k. For the context method require
  improvement over shuffled contexts at 100k too.
  A gain over the smaller library alone tests
  capacity pressure. An efficiency claim needs to
  beat the ordinary 96 with all selection costs
  paid. No dev or test. Prefix `dvi`.

## A simple penalty for repeating an operation passes on tune

**The gain was at full capacity.** With 96 definitions,
giving the third function ending in the same operation
a third of its usual priority, for instance, changed
22.92% of the library. Distinct outer operations rose
from 24.31% of slots to 41.32%. This retained 92.96%
of estimated savings. 100k accuracy rose in every order
and by 0.57 points on average, with 1.47 points on
4+ by unrounded scores. This is a training screen.

| How to choose | Slots | Solve at 10k | Solve at 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|---:|
| Prices only | — | 65.52% | 70.90% | 59.59% | 20.73% |
| Savings | 24 | 67.93% | 72.05% | 61.06% | 19.70% |
| Different contexts | 24 | 67.81% | 71.82% | 61.06% | 19.93% |
| Shuffled contexts | 24 | 67.47% | 71.59% | 59.88% | 20.39% |
| Different operations | 24 | 68.27% | 72.16% | 61.65% | 19.93% |
| Savings | 96 | 67.93% | 72.51% | 62.24% | 20.16% |
| Different contexts | 96 | 68.04% | 72.85% | 62.83% | 19.93% |
| Shuffled contexts | 96 | 67.81% | 72.62% | 62.83% | 19.93% |
| Different operations | 96 | 68.61% | 73.08% | 63.72% | 19.59% |

Contrary to the prediction, neither smaller menu passed.
The context rule changed 26.39% of the small library
and just 7.64% at full size. The ordinary policy
reproduced its archived answers and attempts exactly.
All fitted models and graded rows passed the checks.
See `launch/dvigrid.py`, `variety-in-the-library.log`
and `dvi-tune.json` in
`checkpoints/learning-value-20261221/`.
2026-12-27 Pacific.

### Before holding out the sources

* Freeze the outer-operation penalty at 96 slots for
  the 25k learner. Keep practice identical, including
  the full original timing charge. Add the cost of
  reselecting, refitting and writing the replacement
  policy. Also permute the candidate group labels as
  a control. Independently check every selection.
* Use the original generator exclusions in every order
  for 100k. Give the ordinary solver 110k, 125k, 150k,
  200k then double as needed for coverage on median
  CPU and elapsed. Test 10k at equal limits for the
  ordinary and varied solvers too. Check all grades.
  Keep the group together across orders for paired
  intervals.
* Predict that the gain will shrink. Require at
  least half a point at covered 100k cost with a
  positive lower bound and improved 4+, an advantage
  over scrambled labels at equal limits, and no
  overall loss at equal 10k before considering
  changing the standard library. No dev or locked
  test. Prefix `dvf`. 2026-12-27 Pacific.

## Keeping different operations fails on excluded generators

![Effect of choosing a variety of functions](../reports/learning-value-20261221/variety-and-transfer.png)

**Keep ordinary savings.** The priority penalty changed
15.28% of selected definitions. Their outer operations
were more varied, filling 35.88% of slots with distinct
operations against 26.16% with scrambled labels. The
library retained 97.02% of estimated savings.

* At 100k solve went from 75.13% to 75.17%, +0.05
  points [−0.16, 0.24] by unrounded rates. The change on
  4+ was −0.14 [−0.61, 0.29]. Against scrambled labels
  the gain was 0.15 [−0.06, 0.35]. At equal 10k the
  change against savings was +0.13 [−0.13, 0.38].
* Including the same full practice charge and
  charging re-selection to the new method, CPU grew
  by 2.87% and elapsed by 1.88% at 100k. The first
  ordinary control covering both was 125k. It covered
  every order. Solve moved from 75.45% to 75.17%,
  −0.28 [−0.55, −0.03], and on 4+ from 60.53% to
  59.97%. Wrong answers fell from 17.81% to 17.54%.
  The exact timing boundary is less important than
  the small upper bound at equal attempts.

Paired by source, keeping orders together. The first
launch stopped before selecting any functions because
the script read keys as records. After fixing it the
second launch checked every pick using integer arithmetic.
The control reproduced the archived 100k programs,
attempts and grades. All saved programs regraded.
See `launch/dvfgrid.py`, `dvfgrid.log`,
`spread-across-functions-r.log`, `dvfrestart.log`
and `dvf-results.json`. No dev run. 2026-12-27 Pacific.
