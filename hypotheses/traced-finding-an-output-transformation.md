# Can search recognize the right computation in different units?

## Before fitting an exact change of units

A column can miss every output and still
compute exactly the pattern the question
asks for. Instead of enumerating arithmetic
constants during search, fit a small final
transformation **to the work already done**.
[Linear scaling in symbolic regression](https://doi.org/10.1007/3-540-36599-0_7)
uses a related idea. Here require exact
agreement and emit an ordinary program
which must run from scratch. The earlier
[literal study](traced-literal-invention.md)
inserted proposed constants into the search.
A final transformation can apply to any
retained expression, including learned ones.

* Start with the 100k ordinary one-pass
  learner using selective verification, PCG,
  96 functions, 10% joins, separate fits with
  each scoring source excluded, and training
  tune separately. Replay blank submissions.
  Require the same decisions and work counters.
  Keep only columns completed in the existing
  chart, including those completed during
  backward search. Match each row in the order
  used by search. No new queries or actions
  in search. Compare also on blanks after
  reserving 10% for indexed questions on
  excluded training sources, retaining every
  submission of that solver.
* On integer goals, look for a varying z with
  y = (az + b) / c on every displayed example.
  Use reduced signed integers with positive c.
  Require exact division on all shown values.
  For flat list goals, also try the same
  transformation on every element, allowing a
  constant sequence before or after the result.
  Infer the fixed ends by agreement on all rows.
  Try enclosing a varying scalar as a singleton
  too. Include constant results as a separate
  literal control. Compile the transformation
  with ordinary integer division and ordinary
  stack operations, verifying each full answer.
* Require at least three distinct observed
  arguments to infer scale and offset together
  in the main rule. Report the opportunity with
  two as well. Rank by search cost plus twice
  the log cost of writing the parameters as
  signed binary integers and a fixed cost per
  added operation. Compare raw inputs alone,
  identity on values with fixed list ends,
  a single translation or multiplication,
  and unrestricted exact fitting. Include
  a looser ranking by chart cost alone. Freeze
  before consulting any hidden grade. Record
  unsupported questions and failures.
* Predict at least 0.50 percentage points of
  gains on excluded training requests, counting
  every request. Require the main rule to add
  at least 0.25 points beyond the indexed
  solver on that same scale, positive change
  on 4+, positive on tune beyond ordinary
  search and more correct than wrong additions
  to try timing. Credit retained computation
  only for gains beyond raw inputs. No dev
  or locked test. Prefix `d28gg` in the main
  checkout's `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Most of the gain in changing units is available from raw inputs

![Exact transformations on search results and raw inputs](../reports/learning-value-20261221/changing-units.png)

**The extension gains 0.24 points [0.05,
0.48] on excluded sources but only 0.15
[0.00, 0.34] after reserving 10% for indexed
search.** This falls short of the timing
screen. Tune looks more encouraging, with
a 1.03 point gain [0.00, 2.81], mostly
from fixed list ends on raw inputs.

| Choice on blanks | Excluded | 4+ | Wrong | After indexed search | Tune |
|---|---:|---:|---:|---:|---:|
| Original | 75.74% | 61.52% | 17.29% | 76.38% | 74.91% |
| Raw inputs only | 75.89% | 61.52% | 17.29% | 76.47% | 75.60% |
| Fixed ends only | 75.79% | 61.52% | 17.29% | 76.38% | 75.60% |
| Change units only | 75.94% | 61.80% | 17.34% | 76.52% | 75.26% |
| Allow both | 75.99% | 61.80% | 17.34% | 76.52% | 75.95% |

* Among excluded requests, 0.10% had a
  correct program unavailable by fitting
  raw inputs alone. This fell to 0.05%
  after indexed search. There, 4+ rose from
  63.06% to 63.20%, wrong from 17.68% to
  17.73%. A fixed answer alone added nothing.
  Allowing a shift or scale alone, a
  minimum of three distinct arguments even
  for a single parameter, accepting two,
  using only computed values and ranking by
  chart cost gave the same solve rates as
  the full method. The selected answers
  reached the best available solve rates.
* Reproduced every blank and its search
  counters, including the separate indexed
  search when applicable. Collected completed
  columns only from direct search, at 90k
  where 10% was reserved. Charged six per
  added operation and twice the natural log
  of two per signed parameter bit. Verified
  every proposal on the displayed examples,
  froze the choices, then independently graded
  them. Intervals resample by source.
* Registration `395fb9e7`. A synthetic check
  caught reversed list construction operands
  before the first proposal run. See
  `d28gg-archive.json`, `d28gg-frozen.json`,
  `d28gg-checked.json`, `d28gg-results.json`,
  `launch/d28ggcollect.py`, `launch/d28ggcreate.py`,
  `launch/d28ggbuild.py`, `launch/d28ggreplay.py`
  and `launch/d28ggscore.py`. 2026-12-29 Pacific.

## Before matching two columns by their unexplained variation

If two columns u and v together explain y as
a weighted sum plus an offset, removing the
variation explained by y from each should
leave proportional remainders. This gives a
way to search for [a sparse fit](https://www1.pub.informatik.uni-wuerzburg.de/eurocg2020/data/uploads/papers/eurocg20_paper_68.pdf)
among the solver's results without enumerating
all pairs. Use exact integer arithmetic. No
program descriptions enter this test.

* Reuse the same verified charts and the
  earlier single-column answers on blanks.
  For a varying goal y choose positions i and
  j where it differs. For each column u,
  subtract its value at i, multiply by the
  change in y from i to j and subtract the
  centered y times the change in u. Divide
  out the common divisor and normalize the
  sign. Group by that key. Ignore a zero key,
  which the single-column method covers.
  Keep the cheapest member of each distinct
  direction after centering alone within
  a group. Try up to eight directions per
  group in order of cost. Require full rank.
* Fit cy = au + bv + d with positive c,
  checking every row before compilation.
  Include flat lists with the target shape
  and broadcast a scalar across a list when
  the other column has the right shape. Use
  all elements for one fit. No fixed ends
  here. Require at least four distinct
  observed argument pairs, also test three.
  Compare no offset, sum and difference
  without scaling, raw inputs alone and
  the ordinary price without a parameter
  charge. Use the earlier cost of operations
  and parameter bits in the main comparison.
  Keep the first verified fit among the best
  eight for each rule. Keep all previous
  answers. Check every emitted program on
  displayed examples before freezing. Verify
  against exhaustive pairing on short charts.
* Predict a further 0.25 points among all
  excluded requests beyond the single-column
  fallback, including some correct 4+ answers.
  For timing require total gains of at least
  0.40 points above the unmodified indexed
  reserve, positive on tune over ordinary
  search, and more correct than wrong new
  submissions. Compare how often the new
  answers require computation on both sides.
  No dev or test. Prefix `d28gh` in the
  same directory. 2026-12-29 Pacific.
