# How much of a new solution is just one repair to an old one?

## Before measuring the distance to prior solutions

We can already [reuse an old implementation inside
a supplied program](traced-learning-from-callers.md#the-public-repair-solver-saves-both-time-and-errors).
In ordinary synthesis we have to find the surrounding
program. [Whole-answer replay and direct applications](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
leave a measurable gain unexplained. Perhaps most of
the remaining programs are one change to a prior
answer. If so, cheaply testing a bank of recombinations
might substitute for more search.

Measure the structure of the actual correct answers
first. Executing an alternative program on fresh inputs
is a different question. A syntactically new answer
could still compute an old function. Do not use this
breakdown as a causal estimate of the need for a skill.

* Use the archived `arr` excluded training groups, 25k
  ungraded practice and 100k deployment, across orders.
  Compare learning functions and prices with learning
  prices only. For each order and fold compile the union
  of both students' earlier submissions from that fold.
  Include submissions regardless of whether they
  would generalize. Never consult hidden grades when building the
  bank. Verify the archive and the paired deployment.
* Expand functions through the definitions in force at
  the time. Canonicalize commutative children. First count
  intact old trees with input indices unchanged. Next
  allow any previously observed one- or two-argument
  pattern applied directly to input copies. This includes
  patterns the learned library did not retain.
* For each remaining tree, ask if a single change to a
  prior **complete** program can produce it. Allow
  replacing a proper subtree by another previously
  observed subtree, including copies. Also allow
  replacing a connected operation with one or two
  typed arguments by an old operation with the same
  interface. Use the library induction rules, retain
  the surrounding program and exact argument trees,
  and allow permuting the formal arguments of a binary
  function consistently. A marker can move to the
  other side of a commutative parent. The replacements
  and the original surrounding programs can come from
  different prior answers. Do not give the learner a
  privileged list of reusable parts or reject a pattern
  for being rare.
* Report the paired contribution of winners minus
  losses per category, keeping generating groups
  intact in the bootstrap. Report the decomposition
  on 4+ as well. Verify reconstruction on the positive
  matches and look for a short interpretable example.
  I expect at least half the remaining net gain after
  the first two categories to be explained by one
  replacement. If at least half of the **wins** remaining
  there come from one repair, screen the actual pool of
  recombinations on tune. Compare to the unmodified
  memory. Otherwise prioritize search over arbitrary
  recombinations. Either way keep the result distinct
  from [withdrawing one function](traced-need-for-an-invention.md).
  No dev or test.

Files under `checkpoints/learning-value-20261221/` in
the main checkout, prefix `rpa`. 2026-12-27 Pacific.

## One replacement can recover familiar answers but misses many new wins

**One repair covers 30.40% of the remaining wins
and 33.33% of the remaining net gain.** Stop before
trying a bank of these repairs as a replacement for
search. The original prediction was at least half.
This is a structural explanation of submitted answers,
with no claim that other programs could not work.

After eliminating whole trees and direct calls,
a repair can reconstruct 61.31% of the remaining
correct answers from the function learner. But
restrict to wins over prices alone and that share
falls to 30.40%. Even at 4+ it is 30.43%. Losses
also often look new. Repair covers 29.21% of the
price learner's remaining wins overall.

| Contribution to the difference in points | Overall [95%] | 4+ [95%] |
|---|---:|---:|
| Whole prior answer | +0.55 [0.24, 0.89] | +0.09 [−0.19, 0.38] |
| Prior operation on input copies | +0.19 [0.00, 0.40] | +0.14 [0.00, 0.33] |
| One subtree replacement | +0.15 [−0.15, 0.44] | +0.61 [0.09, 1.16] |
| One replacement with typed arguments only | +0.05 [−0.02, 0.13] | +0.05 [0.00, 0.14] |
| Beyond these constructions | +0.39 [−0.13, 0.93] | +0.94 [−0.05, 1.92] |
| **All** | **+1.33 [0.56, 2.10]** | **+1.83 [0.57, 3.11]** |

Differences use full precision. Count only requests
where exactly one learner solved, with a minus sign for
a loss. The interval beyond all repairs includes zero.
In the final row the means include all requests.
All contributions use the same denominator within a
column. Intervals resample generating sources across
orders. This is an equal-limit comparison. The price
learner practiced without functions. Different
practice and grouping explain why these estimates
need not match the earlier semantic replay analysis.

For example, on `kodcode-Taco_69475_I@22` the learner
called a function computing `sum(xs) - y`, supplying
`sum(ys)` for the second argument. It passed the
result to learned integer division by two. The price
learner exhausted its budget. See the first order of
`arr02-short.json`, `arr02b100000-short.rows.jsonl`,
`arr02b100000-prices.rows.jsonl` and
`audit-arr02b100000.json`. The tree was beyond one
replacement. Every positive match reconstructed the
target tree, including both old trees for a repair.

See `launch/rpaanalyze.py`, `rpa-analyze.log` and
`rpa-report.json`. 2026-12-27 Pacific.

### Before ignoring argument names

Different callers can store the same input at different
positions. Repeat with **all input reads interchangeable**.
Erase indices after finding typed holes, including reads
in the surrounding program, arguments and donor. Restore
commutative ordering. Repeated uses of one old input
may correspond to different new inputs. This is deliberately
more permissive than consistent renaming. Keep one body
per hole and the previous practice banks. Verify that
this can only expand cumulative coverage.

Report the share of all wins left unexplained, in addition
to the share of remaining wins admitting a repair. Expect
at least a third of all wins to survive. Recheck the
worked example. The identity of an action and the program
tree are still visible and this remains a structural test.
No new fits or tuning. Prefix `rpb`. 2026-12-27 Pacific.

## Even arbitrary input reassignment leaves new combinations

![Which winning programs need more than one replacement](../reports/learning-value-20261221/one-replacement.png)

**38.83% of the function learner's wins survive**,
compared with 46.28% when input positions are fixed.
The worked example still requires more than one
replacement. Among wins at 4+ the share drops from
61.54% to 58.97%. The more permissive bank covers
every earlier match. Only 12.86% of all correct
answers are outside its reach.

* Allowing arbitrary input changes, one repair
  accounts for 41.60% of wins remaining after
  whole trees and direct calls and 41.67% of the
  corresponding net gain. Both remain below half.
* Wins minus losses beyond all these constructions
  contribute +0.34 points [−0.10, 0.78] overall
  and +1.08 [0.14, 2.03] on 4+. The overall
  contribution is uncertain. At 4+ both learners
  have 58.97% of their exclusive solves in this
  category. More such wins for the function
  learner reflect its higher solve rate.
* This deliberately permissive syntax test
  allows even inconsistent input reassignment.
  Reconstructing a target tree is easier when the
  final tree is available as a guide. The figure
  measures coverage under this assumption.

See `launch/rpbanalyze.py`, `rpb-analyze.log`,
`rpb-report.json` and `launch/plot-one-replacement.py`.
2026-12-27 Pacific.
