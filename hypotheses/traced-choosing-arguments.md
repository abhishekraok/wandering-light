# Can the learner simplify a problem by removing irrelevant inputs?

## Before searching over smaller sets of arguments

A program that uses only some inputs must give
identical answers on examples that agree on all
of those inputs. An extra argument could restore
a [lost distinction](traced-preserving-distinctions.md)
inside a stack program. Here the solver **chooses**
to solve a smaller problem first and can check
that it still contains every required distinction.
Dropping an input affects every possible path,
including paths that would never read it. The
question presented to the learner also changes.

* On `stack_pbe_traced_v1` training, exclude each
  scored source group from practice. Rebuild the
  [20k learner](traced-sampling-deep-practice.md)
  and reproduce its forward programs at 10k and
  50k. Keep ordinary search as a candidate.
  Try every nonempty proper subset that retains
  all required distinctions. Use only shown
  examples. Predict new action prices from that
  projection. Also try the original prices.
  Lift each program to the original input positions
  and replay it. Save choices before grading.
* Learn to rank projections using only earlier
  verified solutions. Use the [input model](traced-learning-input-dependencies.md#variable-use-is-predictable-on-the-saved-archive)
  to estimate each argument's chance of being read.
  Prefer the feasible subset with largest product
  of inclusion and exclusion probabilities. Compare
  to taking the smallest eligible subset and the
  original settings. Test taking the preferred
  proper subset only on a blank and trying it
  first only if it outranks the full set. Fall
  back when the chosen search fails. Show the
  separate gains and losses including incorrect
  submissions. Intervals pair by generating group.
* This first screen gives each problem view
  the entire limit. Charge all their attempts,
  including failed searches. Also show an oracle
  allowed to select the answer after grading to
  measure how much the ranking could help. I
  expect at least one extra point of solve rate
  to be available from these views at 10k.
  Continue to the combined solver if a choice
  gains at least 0.50 points with a positive
  change at 4+ at either limit or the oracle
  recovers at least 1.00 point at both. Require
  a further comparison with all practice, fitting,
  extra search and verification charged against an
  equally expensive direct solver before deployment.
  No dev or test. Prefix `d28qq` in the main
  checkout's `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Easier questions help more after a short search misses

![Removing arguments at two forward limits](../reports/learning-value-20261221/searching-with-fewer-arguments.png)

**Check the stronger solver.** At 10k, trying the
predicted smaller problem on a blank added 0.73
points [0.38, 1.15], including 1.12 [0.41, 2.05]
at 4+. It used 38.37% more forward attempts overall.
An oracle allowed to pick a correct program from
any of the views gained 2.73 points [2.01, 3.48].
At 50k its gain was 1.70 [1.14, 2.31], of which
only 0.24 came from filling blanks.

| When to use a projection | 10k | 4+ | Wrong | 50k | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Never | 63.47% | 42.42% | 10.81% | 69.02% | 50.28% | 13.01% |
| On blank, same prices | **64.20%** | 43.54% | 11.15% | 69.17% | 50.28% | 13.25% |
| On blank, new prices | 64.15% | 43.40% | 11.15% | 69.17% | 50.28% | 13.20% |
| Smallest on blank, same prices | 64.15% | **43.68%** | 11.15% | 69.17% | 50.28% | 13.05% |
| First if preferred, same prices | 63.22% | 42.70% | 11.54% | 68.44% | 50.00% | 13.83% |
| First if preferred, new prices | 63.27% | 42.42% | 11.45% | 68.29% | 49.58% | 13.98% |
| Smallest first, same prices | 62.20% | 42.84% | 13.10% | 66.00% | 48.60% | 16.22% |
| Oracle on blanks | 64.93% | 44.24% | — | 69.26% | 50.28% | — |
| Oracle on all | 66.20% | 44.66% | — | 70.73% | 50.98% | — |

* Several arguments were present on 63.42% of
  requests. The distinction check eliminated
  at least one choice on 46.71% of all requests.
  A smaller set still worked on the visible data
  for 58.30%. The learned model preferred a smaller
  set to the full set on 26.35%. At 50k, acting
  on that preference with unchanged prices gained
  0.19% and lost 0.78%. Forcing the smallest set
  first gained 0.73% and lost 3.75%.
* Every search on a projection had its own full
  limit. At 50k the learned fallback cost 35.55%
  more attempts. Searching all views under both
  price settings used 824.85% of ordinary attempts.
  No timing or fixed-compute claim. Every direct
  program matched the archive. Projections passed
  replay after restoring the original arguments.
  The oracle uses hidden grades only for analysis.
* Registered in `48e153d9`. See `d28qq-frozen.json`,
  `d28qq-results.json`, `launch/d28qqcore.py`,
  `launch/variable_fit.py`, `launch/d28qqgrid.py`,
  `launch/d28qqscore.py` and
  `launch/plot-searching-with-fewer-arguments.py`.
  2026-12-30 Pacific.

## Before combining input selection with backward search

* Reproduce the 20k learner with the full solver
  at 10k and 50k, including early decisions, backward
  search, indexed subquestions and a final formula.
  Use the same excluded training groups and model
  as above. Run it on each feasible smaller problem
  at both limits. Predict prices again, including
  those for subquestions. Restore original inputs
  before independent replay. Freeze before grading.
* Compare taking the preferred view on blanks,
  trying it first if it beats the full set, and
  the smallest set as a control. Include a rule
  for replacing an answer. If the most likely
  feasible proper subset outranks the **actual**
  read set of the direct program and is a strict
  subset of it, try that projection. Replace on
  success. Count all attempts. Leave a nonstandard
  answer without a read set alone. Compare the
  opportunity for perfect selection to the
  forward-only projections and on blanks.
* Expect little room left on blanks at 50k.
  Try a timing if a deployable rule improves by
  0.50 points at either limit with a gain on 4+
  or saves 10% of attempts at equal or higher
  accuracy overall and at 4+. If the oracle
  gains at least 1.00 point at both limits,
  investigate how to tell which answer to keep.
  Otherwise stop. No dev or test. Prefix
  `d28qr`. 2026-12-30 Pacific.

## Backward search leaves few blanks for smaller problems

![What the stronger solver misses](../reports/learning-value-20261221/fewer-arguments-with-backward-search.png)

**Keep the original answer.** With the combined
solver, choosing the predicted projection on
blanks gained 0.10 points [0.00, 0.25] at both
limits. It took 18.00% more attempts at 10k and
15.84% more at 50k. At 50k a strict-subset rule
replaced an answer if the predictor preferred
reading fewer of its inputs. This gained 0.05%,
lost 1.61% and took 18.66% more attempts.

| Smaller problem | 10k | 4+ | 50k | 4+ | Wrong at 50k |
|---|---:|---:|---:|---:|---:|
| None | 72.04% | 53.51% | 75.11% | 59.41% | 17.78% |
| On blank | 72.14% | 53.65% | 75.21% | 59.55% | 17.97% |
| First if preferred | 70.53% | 51.97% | 72.72% | 56.88% | 20.31% |
| Smallest first | 65.95% | 49.30% | 65.32% | 51.54% | 27.76% |
| Replace on strict subset | 71.21% | 52.39% | 73.55% | 57.44% | 19.34% |
| Oracle on blanks | 72.24% | 53.79% | 75.26% | 59.55% | — |
| Oracle on all | 73.89% | 54.63% | 76.96% | 60.53% | — |

* Even so, an oracle that inspects all projected
  submissions after grading could gain 1.85 points
  at both limits, with intervals [1.25, 2.51] and
  [1.26, 2.51]. Generating all of them used
  411.69% and 511.92% of direct attempts. Allowing
  the oracle to pick earlier forward-only projections
  as well reaches 74.33% and 77.11%. Most of this
  opportunity requires identifying **which answers
  are incorrect**.
* Source groups are excluded from practice as
  above. Every direct program and attempt count
  matched the archives, including backward
  probes and indexed calls. Each lifted program
  passed replay. No time or test claim.
  Registered in `4bc890ec`. See `d28qr-frozen.json`,
  `d28qr-results.json`, `launch/d28qrgrid.py`,
  `launch/d28qrscore.py` and
  `launch/plot-fewer-arguments-with-backward-search.py`.
  2026-12-30 Pacific.

## Before comparing alternative answers on the same question

The last projection can change both the available
reads and what the solver expects to do with them.
A program found that way might use **more** inputs
than the mistaken direct solution. Check which
repairs require an additional read, change the
read set entirely, or do the same work differently.

* Use the frozen full solver, both limits and
  ordinary projected answers above. Keep the first
  submission on ties. No blank filling. Compare
  only programs with ordinary action traces.
  Count how often each relation between actual
  read sets allows a correction, and how often
  a change in that direction could break a correct
  answer. Count at most once per relation and
  request. Relations can overlap across proposals.
* Compare whole-program prices under the
  original question, the question restricted
  to the inputs the program actually uses and
  the action prior. Charge three per input read.
  Also add twice the negative log probability
  of the observed read set to the original
  price or the restricted price. Reuse the
  fitted input model, with independent inclusion
  probabilities as above. Also compare the
  existing early error predictor on both answers
  on the original inputs. Use deterministic
  projection order after preferring the original.
  Freeze all choices before checking hidden grades.
* I expect a strict subset to account for less
  than half the reachable repairs. Investigate
  restricting the extra search only if a ranking
  rule gains at least 0.50 points and improves
  4+ on both limits, or there is a read relation
  with a positive balance even under the worst
  choice on each request and room for 0.50
  points overall. Otherwise move on. All
  proposals paid in the preceding table, no new
  search. Prefix `d28qs`. 2026-12-30 Pacific.

## The right replacement often reads entirely different inputs

![Changes to the inputs read by a replacement](../reports/learning-value-20261221/which-arguments-change-in-a-repair.png)

**Keep the direct program.** Choosing a cheaper
answer under the original prices added 0.05
points [−0.15, 0.25] and 0.10 [−0.10, 0.29].
At 50k it corrected 0.15% of requests and spoiled
0.05%. The cost of generating every view already
makes this an unattractive trade.

| Choose by | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Keep direct | 72.04% | 53.51% | 75.11% | 59.41% |
| Original prices | 72.09% | 53.65% | 75.21% | 59.69% |
| Restricted to reads | 72.09% | 53.51% | 75.11% | 59.41% |
| Unconditional prices | 71.99% | 53.51% | 75.01% | 59.55% |
| Original plus read likelihood | 71.89% | 53.37% | 74.96% | 59.41% |
| Restricted plus read likelihood | 71.89% | 53.51% | 74.91% | 59.41% |
| Existing early error predictor | 71.12% | 52.67% | 73.65% | 58.01% |

* At either limit, ordinary traces allowed a
  correction on 1.56% of all requests. Only
  0.49% admitted one with strictly fewer of
  the original input reads. A disjoint set
  of reads could correct 0.78%. At 50k those
  alternatives also risked breaking 5.50%.
  The only relation with a positive balance
  in the worst case kept the same inputs,
  with at most 0.19% repairable. Stop here.
* Reused the combined solver's projections.
  Excluded special final formulas and indexed
  calls from replacement, and kept the
  action prior if no inputs were read. Ties
  preferred the original. Resampled by source
  and replayed the submitted answers after
  ranking. No extra search, dev or test.
  Registered in `7415ffb1`. See
  `d28qs-frozen.json`, `d28qs-results.json`,
  `launch/d28qsgrid.py`, `launch/d28qsscore.py`
  and `launch/plot-which-arguments-change-in-a-repair.py`.
  2026-12-30 Pacific.
