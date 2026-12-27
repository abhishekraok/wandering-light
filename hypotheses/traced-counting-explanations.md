# Does agreement among computations predict useful work?

## Before counting equally cheap explanations, 2026-12-27 Pacific

The chart keeps the first computation producing each
distinct vector of results on the shown examples.
[Keeping the others](traced-alternative-fragments.md)
rarely made it possible to repair a proposed answer.
Consider a different question. **If several cheap
programs all give the same answer, is that value
more useful as an intermediate?**

[Semiring parsing](https://aclanthology.org/J99-4004/)
gives a way to count entire trees by summing over
choices and multiplying over children. Here we can
do this in one pass. Count each matching proposal
at the minimum price for that vector, and for each
one multiply the counts of the operand vectors.
An input read has one explanation. Keep separate
the simpler count of matching final applications.
A constant or accidental match could be very
common but useless. A popular calculation could
also be a good subgoal. A learner can test which
one happens on its own solutions.

* Use the frozen ungraded 25k practice model
  and learned backward steps at 10k and 100k
  on training tune. Make no change to search.
  Count only completed forward layers. Use
  the counts when those layers close, before
  any consumers run. Skip constants and reads
  as prediction subjects. Keep commutative
  symmetry breaking, the solver's typed values,
  pruning and charges. Do not count arbitrary
  rewrites outside this search. Check every
  original decision and grade independently.
* On each submitted tree label a forward
  intermediate useful if it occurs anywhere
  in the tree. Compare each useful computation
  to unused ones of the same price and kind
  on that task. For each positive, score the
  fraction outranked with half credit on ties,
  then average over eligible requests. Check
  selection bias from ties in **enumeration
  order** by reporting that baseline and
  matching by position. Show availability and
  results for late solves, unsuccessful fits
  and correct 4+ paths. Separate computations
  entering the chart only through a final
  backward step. Use no grades to drive search.
* Predict a useful effect from multiplicity.
  To pursue it require at least 55% paired
  preference after matching by position or
  at most 45% in the opposite direction on
  the correct 4+ paths at either budget. Check
  ties, the sign on submissions without grading,
  and whether it holds without expensive tree
  counts. If promising test changing the order
  online against a within-layer shuffle,
  reversed and plain, then charge learning and
  execution. Selection stays on tune, never
  fit there. No dev or locked test.

Evidence in `checkpoints/learning-value-20261221/`
in the main checkout. Prefix `kme`.

## A weak signal from the number of explanations

**The 4+ comparison at 10k just clears the screen.**
Using the number of trees to pick which of two
computations would end up in the submitted solution
gets 55.21% when the correct one is paired with its
nearest unused neighbors in the same layer. Without
matching by position it gets 50.98%. Counting only
the last application gets almost the same signal.

| Attempts | Submitted paths | Eligible after matching | Prefer earlier before matching | Prefer many trees before matching | Many trees, matched | Many last applications, matched | Matched tree ties |
|---|---|---:|---:|---:|---:|---:|---:|
| 10k | All | 38.34% | 45.46% | 51.31% | 51.93% | 51.76% | 85.31% |
| 10k | Correct 4+ | 41.38% | 43.34% | 50.98% | **55.21%** | 54.51% | 81.25% |
| 10k | Incorrect | 50.00% | 46.19% | 50.38% | 50.89% | 50.89% | 85.71% |
| 100k | All | 42.44% | 46.07% | 51.44% | 53.26% | 52.90% | 83.04% |
| 100k | Correct 4+ | 48.57% | 44.64% | 50.35% | 54.17% | 54.41% | 80.39% |
| 100k | Incorrect | 57.38% | 47.09% | 50.64% | 53.45% | 52.74% | 82.62% |
| 100k | Correct after 10k | 83.33% | 47.92% | 49.45% | 52.17% | 52.17% | 78.33% |

For each computation used in the returned answer,
compare against the closest unused one on each
side. Drop comparisons lacking either neighbor.
Weight the two sides equally and take the mean
per request. The unmatched version uses all
eligible unused computations in the layer.
Prefer earlier scores 50% by construction after
matching. The matched population excludes many
first and last discoveries and is different
from the unmatched population. Neither diagnostic
estimates the effect of intervening.

At 10k and 100k, 5.93% and 4.80% of submissions
used a nonleaf intermediate completed for the
first time during a join. The comparisons ignore
these intermediates. Tree counts saturate at
the largest unsigned 64-bit integer. All programs,
attempts, executions and grades matched original
search. See `launch/kmesrc.py`, `launch/kmeentry.py`,
`launch/kmegrid.py`, `kme-report.json` and
`agreement-of-calculations.log`. 2026-12-27 Pacific.

### Before giving popular results earlier turns

* After completing a forward price layer, stably
  prefer computed values with more minimum-price
  explanations. Multiply child counts, add over
  the last application. Test also the cost of
  carrying just one bit, whether there is **any**
  other minimum-price explanation. Leave input
  reads and literals in place. No additional
  forward evaluations. The counts remain local
  to one request. They use no feedback.
* Keep the ungraded 25k learner and 10k and 100k
  deployment on training tune. Use refined lookups
  for every arm. Compare to unchanged order, a
  within-layer shuffle of the counts, reversing
  the preference, and an instrumented build with
  ordering off. Keep the original attempts and
  backward checks, check independent grades and
  compare work including the cost of ordering.
  Primary is the full count.
* Expect little change in solves given the ties.
  Require at least one point gained overall and
  improvement on 4+ at either cap, no more than
  half a point lost at the other, or at least 10%
  savings on both clocks with no solve loss.
  Require an advantage over shuffle and reversed.
  If promising, repeat in rotated order and give
  the cheaper baseline longer search, then measure
  on held-out sources with practice included.
  Prefix `kmf`. 2026-12-27 Pacific.

## Changing the order makes no difference to solves

**Leave ties alone.** All ordering rules and the
recording and plain controls solved 67.70% at
10k and 72.16% at 100k on training tune. At 4+
these were 51.33% and 61.95%. Preferring many
routes changed the attempt charge on 9.97% and
15.12% of requests but changed no submission.
Even shuffling the counts within a layer changed
programs on only 0.34% of questions. The sign of
the earlier preference signal mattered little once
we actually used it to choose what to expand.

At 10k the primary ordering used 4.47% more
deployment CPU and 3.15% more elapsed time.
At 100k it used 1.60% and 1.53% less. Single
timings. Neither reversing, shuffling nor tracking
only the presence of another derivation saved
10% on either clock. No timing repeats or held-out
transfer. The recording control reproduced the
plain solver's programs and work and every
independent grade agreed. See `launch/kmfsrc.py`,
`launch/kmfentry.py`, `launch/kmfgrid.py`,
`support-for-a-computation.log` and
`kmf-report.json`. 2026-12-27 Pacific.
