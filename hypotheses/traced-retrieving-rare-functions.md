# Can one example teach a reusable function?

## Before extraction, 2026-12-21 Pacific

[Learning a library](traced-open-search.md) rewards
subtrees seen often enough to compress the training
solutions. A long program seen only once could still be
useful on the next task. [Retrieving neighbors to adjust
prices](traced-episodic-memory.md) didn't help reliably.
Here retrieve **executable functions** learned from a
neighbor. A function can run on an argument from a
different part of the new program. The goal is to reuse
computation on previously unseen requests.

* Start with the same [verified corrected
  student](traced-counterexample-teacher.md) and traces.
  Expand learned calls, then enumerate patterns with one
  or two typed holes that would shorten the call site.
  Include subtrees, repeated arguments and patterns that
  have a single training occurrence. Exclude existing
  functions. Compile each to ordinary stack code and keep
  an index of supporting experiences. No access to program
  witnesses or test-time grades. The compression criterion
  here follows [library induction](https://arxiv.org/abs/2211.16605)
  with a different decision on when to pay for a definition.
* Try three keys. Rank by the original model's mean
  predicted log probability of the constituent operations
  or the change from their marginal log probabilities.
  Alternatively retrieve by similarity of normalized
  task features, operation predictions or a linear ridge
  kernel on features. Give a pattern credit for the
  best matching training experience or the sum over its
  supporters. Try a small support bonus. Compare with
  global support, compression, randomly reassigned
  supporters, random rankings, the ordinary model
  without new functions and a disabled implementation.
  Keep original word prices, including the original
  library. No updates on the current problem.
* On tune use at most 8 or 32 extra actions per
  request, cost 9 or 14. Include a 4-action screen if
  the branching cost dominates. Test all eligible
  patterns and the restriction to single occurrences.
  Also test patterns from strict subtrees only, and
  estimate how much actually transfers beyond original
  inputs and retrieval of complete solutions. Reserve
  10% for ordinary joins, use delayed evaluation, lifts
  and cached calls everywhere. Charge indexing in
  training and per-request retrieval in solving.
* Predict that rare calls can help on long goals but may
  return spurious initial fits. On tune at 10k and 50k
  attempts advance for a point gained at one cap with
  positive change at 4+ and at most half a point lost at
  the other cap, or 15% savings on CPU and elapsed at no
  lower score. Cover higher job costs with 25%, 50% or
  100% more search and rerun close comparisons in rotated
  order. Prefer shorter menus for near ties. To credit
  retrieval, require a gain over static and permuted
  menus. Require a single-occurrence intervention to
  credit one-shot learning. Verify source-group transfer
  by rebuilding the entire index inside each fold.
  Require positive paired intervals before registering
  dev. Count the cost of learning separately and for
  a single batch. Keep tune, dev and locked test out of
  all fitting. No world evaluation data.

The pilot source and raw evidence stay under
`checkpoints/learning-value-20261221/` in the main checkout.

## Using a new function is easier than improving a solution

Of the new index entries 75.09% occur in only one earlier
solution. Index construction from the existing traces and
student took 1.15 CPU s and 1.24 elapsed s. Use cost 9 for
the rows below. For static, look up the most common
patterns. Nearest uses Euclidean distance after the
original standardization. Parts takes the average predicted
logit of constituent words, plus a quarter log support.
Ridge adds the support examples' ridge kernel weights,
dividing by the square root of support.

| Menu | Tune 10k | 4+ | Tune 50k | 4+ | Correct and uses menu at 50k |
|---|---:|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% | — |
| Static, 8 | 70.45% | 56.64% | 73.20% | 62.83% | 1.03% |
| Parts, 8 | 71.82% | 60.18% | 74.57% | 66.37% | 8.93% |
| Nearest, 8 | 71.48% | 60.18% | 74.91% | 67.26% | 9.97% |
| Ridge, 32 | 69.42% | 56.64% | 72.85% | 62.83% | 19.59% |

At 50k the nearest menu newly solves 1.37% and loses
0.34%. All new solves use a retrieved function **inside**
a larger computation on shown input sets different from
those that supported it. On 0.69% it uses a function that
occurred once. The larger ridge menu also newly solves
1.37% but loses 2.41%, despite much higher call rates.
These are associations. To test causality we need the
single-use, internal-function and scrambled controls.

The best at 10k across all screens scores 71.82%. At 50k
the nearest menu costs 11.88% more CPU and 16.70% more
elapsed in this order. Reordering and longer controls
are necessary. The disabled index reproduces all grades,
programs and attempt charges. Every regrade agreed.

See `launch/{tail-ta.sh,taildict.py,tailrun.py,tdcounts.py}`,
`tdt-index.npz`, `tdt-index.monotonic.json`,
`ta{10,50}-proof.json`, `audit-ta{10,50}.json` and
`ta-usage.json` in the same checkpoint directory.

## Fewer calls match the wider menu on tune, 2026-12-25 Pacific

The nearest menu at width 4 matches width 8, reaching
71.48% at 10k and **74.91% at 50k**. At 50k the control
gets 73.88%, a +1.03 point difference, with +2.65 at 4+.
That clears the equal-attempt screen. The lead shrinks
to +0.34 when giving ordinary search 50% more attempts.
At 10k it trails the double-budget control by 1.37 points.

* At width 8 all gains at 50k use a retrieved function within
  a larger solution. The rate of new solves is 1.37% against
  losses of 0.34%. Successful programs using a retrieved
  function account for 9.97% of all problems. Restricting
  to patterns seen only once yields 74.57% at 50k, and
  70.79% at 10k. Restricting to patterns seen only below
  the root yields 73.88% and 70.79%. Permuting which
  tasks supplied the functions gives 73.54% and 71.13%.
* At width 4 the 50k solver calls use 5.2% less CPU, but the
  whole deployment uses 1.39% more CPU and 7.73% more elapsed,
  even before charging index construction. These are short jobs.
  Recheck at width 4 with static, shuffled, single occurrence,
  repeated occurrence and strict subtree controls. Include
  both orders and enough ordinary search to cover both clocks.
  Rebuild the width 4 index on each excluded split to check
  transfer. Until then treat this as a tune result.

All returns independently verified. See `launch/planned-tail-tb.sh`,
`launch/{tdcounts.py,hctab.py}`, `tb{10,50}-proof.json`,
`tb-paid.json`, `tb-usage.json` and `audit-tb{10,50}.json`.

## Repeating the small menu on tune

Median deployment cost for the closest four at 50k is
0.41% above ordinary search on CPU and 7.82% above it
on elapsed. The gain over ordinary search is +1.03 points
[0.00, 3.19]. Choosing by global frequency ties ordinary
search. Permuting the links to earlier solutions gives
73.54% vs 74.91% for retrieval. Using only patterns seen
once gets 74.23%, the same as using only those seen more
often. There is no clear evidence for one-shot learning.

Giving ordinary search 50% more attempts covers both
deployment clocks and leaves +0.34 points [−1.45, 2.86].
At 10k, doubling ordinary search leaves −1.37 [−3.56,
0.71]. Charging for building the index, even doubling
ordinary search does not cover elapsed at either limit.
All common runs produced identical search trajectories
and independently verified grades. See
`launch/{tail-repeat-tc.sh,hctab.py}`, `tc-paid.json`,
`tc{0,1}b{10,50}-proof.json` and `tdt-index.monotonic.json`.

### Charging for retrieval once on excluded requests

Keep the planned excluded-source check, with width four
at price nine. Include frequency, a shuffle, the two
frequency restrictions and the strict subtree controls.
At 10k and 50k, try the original limit, 25%, 50% and
100% more for ordinary search. Double further until both
clocks cover building the index plus using it once on
the primary arm. Both sides already use the same fitted
student, so the common fitting bill cancels. Check the
deployment-only reading separately. Expect a small positive
change at equal attempts at 50k to reverse once paying
for the lookup table. Keep the original comparisons and
criteria for a genuine gain. Evidence prefix `to`.

## The small menu loses its advantage when we pay for it

![Retrieval compared with longer search](../reports/learning-value-20261221/retrieval-cost.png)

**Keep the existing vocabulary.** Adding four functions
from related requests helps at 10k but does less than a
longer search. At 50k it changes the solution on some
requests with almost no net effect. These are excluded
training groups with the corrected student fixed.

| Source of extra functions | 10k | 4+ | 50k | 4+ |
| --- | ---: | ---: | ---: | ---: |
| None | 71.94% | 54.63% | 75.69% | 60.96% |
| Neighbors | 72.43% | 55.76% | 75.74% | 61.52% |
| Global frequency | 71.94% | 54.92% | 75.55% | 60.81% |
| Shuffled neighbors | 71.99% | 54.49% | 75.55% | 60.67% |
| Only seen once | 72.14% | 55.48% | 75.45% | 60.96% |
| Only seen repeatedly | 72.33% | 55.48% | 75.74% | 61.66% |

* At 10k the gain is 0.49 points [0.05, 0.94]. At
  50k it is 0.05 [−0.39, 0.49]. Retrieved operations
  occur on correct paths on 7.11% and 7.50% of all
  questions. At 50k the solver gains a correct answer
  using a once-seen function on 0.24% of all requests.
  Usage overstates the net advantage. Restricting the
  menu to strict subtrees does not improve either rate
  over ordinary retrieval.
* The first larger caps covering **deployment only**
  are 20k and 62.5k. Including the index once pushes
  them to 80k and 100k. That last comparison gives
  75.74% vs 76.38% [change −1.22 to −0.10 points].
  Crossing both thresholds can give a much more
  expensive control, especially on the shortest job.
  Even at 15k the ordinary solver uses 0.29% less CPU
  and 29.15% less elapsed time than indexing and using
  retrieval at 10k. It reaches 73.21% [retrieval minus
  ordinary −1.46 to −0.15 points].

All jobs are complete and independently graded. Indexes
use the training complements and exclude the groups
being scored. No dev or locked test. See
`launch/{tail-folds-to.sh,pay-for-tail-to.sh,tocheck.py,tailrun.py,taildict.py}`,
`to10-read.json`, `to50-read.json`, `audit-to*.json`
and `launch/plot-retrieval-cost.py`. 2026-12-26 Pacific.

## Before testing whether a single demonstration paid for its place

A [bonus in library selection](traced-first-prices.md#the-split-bonus-behaves-like-independent-noise)
gave almost a fifth of the library to
patterns from just one verified request.
Unlike the [earlier lookup](#the-small-menu-loses-its-advantage-when-we-pay-for-it)
every request now sees the same vocabulary.
Did a single demonstration buy a useful
new operation, or mostly change how other
calls were learned?

* Reuse that 100k practice, 96 slots and
  PCG with the same stopping rule and solver
  at 100k and 200k on excluded sources.
  Reproduce the deterministic bonus and
  pooled controls. Remove definitions
  supported by just one request from the
  bonus menu at deployment only. Keep all
  remaining prices identical including the
  original normalization. Also remove these
  definitions before compression and fit.
  In that case compare leaving the slots
  empty, restoring those calls at fixed
  price 13 or filling from the next repeated
  patterns in the bonus ranking and refitting.
* Add the single-demonstration functions
  to the pooled menu and refit at the wider
  capacity. As a capacity control add the
  same number of next-ranked pooled patterns
  with repeated use. Check eligibility and
  training counts, menu sizes, assignments,
  prices and grade independently. Track gains
  and losses against removing at deployment.
  Look for the new call in longer solutions
  with at least one more non-copy operation.
* Expect little marginal solve gain from
  these rare calls at fixed prices. Credit
  executing one-shot functions only for a
  positive lower 95% source-paired bound
  against removing them at deployment. For
  timing require at least half a point gain
  with a positive lower bound over pooled
  selection and the corresponding repeated
  control, higher 4+, at most half a point
  more wrong and at most 5% more executions.
  Pair budgets within source. No dev or
  locked test. Prefix `d28oe`.
  2026-12-30 Pacific.

## Executing the rare functions made little difference

![Learned from one demonstration](../reports/learning-value-20261221/what-rare-calls-contribute.png)

**Keep ordinary selection.** Giving each
pattern [one extra use](traced-first-prices.md#the-split-bonus-behaves-like-independent-noise)
then hiding the single-request functions at
deployment lost only 0.10 solve points
[−0.12, +0.32]. At a wider capacity, adding
these functions beat adding repeated patterns
by 0.75 points [+0.20, +1.33]. But it led
the original library by an uncertain 0.34
[−0.10, +0.81] and trailed it on 4+.

| Selection and use | Solved | 4+ solved | Wrong | VM calls |
|---|---:|---:|---:|---:|
| Ordinary | 76.94% | 63.97% | 18.14% | reference |
| One extra use | 77.42% | 63.62% | 17.78% | −0.20% |
| Hide rare functions after fitting | 77.33% | 63.76% | 17.92% | −0.86% |
| Remove before fitting | 77.33% | **64.33%** | 17.95% | −1.90% |
| Restore at fixed price | 77.25% | 64.19% | 17.90% | +3.52% |
| Refill with repeated patterns | 76.86% | 64.04% | 18.31% | −1.29% |
| Wider, add rare functions | 77.28% | 63.48% | **17.71%** | +1.70% |
| Wider, add repeated patterns | 76.52% | 62.50% | 18.63% | +1.84% |

* Opening the rare calls after fitting
  changed a miss to a success on 0.22% of
  requests and lost a success on 0.12%.
  A rare call appeared beside another
  non-copy operation in 77.78% of these
  wins. That is 0.17% of all requests.
  With a fixed price, restoring the calls
  after excluding them from fitting changed
  solves by −0.07 points [−0.27, +0.15].
* Among wider libraries the one with rare
  calls made fewer mistakes by 0.93 points
  [0.35, 1.52]. Only 6.78% of wins against
  widening with repeated patterns showed a
  rare function in the recorded actions.
  Changing the vocabulary also affects
  training and search order. That comparison
  cannot isolate direct execution. Neither
  wider menu justified a timing run.
* Verified the same normalizer and prices
  under removal, retained the prior fitting
  assignments, reproduced the controls and
  checked grades separately. The terminal
  watcher ended early. The capped service
  finished all audits. Intervals pair by
  generating source at 95%, averaging 100k
  and 200k. No dev or test. Registration
  `08add9e8`. In `checkpoints/learning-value-20261221/`
  see `d28oe-results.json`, `d28oe.log`,
  `d28oe-cells.log` and `launch/d28oegrid.py`.
  2026-12-30 Pacific.
