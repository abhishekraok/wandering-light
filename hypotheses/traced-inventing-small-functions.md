# How much of a program must a learner understand to reuse it?

## Before restricting the form of new functions

Registered 2026-12-26 Pacific. [Learning functions after
practice](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
buys 1.22 points at the same experience. Could the solver
just turn each answer into a function? Is it enough to
notice that two operations occur together? This is related
to [Re-pair for trees](https://arxiv.org/abs/1007.5406).
Here we count adjacent operations once per submitted
program. We do no recursive grammar rewriting. Unlike
the [earlier pair experiment](traced-fragment-search.md#do-pairs-of-operations-transfer-as-reusable-words)
the solver will learn when to use each shortcut, with
no externally tested training labels.

Use the same excluded training sources, visible-only
25k practice, equal initial costs, learned backward rules,
ridge updates and doubling schedule. Make the inventions
callable only at deployment. This fixes the experience.
Compare the following extraction rules.

* **Answers**. Replace references to the original inputs
  with arguments, respecting repeated references. Keep the
  rest of the entire answer.
* **Subtrees**. Do this for each intermediate result too.
* **Local**. Keep just a parent and one child operation.
  Replace all outgoing branches by arguments, tying
  together identical branches of the same type. Include
  a single operation on the same argument twice. Each
  node and each edge offers at most one candidate.
* **Full**. The existing search over [patterns with
  holes](../experiments/traced_fragments/library.py).
  **Prices**. No new actions at all.

Keep the same arity, size, bounded counting table,
estimated savings and price rule in every library.
Do not pad a short menu. Check the restricted rules
against filtering the original enumeration at each
example. Check trajectories, updates and baseline
models against the earlier comparison. Report the
share of candidate events, peak counter storage,
exported definitions shared with full and use in
solutions. Distinguish numeric state from total memory.

**Prediction.** Local captures at least 75% of the
gain over prices. Whole answers retain less than half.
The primary measurement is a 100k deployment after
independent fresh practice by each rule. Sum across
folds and use the median across the same presentation
orders. Include projection, discovery, training, search
and grading. When a restricted learner costs more,
also give prices and full 10%, 25%, 50%, 100% then
doubling extra search until both CPU and elapsed are
covered. Report effects at equal caps too. Rotate
launches. Use paired 95% intervals by generating source,
keeping all orders together. Compare gains and losses
on 4+ and wrong answers as well as overall solves.

Prefer a simpler rule if its gain over prices remains
positive at the lower bound and its lower bound against
full is above −0.50 points at covered costs. Require
at least 25% fewer candidate events with no more than
5% extra total time on either clock at equal attempts.
Distinguish a point estimate retaining 75% from a
positive lower bound on the difference from that target.
These are mechanistic checks on training sources.
No dev selection. No locked test. Evidence prefix
`twig` in `checkpoints/learning-value-20261221/`.

## What makes a function worth learning?

Registered 2026-12-26 Pacific. A function can chain
operations, choose an argument once for all future calls,
or use the same argument in different places. For example
`x + x` is one operation but the caller has to produce
only one value. This might help explain why [unary chains
proved disappointing](search-learning-across-machines.md#invented-functions-cost-more-opportunities-on-typed-lists).
The [earlier sharing test](traced-sharing-within-programs.md)
discounted individual calculations after functions had
already absorbed many repeated terms. In inspecting
an early fold of the replay audit I saw examples of
doubling an intermediate, halving a sum and filtering
before summing. This follow-up is exploratory.

* Take the full [delayed libraries](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  from each fold and order. Divide definitions into three
  disjoint groups. Assign a pattern with any repeated
  argument to **reuse**. Of the rest, assign any pattern
  containing a nullary operation to **fixed**. This
  includes constructing constants, such as binding the
  divisor in `x / 2`. The rest are **composition**,
  including any ordinary chain. Here these names describe
  the inside of one learned definition, independent of
  how it is later used.
* Evaluate all combinations of these groups on the
  excluded sources at 100k. Do not replace removed
  functions. Recreate the prices from the same sufficient
  statistics on exactly the available menu. Check that
  all functions and no functions reproduce the original
  two estimates and searches on identical experience.
  Check each returned program independently. Report
  deployment CPU and elapsed across rotated launches.
  This is an explanation of the existing result at
  equal limits. It does not estimate the savings from
  training a restricted learner.
* Compute each group's [Shapley contribution](https://arxiv.org/abs/1705.07874),
  its incremental solve gain averaged over all possible
  orders for turning on the groups. Check the sum,
  the gain in isolation, the loss when removed last,
  and the share of definitions and successful calls.
  Combine presentation orders within each request.
  Bootstrap 95% intervals by generating source.
* Expect **reuse plus fixed** to contribute more
  than half the gain. Require a positive lower bound
  on the excess over half before concluding this
  contribution dominates. Report each contribution
  separately. Groups can differ in size, demand and
  applicability, so this cannot establish intrinsic
  merit or explain a cross-machine difference by
  itself. No tuning or dev. Prefix `bind` in the same
  evidence directory.

## Adjacent operations retain much of the gain

![Learning from whole answers, subtrees and adjacent operations at the same search budget](../reports/learning-value-20261221/parts-of-answers.png)

**Look inside the answer.** Adjacent operations and
repeated arguments retain **86.67%** of the measured
advantage of full pattern search over learning prices.
Turning whole answers into calls retains just 14.67%.
The local rule uses 56.29% less numeric state for
candidate tracking, but misses the criterion for
replacing full pattern search.

| Source of functions | Solve | 4+ | Wrong | Gain kept | Candidate events | Peak state |
|---|---:|---:|---:|---:|---:|---:|
| Prices alone | 73.79% | 58.29% | 19.14% | — | — | — |
| Whole answers | 73.97% | 58.38% | 18.95% | 14.67% | 32.63% | 43.06% |
| Complete subtrees | 74.61% | 59.41% | 18.35% | 66.67% | 52.79% | 59.18% |
| Local | 74.85% | 59.55% | 17.99% | 86.67% | 59.40% | 43.71% |
| Full | 75.01% | 59.97% | 17.96% | 100.00% | 100.00% | 100.00% |

All methods saw the same requests and programs on
training folds at 25k and had 100k to solve requests
from excluded sources. The last columns are relative
to full. Count a candidate once per submission. Peak
state compares the sum of per-fit peak numeric bytes
in the candidate tables. It excludes the primitive
learner, pattern keys and process overhead. The bound
on capacity was the same.

* Local gains **1.06 points** [0.44, 1.69] over prices.
  Every order improves (+0.78, +1.51, +0.88) at lower
  CPU and elapsed (median savings 1.56%, 0.97%).
  The excess over 75% of the full gain is +0.14
  [−0.18, 0.45]. Compared to full the difference
  is −0.16 [−0.51, 0.15]. Local spends 0.23% more CPU
  and 0.15% less elapsed overall. At first covering
  cost, giving full 110k yields 75.19%, a gap of
  −0.34 [−0.70, −0.02]. No material time saving.
* Local beats whole answers by +0.88 [0.27, 1.51].
  Giving the learner all complete subtrees instead
  of just the root already gains +0.63 [0.21, 1.07].
  At 110k the price baseline covers both complete
  subtree methods, scoring 73.88%. Whole answers
  gain +0.10 [−0.40, 0.60], complete subtrees +0.73
  [0.11, 1.36]. Full at 125k covers both at 75.29%.
* Menu sizes differ. Whole answers, complete
  subtrees and local export 42.48%, 84.72% and
  99.65% as many definitions as full. They recover
  32.18%, 60.07% and 73.03% of full's definitions.
  On correct submissions 14.77%, 29.14%, 41.19%
  and 38.46% use a new call respectively, including
  full last. Popularity alone does not predict which
  library solves more problems.

All restricted candidate sets matched the independent
filtered enumeration. Practice paths, fits and the
original deployments reproduced exactly. Independent
grading agreed on every returned program. Paired 95% intervals
resample generating sources with orders together.
No dev. See `launch/{twig.py,twig_test.py,twigrun.py,twigverify.py,twigtest.py,plot-parts-of-answers.py}`,
`twig-preflight.log`, `parts-twig.log`,
`twig-verified.json` and `audit-twig*.json`.
2026-12-26 Pacific.

## Can small steps build up to bigger inventions?

Registered 2026-12-26 Pacific. Single-level pairs already
[recoup much of the gain](#adjacent-operations-retain-much-of-the-gain).
The deployed solver can use the new functions in
larger programs. The learner still expands calls before
looking for new functions. What if it can also **learn
a function of a function** one edge at a time?

* Keep the visible-only 25k training and 100k deployment
  protocol. Now make the growing menu available during
  practice. Test **expanded** (the same local rule applied
  after expanding calls), **surface** (look for adjacent
  operations before expansion, including learned ones)
  and **union** (both sets). For surface and union also
  count a previous definition once when it is used in
  the submitted path. Keep the repeated-argument case
  at both levels. Count each resulting pattern at most
  once per submission.
* Substitute old definitions immediately into the new
  body, binding by hole index. Preserve the order of
  arguments. A pattern key contains only primitives,
  typed arguments and their occurrences. Discard a
  pattern over the same eight-token limit, including
  argument occurrences. This keeps a function valid
  when a parent retires or its local ID changes.
  Update primitive prices on the same expanded
  submitted actions under every rule.
* Check construction on synthetic examples and against
  independently expanding concrete bindings. First look
  at the original growing learner's training submissions
  to see whether the new rule offers any eligible
  compositions at all. Check how many definitions would
  survive selection by the existing compression score.
  This is only a diagnostic because those traces used
  full induction. If none survive, compare just the
  growing local, full and price learners. Otherwise run
  all three local versions.
* Primary comparison is union against expanded at
  equal and covered cost. I expect some larger learned
  definitions but only a small solve gain. Compare
  surface separately, and include full induction and
  price-only as before. Use fresh processes and verify
  the two references against the earlier trajectories,
  learned arrays and deployments. Include all preparation
  and learning costs. Rotate launches and use the
  median of order totals. Give cheaper controls 10%,
  25%, 50%, 100% and then doubling extra search until
  both clocks cover the target.
* Use source-paired 95% intervals. Credit the extra
  step for an improvement only if the lower bound
  beats expanded at covered cost and 4+ improves.
  For replacing full, keep the earlier half-point
  margin, positive lower bound over prices and 5%
  cost tolerance. For a storage claim require at least
  25% less peak numeric candidate state than full.
  Report how often the exported operations really
  contain more than two primitives and appear on new
  correct paths. No dev or locked test. Evidence prefix
  `layer`.

## Repeated arguments and constants account for most of the gain

![Contributions of three groups of functions on all and longer requests](../reports/learning-value-20261221/arguments.png)

**A shortcut can remove a decision about arguments.**
For instance, learning `double(x) = x + x` lets the solver
choose a single value and immediately get its double.
Functions that repeat an argument or supply a constant
make up 51.27% of definitions and 53.76% of calls on
correct answers. **They contribute 80.67% of the solve
gain** on excluded sources, +0.98 points [0.47, 1.52]
out of +1.22 [0.58, 1.88]. The excess over half is
+0.37 [0.03, 0.72], positive in every order.

| Inside a function | Library share | Correct calls | Only group, points | Added last | Average over orders, points [95%] | On 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Repeated argument | 22.80% | 21.92% | +0.55 | +0.63 | +0.58 [0.21, 0.99] | +0.63 [0.02, 1.38] |
| Fixed value, no repeats | 28.47% | 31.84% | +0.39 | +0.42 | +0.40 [0.06, 0.76] | +0.12 [−0.44, 0.72] |
| Composition alone | 48.73% | 46.24% | +0.13 | +0.36 | +0.24 [−0.17, 0.66] | +0.94 [0.07, 1.83] |

**Keep ordinary composition for longer problems.**
It has the largest point estimate at 4+. In that band
the first two groups together contribute +0.75
[−0.10, 1.66] of +1.69 [0.52, 2.89]. Their excess
over half is −0.09 [−0.74, 0.56]. This leaves the
relative ranking uncertain. Differences in library
size and opportunity for use also limit interpretation.
The result supports learning both argument choices
and sequences. It does not identify what would help
a different machine.

| Available groups | Solve | Wrong | Deployment CPU | Elapsed |
|---|---:|---:|---:|---:|
| Prices only | 73.79% | 19.14% | — | — |
| Repeated | 74.35% | 18.70% | −0.26% | +0.22% |
| Fixed | 74.18% | 18.77% | −4.24% | −4.54% |
| Composition | 73.92% | 18.98% | +2.01% | +2.11% |
| Repeated and fixed | 74.65% | 18.25% | −4.86% | −3.55% |
| Repeated and composition | 74.59% | 18.33% | +2.55% | +2.26% |
| Fixed and composition | 74.38% | 18.38% | −1.60% | −1.71% |
| All | 75.01% | 17.96% | −1.97% | −1.07% |

Every comparison uses identical ungraded practice
answers and 100k deployment. Each menu receives its
own prices from the same statistics. CPU and elapsed
are relative to deploying prices alone. Neither
represents a training saving. The contributions sum
to the observed difference for each request before
resampling sources.

The first checker expected the optional `shown` field
on unanswered requests. Resumed from the completed
cell and compared the entire row except timings.
Original price-only and full deployments matched.
All array comparisons and independent grades passed.
Training folds only. See `bind-results.json`,
`launch/{bindtree.py,plot-arguments.py}`, `bind-preflight.log`,
`classify-bind.log`, `classify-bind-verified.log`
and `audit-bind*.json` in `checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.

## Is it enough to learn functions of one argument?

Registered 2026-12-26 Pacific. Shortening a computation
and reducing its number of inputs are different ways
to help search. `abs(inc(x))` shortens a chain.
`add(x,x)` removes a choice, and so does `div(x,2)`.
In a preliminary look at the full delayed libraries
the simplest one-operation repeats and single constant
bindings made up 2.31% and 19.91% of definitions.
Longer expressions also contain repeats. One argument
would let the learner generalize whole computations
while avoiding new pairwise branches. On the
[typed machine](search-learning-across-machines.md#invented-functions-cost-more-opportunities-on-typed-lists)
only chains were available, and those hurt.

* Use the same 25k ungraded delayed practice and
  100k deployment. **Unary** learns functions of a
  single input-dependent subtree. A copy of an input
  counts. A closed expression with no reads does
  not qualify as the argument. Require one typed
  argument even when it occurs more than once. Use
  the same compression rule and body limit. A binary
  operation can now appear only by fixing a value
  or by using the same argument on both sides,
  possibly through different transformations.
* Track the possible arguments at each node from
  the bottom up. Closed children stay unchanged.
  When both children depend on the inputs, keep
  their common possible arguments. Also allow any
  input-dependent child to stand for itself, as a
  single parameter. Check that this gives exactly
  the filtered exhaustive candidates on every
  training submission.
* Compare **reduce** (unary functions containing a
  binary operation), **chain** (unary functions
  without one), their union **unary**, full and
  price-only. Match the shared trajectories and
  controls to the earlier evidence. Recompute all
  prices from the same statistics for each available
  library. Check numerical policy arrays and replay
  grades independently. Use every training fold and
  presentation order. No dev or test.
* Expect reduce to beat chain and contribute most
  of the unary solve gain when averaging over both
  orders for enabling the groups. That contribution
  exceeds half exactly when reduce beats chain.
  Require a positive lower bound
  against chain at equal and covered cost. The sizes
  and opportunities for use may differ. This compares
  two learning procedures, it cannot establish how
  much a single extra function would help.
* Prefer unary to full for simplicity if the lower
  bound against full is above −0.50 points, positive
  over prices, 4+ improves over prices, peak numerical
  candidate state falls at least 25% and neither
  full-job clock rises over 5% at equal attempts.
  Use paired 95% intervals by generating source.
  Count all costs from preparing requests through
  practice, deployment and grading. Use medians of
  totals across orders and rotate launches. When
  comparing a restricted learner with full or prices,
  or reduce with chain, give the baseline 10%, 25%,
  50%, 100% then doubling more search until it covers
  both clocks. Also report cumulative candidate events
  and the share of correct paths using an invention.
  Evidence prefix `solo` in the same directory.

## Pairing earlier inventions matches full induction within half a point

![Solves, larger calls and peak state for learning in steps](../reports/learning-value-20261221/building-on-inventions.png)

**An invention can become part of the next one.** For
example, the learner made `half(x) = div(x,2)`. It used
`half(sum(xs))` in practice, then made the combination a
single operation. On new requests it called that operation
after taking absolute values, sometimes adding one to the
result. The second operation still worked after the local
number for `half` changed. Its body uses primitive operations.

The simplest successful rule, **as written**, reads
adjacent operations in the submitted program before
expanding earlier inventions. It reaches **75.26%**
against 75.13% for full induction, +0.13 points
[−0.26, 0.52]. It meets the registered replacement
and peak storage criteria. Evidence for improving
solves by building on previous inventions is weaker.

| Which operations are adjacent? | Solve | 4+ | Wrong | Larger functions | Used on correct paths | Peak candidate state |
|---|---:|---:|---:|---:|---:|---:|
| After expansion | 74.83% | 59.50% | 17.91% | 0.00% | 0.00% | 42.43% |
| As written | 75.26% | 60.16% | 17.73% | 18.44% | 4.79% | 48.53% |
| Union | 75.04% | 59.60% | 17.75% | 15.05% | 4.09% | 51.92% |
| Full induction | 75.13% | 60.11% | 17.65% | 37.50% | 8.06% | 100.00% |
| Prices only | 73.79% | 58.29% | 19.14% | — | — | — |

Larger means more than two primitive operations.
The next column is the fraction of correct submissions
using such a function. With the as-written rule, 40.30%
of correct paths use some learned function, and 10.58%
of calls on correct paths use a larger one. A replay
on the earlier full learner had already shown that
these candidates can survive selection. The table uses
fresh practice and deployment for each learner.

* **Primary comparison.** Against expansion the union
  adds 0.21 points [−0.13, 0.57] at 100k, and 0.11
  [−0.24, 0.48] against 110k to cover both clocks,
  tying 4+. The union passes the replacement test
  against full, −0.08 [−0.43, 0.25]. Expansion alone
  misses it at −0.29 [−0.78, 0.16].
* As written gains 0.42 [0.06, 0.80] against expansion
  at equal limits. The gain falls to 0.32
  [−0.05, 0.70] at covered cost. It gains 1.46
  [0.73, 2.19] over prices, with 2.08% lower CPU and
  1.35% lower elapsed. Against full its changes by
  order are +0.24, −0.05 and +0.19 points, with
  0.05% less CPU and 0.27% less elapsed on medians.
  It costs slightly more in some orders. No speed claim.
* **Peak differs from final size.** As written
  processes 55.82% of the candidate events and uses
  51.47% less peak numeric candidate state than full.
  Including the common price statistics, peak falls
  40.82%. At the final update those combined statistics
  occupy **18.31% more**. The full learner periodically
  discards entries when the table fills. These are
  sums of per-run peaks after submissions, excluding
  object overhead. All have the same capacity.

Training sources only. Practice at 25k followed by
deployment at 100k unless noted. Replayed all submitted
programs through an independent candidate constructor,
checked learned arrays, recovered the previous full and
price controls and independently graded deployments.
Intervals resample sources with orders together. In
`checkpoints/learning-value-20261221/` see
`launch/{layer.py,layer_test.py,layerdiag.py,layerrun.py,layerverify.py,layertest.py,layerstate.py,plot-building-on-inventions.py}`,
`layer-potential.json`, `layer-verified.json`,
`layer-state.json`, `make-larger-layer.log` and `audit-layer*.json`.
For the example see `layer00-surface.json`, `layer00-surface.rows.jsonl`
and `layer00b100000-surface.rows.jsonl`. The earlier operation
is `learn-11` and then `learn-8`, the later one `learn-60`.
2026-12-26 Pacific.

## What if capacity actually shrinks?

Registered 2026-12-26 Pacific. The as-written learner
hit a lower peak. Its last estimate was larger. Test
a **hard limit** rather than counting on light demand.
The [previous small-table experiment](streaming-function-discovery.md#transfer-with-actual-evictions)
saw some loss with the standard estimator.

* Give the as-written rule space for four candidates per
  callable function, down from sixteen. Keep 96 callable
  functions. Include full induction at both capacities,
  the original as-written learner, and price-only.
  Compare at the same ungraded 25k practice and 100k
  deployment budgets as before. Recompute everything,
  checking the original versions against the earlier
  runs. Verify candidate sets, every update, prices,
  decisions and deployments. Record final and peak
  total numeric statistics, table sweeps and average
  size of the exported library. Report changes on
  longer requests and errors.
* Primary prediction is that local induction preserves
  more solves than full induction when space is tight.
  Test the difference of changes with source-paired
  95% intervals. Require its lower bound to be positive
  and an advantage over equally small full induction
  at covered cost before attributing a benefit to the
  rule. A hard limit can help both.
* For replacing the original full learner require at
  least 25% lower peak **and** final numeric state and
  no more than 5% extra CPU and elapsed time at equal
  limits. At covered cost require a solve lower bound
  above −0.50 points against the original full learner,
  positive over prices, and better 4+ than prices. Apply
  the same standards to small full induction. Sum costs
  through deployment and grading within each order and
  take medians. Give cheaper controls 10%, 25%, 50%,
  100% then doubling more search until both clocks
  cover the new learner. No dev or test. Prefix
  `small` in the same evidence directory.

## One argument costs less memory but misses the replacement test

![Effect of combining chains and calls with a fixed or repeated argument](../reports/learning-value-20261221/one-argument.png)

**Keep the full learner.** At equal limits unary
keeps 82.67% of the gain with **51.84% less peak
numerical state** in the candidate table. The paired
change against full is −0.21 points [−0.61, 0.16].
At 110k full covers both total clocks in every
order and scores 75.19% vs 74.80%, a loss for unary
of 0.39 points [0.03, 0.79]. Against 110k prices
at 73.88%, unary gains 0.93 points [0.24, 1.62]
and saves 3.11% CPU and 2.49% elapsed.

| Learner at 100k | Solve | 4+ | Wrong | Events vs full | Peak vs full | Definitions vs full | Used on correct paths |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prices only | 73.79% | 58.29% | 19.14% | — | — | — | — |
| Chain | 73.79% | 58.52% | 19.14% | 18.81% | 16.52% | 28.94% | 13.11% |
| Reduce | 74.31% | 58.66% | 18.53% | 31.35% | 31.64% | 69.56% | 24.84% |
| Unary | 74.80% | 59.64% | 18.10% | 50.16% | 48.16% | 96.06% | 35.16% |
| Full | 75.01% | 59.97% | 17.96% | 100.00% | 100.00% | 100.00% | 38.46% |

* Binary operations with a fixed or repeated argument
  account for 75.81% of the unary gain on the point
  estimate. Averaging over enabling orders gives +0.76
  points [0.15, 1.38] from those operations and +0.24
  [−0.11, 0.62] from chains. Reduce leads chain by
  0.52 points [−0.20, 1.26] at both equal and
  covered cost, missing the positive bound.
* **A possible interaction.** Chains alone add 0.00
  points [−0.44, 0.44] to prices. Adding them to
  reduce gives +0.49 [0.13, 0.86]. The difference
  between the two effects is +0.49 [0.13, 0.85]
  overall and +0.75 [0.05, 1.46] on 4+. This
  comparison was chosen after reading the results.
  The menu, frequency normalization and retained
  definitions can change together. This does not
  establish that chaining these two kinds of call
  on the same path causes the gain.
* Peak measures numerical candidate state summed over
  fits. The full job at equal limits cost 1.61% more
  CPU and 1.19% more elapsed for unary than full.
  Only 66.14% of unary definitions appear in full.
  All trajectories, candidate sets against exhaustive
  filtering, arrays, controls and grades checked.

See `launch/{singlearg.py,singleargverify.py,singleargtest.py,soloadd.py}`,
`one-argument.log`, `solo-verified.json`,
`solo-interaction.json`, `audit-solo*.json` and
`launch/plot-one-argument.py` in
`checkpoints/learning-value-20261221/`. Training
sources only, 2026-12-26 Pacific.

## Pairing neighbors passes the smaller memory test

![Effect of constraining the number of candidates](../reports/learning-value-20261221/smaller-invention-table.png)

**At a quarter of the capacity, pairing neighbors
matches the original within half a point.** On
excluded training sources it reaches 75.22% against
75.13% for full induction, +0.10 points [−0.29, 0.49].
Peak numerical state falls 59.46% and final state
26.33%. Against prices alone the gain is +1.43 points
[0.71, 2.16], from 58.29% to 59.97% at 4+. Both total
clocks are lower in every order against prices.

| Rule | Capacity | Solve | 4+ | Wrong | Peak MiB | Final MiB | Export filled | Sweeps per fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 16× | 75.13% | 60.11% | 17.65% | 2.96 | 1.48 | 100.00% | 1.00 |
| Neighbors | 16× | 75.26% | 60.16% | 17.73% | 1.75 | 1.75 | 97.92% | 0.00 |
| Full | 4× | 74.95% | 59.78% | 17.89% | 1.20 | 0.98 | 64.24% | 6.11 |
| Neighbors | 4× | 75.22% | 59.97% | 17.78% | 1.20 | 1.09 | 86.46% | 2.22 |

* **The primary interaction is uncertain.** Shrinking
  the table costs 0.03 points for neighbors and 0.18
  for full. The difference is +0.15 [−0.21, 0.49].
  At 4× the rule difference is +0.28 [−0.08, 0.64],
  also uncertain. Small full misses the replacement
  test with −0.18 [−0.52, 0.16] at 100k and −0.29
  [−0.64, 0.05] against 110k original. The table
  limit alone explains nearly all of the peak savings.
* On both clocks 100k covers small neighbors against
  the original on medians. It uses 0.33% less CPU and
  0.69% less elapsed. One order costs 0.55% more CPU
  and 0.25% more elapsed. As a sensitivity check,
  giving the original 110k changes the gap to −0.02
  [−0.41, 0.38]. Against the larger neighbor learner
  at 110k the change is −0.13 [−0.33, 0.07].
* Capacity measures table slots per callable function.
  MiB are average numerical statistics per fit, including
  the base price learner. They exclude keys, programs,
  container overhead and the search process. A sweep
  decrements all votes and evicts entries that reach
  zero. Fewer sweeps let more functions reach the
  threshold for export. With small neighbors, 38.42%
  of correct paths use an invention and 4.38% use
  one with more than two operations.

The first driver only accepted the old capacity and
stopped before any submission. Preserved it in
`initial-small/`, allowed both limits and ran again.
Verified the earlier controls, updates, candidate
construction, saved arrays, deployments and grades.
See `launch/{smallclock.py,smallrun.py,tighttest.py,tightverify.py,smallsens.py}`,
`smaller-table-retry.log`, `small-verified.json`,
`small-sensitivity.json`, `audit-small*.json` and
`launch/plot-smaller-invention-table.py` in the same
directory. 2026-12-26 Pacific.

### Frozen memory comparison on traced dev

Use the passing 4× neighbor rule unmodified, the
4× full induction control, the original 16× full
learner and prices alone. Keep all methods from
[practice on visible requests](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
including the same 25k practice, 100k deployment,
discovered joins, lazy evaluation, training orders, separate
processes and paired source intervals. No adaptation
on dev. No locked test. Confirm the previously
published controls and grade independently.

Predict at least 25% lower peak and final numerical
statistics than 16× full induction, no increase above
5% on either clock at equal attempts and at most half
a point lost on dev. Use the first 100k, 110k, 125k,
150k, 200k or higher doubling limit that covers both
median costs for full and price-only controls. Include
110k full as a sensitivity check and report coverage
by order. Require the paired lower bound against
full to exceed −0.50 points at covered cost to claim
a match. Also compare to 4× full before crediting
the neighbor rule specifically. If final storage
depends on the timing of sweeps, separate that
finding from the hard bound on peak memory. Prefix
`smd` in the same directory.

## Capacity saves memory on dev but the accuracy test is inconclusive

![Capacity, memory and traced dev](../reports/learning-value-20261221/smaller-invention-dev.png)

The smaller neighbor learner used **59.38% less peak**
and **53.45% less final** numerical state than original
full induction. It got **64.39%** vs **64.50%** on
traced dev at 100k. The preregistered match requires
a loss of at most half a point. The paired interval
still allows a larger loss. Keep the existing learner.
Where memory matters the existing capacity setting
`--stream-grow 96 384` is worth trying on its own.

| Construction | Slots per callable function | Peak MiB | Final MiB | Solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Prices only | — | 0.613 | 0.613 | 62.78% | 38.44% | 21.33% |
| Full | 16× | 2.960 | 2.330 | 64.50% | 40.44% | 19.06% |
| Full | 4× | 1.202 | 1.141 | 64.72% | 40.67% | 19.72% |
| Neighbors | 4× | 1.202 | 1.085 | 64.39% | 40.33% | 19.22% |

* Matched 100k deployment, same ungraded 25k practice,
  three training orders, average numerical statistics as
  above. Relative to original full induction, neighbors
  cost 1.61% more CPU and 0.89% more elapsed at equal
  attempts. The change was −0.11 points [−0.74, 0.53].
  At the first covering 110k for the original, the
  change was −0.28 [−0.92, 0.38] with 4.42% less CPU
  and 4.50% less elapsed. In one order CPU was still
  0.02% higher. Scores moved 0.00, 0.00, −0.83 points.
* Capacity alone buys the same peak reduction.
  Smaller full induction lost 51.04% of final state
  and changed solves by +0.06 [−0.73, 0.80] vs 110k
  original, with coverage in every order. Neighbors
  changed solves by −0.33 [−1.18, 0.51] vs smaller
  full at 100k. Median cost was similar.
* At 100k vs prices alone, neighbors improved by
  1.61 points [0.40, 2.87] with costs covered in
  every order. Smaller full improved by 1.94 [0.84,
  3.13], covered on medians only. This comparison
  uses fresh timings. The [original study](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  needed 125k for prices alone to cover both costs.

The runner rebuilt each candidate history and saved
array, checked old controls and regraded the programs.
No locked test. See `launch/{smallrun.py,smallclock.py,smdgrid.py,smdverify.py,layer.py,twig.py}`,
`compact-dev.log`, `smd-verified.json`,
`audit-smd*.json` and `launch/plot-smaller-invention-dev.py`
in the same directory. 2026-12-26 Pacific.

## Does another generation of invention improve the answer?

Before the deployment intervention, 2026-12-26 Pacific.
The learner that pairs operations [as written](#pairing-earlier-inventions-matches-full-induction-within-half-a-point)
uses larger calls in 4.79% of correct answers. An
operation may be convenient to call yet make no
difference to finding an answer. Test whether this
extra generation pays on **the same practice history**.

* Use the original three orders and folds of the
  as-written learner. Reconstruct the 25k ungraded
  practice runs, with no access to grades. A function
  with **more than two primitive operations** in the
  stored expression can only be formed by building on
  earlier inventions under this rule. Count repeated
  occurrences. Call this set large. Some smaller
  functions may have used a previous invention too.
* At deployment, leave all the prices and their
  normalization intact, remove just the large calls,
  remove just the small calls, remove both sets, or
  allow all of them. Preserve the names and the
  relative order of the survivors. Dropping a call
  leaves the same constituent operations available
  by other means. Check the full arm against its
  original replay. Compare also to removing as many
  **small** functions as large ones, aiming to match
  argument signature, support and rounded log-prior
  price. Use greedy matching without replacement,
  scarce signatures first. Report match quality.
* Measure 100k deployment on all excluded sources
  with the same learned backward steps, rotating jobs
  and independently grading. The primary contrast is
  full vs small alone. Include the reverse comparison
  with all small calls missing, and account for errors
  and 4+. For a cost check give the small-only solver
  5%, 10%, 25%, 50%, 100% then doubled extra attempts
  as needed to cover full on median CPU and elapsed.
  Hold practice fixed and count deployment including
  loading and grading. Price-only and matched removal
  are causal controls at equal attempts.
* On disagreements in solve status, test direct
  replay of any unchanged training program and any
  individual learned call on the inputs, including
  previous generations and pooling orders on the
  training complement. Use [the same replay diagnostic](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse).
  Count unexplained changes separately. Pair by
  generating program across orders. Distinguish a
  direct benefit from changing the way other answers
  are discovered.
* Predict at least a quarter point from large calls
  with all smaller calls available. Require a positive
  lower 95% bound and improved 4+ at covered cost
  for a solve benefit. Test for a positive lower
  bound beyond replay. Call them more valuable than
  equally many matched calls only with a positive
  lower bound on that difference. No dev or locked
  test. Prefix `des` in the same evidence directory.

## A learner builds an integer mean and uses it on a new question

![A second generation and the effect of disabling it](../reports/learning-value-20261221/second-generation.png)

**Larger inventions help when used on their own. Their
extra benefit alongside smaller functions is uncertain.**
For instance, the learner made a function dividing a sum
by a supplied divisor. Later solutions called it with
the length of that same list. The next update included
the integer mean. On a request from a different source,
the solver removed negative values and then called the
mean. The smaller menu missed even at 5% more attempts.
This happened in two orders. In the third, both missed.
The names in the diagram describe the operations for
the reader. Each is learned from ungraded submissions.

| Functions enabled | Solve | 4+ | Wrong |
| --- | ---: | ---: | ---: |
| None | 73.84% | 58.47% | 18.96% |
| More than two primitives only | 74.65% | 59.36% | 18.33% |
| Smaller only | 75.00% | 59.64% | 17.84% |
| Remove matched smaller calls | 75.19% | 60.11% | 17.80% |
| All | 75.26% | 60.16% | 17.73% |
| Smaller only, 5% more attempts | 75.04% | 59.69% | 17.89% |

* Larger calls comprise 18.44% of the definitions.
  Enabling them with no smaller calls gains 0.81
  points [0.36, 1.30]. With smaller calls present, the
  gain drops to 0.26 [0.00, 0.54]. The 4+ change is
  +0.51 [0.05, 1.05]. At equal attempts full uses
  0.96% more CPU and 0.49% more elapsed. Giving
  small 105k covers both in every order. The advantage
  shrinks to +0.21 [−0.06, 0.50] and +0.47 [−0.05,
  1.02] on 4+. **The primary cost test misses.**
* At 100k, wins where no unchanged practice program or
  direct single learned call sufficed contributed 0.41
  points and losses cost 0.15. All these wins composed
  a larger invention with other operations. This gives
  a net +0.26 [0.02, 0.52], or +0.51 [0.05, 1.04] on
  4+, measured against the full respective workloads.
  The other categories cancel in net effect. Every
  replay was definite. Intervals are marginal. This
  conditional breakdown cannot rescue the cost result.
* All matched removals agree on argument types, 57.05%
  on rounded prior price and 96.15% within a factor of
  two on support. Keeping the larger calls in place of
  those matched calls changes solves by +0.19 [−0.09,
  0.51]. This leaves their relative value open.

All comparisons hold practice and the normalization of
the price model fixed. Preserving training histories does
not measure what would have been learned without the
earlier inventions. Replayed the original training and
deployment, checked the returned calls and independently
graded every policy. See `launch/{descstudy.py,desc_replay.py,desc_replay_test.py}`,
`des-results.json`, `des-direct.json` and
`launch/plot-second-generation.py`. The figure also
checks the example against the practice updates and
deployment rows. No dev or locked test. 2026-12-26 Pacific.

## Do new inventions actually descend from earlier ones?

Before tracing the standard learner, 2026-12-26 Pacific.
The [previous intervention](#a-learner-builds-an-integer-mean-and-uses-it-on-a-new-question)
relied on a rule that pairs adjacent operations as
written. The standard learner instead opens the body
of every call first. A long definition can come from
primitive operations alone. Look at **how an invention
was first found**.

* Reconstruct all visible learning events in [the paired
  practice histories](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
  Mark each primitive in an expanded program with the
  occurrence of the learned call that contributed it.
  An expression extends a call if it contains every
  primitive of that call and another operation outside
  it. Parameters are holes in the expression. A
  repetition of the same function by itself does not
  qualify. For a looser test, require only part of
  the call and something outside it.
* For each definition in the exported language, find
  the first **request** supporting the pattern, even
  before a possible eviction. Count it as extending
  a previous invention if at least one occurrence in
  that first request qualifies. Measure the share
  ever extending another call and how often these
  definitions appear in correct held-out answers.
  Check whether the learner without calls in practice
  found the pattern anywhere under the same budget
  and whether it answered the original request at
  all. These paired histories diverge. Absence in
  one cannot prove necessity.
* Try removal first on the strict definition, or
  on the looser definition if there is too little
  evidence. Match first discoveries to other
  definitions that never met the corresponding test,
  without replacement within a model. Require the
  same argument types and number of primitive
  operations, and support within a factor of two.
  Prefer similar rounded prior price, then support.
  Match independently of held-out grades and use.
* Predict that at least 5% of standard definitions
  first extended an earlier one. For a deployment
  comparison require at least 50% of that set
  matched and use of at least one matched extension
  on at least 1% of correct answers. If neither test
  qualifies, report how rare the opportunity was.
  Otherwise remove only matched extensions, only
  their controls or neither. Preserve prices and
  their normalization. Use 100k on the same excluded
  generators with all folds and orders. Compare
  the solve and wrong effects and 4+, paired by
  generating program with independent grades.
  Require a 0.20 point gain with a positive 95%
  lower bound for keeping the extensions over
  keeping the controls and a gain on 4+ to try
  promoting these inventions. No claim about cost,
  dev or test. Prefix `family` in the same archive.

## Earlier inventions change how the solver expresses an answer

![Finding the minimum with a maximum finder](../reports/learning-value-20261221/discovery-history.png)

**18.75% of the exported functions first appeared as
extensions of an earlier invention.** The learner that
could only call primitive operations in practice never
saw 62.96% of those extensions, even among candidates
it later discarded. Yet it returned a program fitting
the shown examples on 97.53% of the requests that
first supplied them. Much of the difference is in
**how** an answer is expressed. A submitted answer
could still be wrong.

For example, a learner figured out how to locate the
maximum of a list. Calling that function on the
elementwise negative gave it a pattern for locating
the minimum. In order 2, fold 0, it deployed this
as `learn-51` directly on the input. On those requests
the learner without calls in practice found the minimum
and looked up its position. Both passed grading. The
invented version used 67.81% to 97.35% fewer attempts
in these examples. This is illustrative. The policies
also learned different prices.

| Condition on the exported function | Share of functions | Correct answers using one | Also seen in practice without calls | Also exported there |
|---|---:|---:|---:|---:|
| First sight extends a whole call | 18.75% | 3.46% | 37.04% | 11.11% |
| Ever extends a whole call | 31.83% | 7.15% | 61.09% | 31.27% |
| First sight crosses a call boundary | 22.92% | 4.30% | 42.93% | 15.15% |
| Ever crosses a call boundary | 54.17% | 16.53% | 75.21% | 50.21% |

* The whole-call extensions never seen in the other
  history account for 11.81% of exported functions
  and occur in 1.64% of correct answers. Treating
  repeated copies of an inlined call as a single
  site changes the first row's first two figures to
  18.52% and 3.44%. An extension may add a primitive
  in an argument or outside the return value.
* **Stop before comparing removals.** Matching on
  argument types, primitive length and support within
  a factor of two covered only 35.19% of the strict
  set, or 33.84% under the looser rule. Those subsets
  appear in 1.49% and 1.97% of correct answers,
  respectively. Even a maximum-cardinality matching
  does not reach the required 50% coverage. There
  is no causal solve estimate here.
* Verified both ungraded histories, canonical primitive
  paths, all votes and final arrays. Per-definition
  evidence, usage, definitions of the overlap tests
  and example checks are in `launch/family_tree.py`,
  `family-results.json`, `launch/family_match.py`,
  `family-matches.json` and
  `launch/plot-discovery-history.py`.
  2026-12-26 Pacific.

## Before disabling inventions while the student teaches

A [student that finishes its own practice](traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate)
can use the programs it has just discovered.
Are they useful for *learning* even when
the final learner will rebuild independently?
The earlier [history study](#earlier-inventions-change-how-the-solver-expresses-an-answer)
found extensions of previously learned calls
but did not isolate this effect.

* Keep the same verified practice prefix,
  pending requests, early functions and PCG
  fit on each training complement. Reuse
  the 10k student searches and repeat them
  with every learned call disabled using
  `--library-prefix 0`. Retain the full
  softmax denominator. Check every remaining
  price and independently regrade. Use
  the same shown inputs, budget and ordinary
  joins. Do not change the final solver.
* Rebuild a new library and refit the complete
  model in **every** condition. Cross two
  decisions. Which requests supply verified
  solutions, those solved with the learned
  calls or those solved without them? On
  requests both solved, which answer is
  taught? For requests solved only one way,
  use that answer whenever included. Keep
  all verified early programs in all fits.
  Compare expanded normalized trees for
  shared successes. Track new functions by
  typed pattern and their use in the next
  learner's correct answers.
* Reproduce the rebuilt 100k and 200k
  deployments with the combined solver.
  Keep practice and scoring sources disjoint.
  Regrade new programs, average the limits
  and estimate intervals paired by generating
  source. Against the student without calls,
  decompose the total effect on solve and 4+
  by averaging each intervention over both
  settings of the other. Check that these
  two effects sum to the observed contrast.
  Also report the conditional effects. No
  matching of individual function bodies
  is needed for a whole-library intervention.
* Expect earlier calls to help discover
  successful solutions. Require a positive
  lower 95% bound and at least 0.50 points
  more solves at deployment without a 4+ loss
  to credit them with improving transfer.
  Require a positive lower bound on the
  expression effect before crediting a change
  in how shared successes were solved. A
  cheaper control within 0.25 points overall
  and 0.50 on 4+ with at least 10% fewer
  student executions merits a cost comparison.
  This intervention measures equal attempt
  limits only. No dev, tune or locked test.
  Prefix `d28pb`. 2026-12-30 Pacific.

## Earlier inventions change which lessons survive

![Discovery and expression effects on later search](../reports/learning-value-20261221/learning-from-an-earlier-library.png)

**The temporary vocabulary helped the
student find answers. The overall transfer
gain is uncertain.** On unfinished practice
requests, enabling the earlier functions
raised solves from 21.55% to 26.80%. On
new sources the next solver gained 0.56
points [−0.08, +1.22]. The lower bound
missed the registered test. There was one
interesting result for longer programs.

| Change to lessons, with prices fixed in the student | Solved | 4+ | Wrong |
|---|---:|---:|---:|
| No earlier calls | 76.60% | 62.22% | 18.61% |
| Substitute answers on shared successes | 76.74% | 63.34% | 18.51% |
| Change which requests supplied an answer | 77.16% | 63.13% | 17.92% |
| Both | 77.16% | 63.69% | 17.85% |

* Averaging the effect of each change over
  the settings of the other, changing which
  requests taught the learner gave +0.49
  points [−0.04, +1.03] overall and +0.63
  [−0.56, +1.86] at 4+. Substituting
  expressions gave +0.07 [−0.28, +0.43]
  overall and **+0.84 [+0.14, +1.61] at 4+**.
  With the original requests the expression
  effect was +0.15 overall and +1.12 on 4+.
  With the new ones it was 0.00 and +0.56.
  Discovery gave +0.56 and +0.91 with the old
  expressions, +0.41 and +0.35 with the new.
  Paired 95% intervals use generating sources.
  The 4+ result is a subgroup finding. Check
  it again before drawing a general conclusion.
* Of unfinished requests, 8.75% became solves
  and 3.50% were lost. Every new success used
  an earlier function. Of shared successes,
  31.63% had different normalized trees and
  95.16% of those changes involved a learned
  call. Disabling calls cost 6.95% more
  student executions. No time comparison.
* With both changes 17.01% of the final
  functions had new typed patterns relative
  to the first library. Only 1.77% of correct
  answers visibly used a function missing
  from **both** the first library and the
  one rebuilt without calls. This inspects
  the recorded actions, which can hide work
  inside an inferred question or formula.
  The intervention also changes the prices
  learned by the final model.
* Verified the common prices, expanded
  solutions, grades, disjoint sources and
  reproduction of [the rebuild](traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate).
  Scores average 100k and 200k on training.
  Dev and test closed. Registration `26ef3fbf`.
  In `checkpoints/learning-value-20261221/` see
  `d28pb-fits.json`, `d28pb-deployed.json`,
  `d28pb-results.json`, `d28pb.log`,
  `d28pbscore.log`, `launch/d28pbgrid.py`,
  `launch/d28pbcell.sh`, `launch/d28pbscore.py`
  and `launch/d28oyfix.py`. 2026-12-30 Pacific.

## Before asking which part of a changed expression transfers

In [the intervention](#earlier-inventions-change-which-lessons-survive),
the same successes expressed differently
helped longer problems. A different answer
can change both what becomes callable and
how often each operation occurs in training.
Which change carried the effect?

* Keep the archived training complements and
  their four students. Check the earlier
  expression effect on a separate set of
  generating sources, training tune. These
  sources have been used in other studies,
  but had no role in this intervention or
  the fits. Check grouping against the corpus.
  Do not use dev or test.
* For each set of requests that were solved,
  compare the two ways of expressing shared
  successes as before. Freeze the learned
  functions from each version, re-encode
  either set of answers using either set of
  functions, then relearn the prices. The
  function effect includes its consequences
  for how unchanged answers are encoded.
  Holding functions fixed isolates the price
  effect of the different training paths.
  Verify reconstruction of the original
  libraries, fits, paths and decisions.
* Average the marginal changes over the other
  factor and both sets of solved requests.
  Require them to sum to the total expression
  effect. Check both the original excluded
  training sources and the separate tune
  sources. Evaluate the same 100k and 200k
  solver. Pair by generating source with all
  limits and fits together. Independently
  grade new deployments.
* Expect a positive change on 4+ on tune and
  a larger effect of changing the functions
  than of changing only the prices. Require
  a positive lower 95% bound on tune to claim
  replication of the 4+ effect, and one on
  the corresponding component to attribute
  it. Also report overall and wrong answers.
  Equal attempts, no timing claim. Prefix
  `d28pg`. 2026-12-30 Pacific.

## The expression effect did not replicate on separate sources

![Effect through library and prices on two sets of sources](../reports/learning-value-20261221/rechecking-the-value-of-an-expression.png)

**Drop the 4+ claim.** On training tune,
changing how shared successes were expressed
gave −0.07 points [−1.30, +0.98] at 4+,
after +0.84 [+0.14, +1.61] in the earlier
study. The separate set supports neither
component of the original gain.

| Effect on solves in points | Original | Original 4+ | Tune | Tune 4+ |
|---|---:|---:|---:|---:|
| Change expressions | +0.07 | +0.84 | +0.03 | −0.07 |
| Through the new library | +0.12 | +0.56 | −0.14 | −0.18 |
| Through prices at fixed library | −0.04 | +0.28 | +0.17 | +0.11 |
| Change which requests taught the learner | +0.49 | +0.63 | +0.54 | +0.96 |
| Change both requests and answers | +0.56 | +1.47 | +0.57 | +0.88 |

* At 4+ the library component was +0.56
  [+0.10, +1.08] originally and −0.18
  [−1.24, +0.74] on tune. At fixed library
  the price component was +0.28 [−0.28, +0.86]
  and +0.11 [−1.02, +1.17]. The difference
  between the components was unclear even
  on the original sources. Relearned prices
  on the same paths when changing the library.
  Components sum before rounding.
* On tune, enabling the earlier calls changed
  74.28% to 74.86% overall and 64.01% to
  64.90% on 4+. The paired differences were
  +0.57 [−0.60, +1.74] and +0.88
  [−1.70, +3.36]. Wrong answers changed
  from 21.02% to 20.05%, −0.97 [−2.04, +0.06].
  Keep the evidence about [saving time in
  practice](traced-sampling-deep-practice.md#public-student-practice-reproduced-the-lessons-and-saved-time)
  separate from why the method works.
* The same models serve both comparisons.
  On original sources use only the fit that
  excluded that source. On tune use all fits.
  Tune was disjoint by generating source and
  has been used in other work. Paired 95%
  intervals keep each source together across
  limits and fits. Verified original fits,
  prices, expanded paths, decisions and
  effects. Independently graded new searches.
  No time, dev or test claim.
* Registration `cbb696c4`. In
  `checkpoints/learning-value-20261221/` see
  `d28pg-fits.json`, `d28pg-original.json`,
  `d28pg-tune.json`, `d28pg-results.json`,
  `d28pg.log`, `d28pgscore.log`,
  `launch/d28pggrid.py`, `launch/d28pgcell.sh`,
  `launch/d28pgscore.py` and
  `launch/d28iwarchive.py`. 2026-12-30 Pacific.
