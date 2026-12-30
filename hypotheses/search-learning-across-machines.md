# Does the same update help a different search engine?

## Before running, 2026-12-21 Pacific

The [traced learner](traced-stream-statistics.md) observes a
question and the actions in its first answer. It estimates
how frequently an action occurs, relative to its usual
frequency, on questions with similar features. The useful
part might be specific to the stack language, its initial
prices, the feature extractor or the machinery for composing
functions. Test the same learning rule on a different
machine where none of those is available.

**Prediction.** Given only input and output types, ridge will
improve first-encounter accuracy on typed lists by at least
two percentage points over uniform search at equal or lower
total cost. Compare to just learning action frequencies to
test whether the context matters. Also try
[anonymous relations](traced-relational-transfer.md) with
and without types. These additional views can help beyond
type only if they capture useful information within a type.
See [earlier work on this machine](typed-list-basis-usage.md)
and [the cost of changing its vocabulary](basis-growth-mdl.md).

* Use `wl-core-v1` and only the discovery split of
  `deep-corpus-v2`. Take the lexically smallest task digest
  per distinct root, in shuffled order. Strip witnesses,
  distances and metadata from solver input. Charge a
  fresh search on each request. No other request starts
  at the same root. Use the corpus for training in a stream
  only. This is separate from frozen model comparisons.
* Search a graph of typed values for a chain of functions,
  paying per type-compatible execution, including failures.
  Use the original executor, search equality to merge states
  and grading equality on the goal. Replay submitted paths
  independently. Uniform prices give ordinary breadth-first
  search. Check agreement against an independent queue.
  Also time the faster implementation as a control. No
  fitted model gets to see type-incompatible actions applied.
* Use the same [fixed-memory update](../experiments/traced_fragments/stream.py),
  prior smoothing, ridge, shrinkage and rounding as on traced.
  Prices start equal. Update on submitted paths at 12.5%,
  25% and 50%. The type features are one-hot encodings of the
  two item types. For the relation features, treat aligned
  items as examples and container contents as opaque leaves.
  Fit from scratch. No stack weights or demonstrations.
* Primary comparison at 256 attempts. Include 64 and 1024
  to assess sensitivity to difficulty. Compare total CPU and
  elapsed from a cold process including decoding the prepared
  requests, execution, fitting and grading. Also report time
  within the process. If either clock is higher give the
  cheaper control 25%, 50%, then 100% more attempts as
  necessary, continuing for larger gaps. Repeat orders with
  shuffle seeds 0, 1 and 2 and rotate timing order where
  it could change conclusions. Pair by root across orders.
  Require a positive 95% interval and positive change on
  distance four or more at covered cost to claim transfer.
  If there is no evidence for conditional learning, report
  whether just the prior helped.

No typed-list results tune the traced solver. The object of transfer is the learning rule. The model
starts empty. No validation or test tasks. Evidence under
`checkpoints/traced-open-20261220/` in the main checkout.

### A stronger control using the type system

Estimating type compatibility from data would be a weak
reason to learn when compatibility is already given. Before
seeing the outcome, add a graph heuristic for the typed-list
machine. Compute a lower bound on remaining price by ignoring
values and finding the cheapest path between types. This
summarizes the declared signatures only. Order an edge by
the price paid through that edge plus the bound for its output
type. A consistent bound keeps first visits cheapest, and
when there are ties preserve insertion order. Check the
implementation against the queue on shortest solution lengths
when both get an answer under equal prices.

Use this heuristic with uniform, marginal, type-conditioned
and type-plus-relation prices. Same 256 attempts and stream
orders. Prefer the faster implementation of the uniform
control if two are equivalent. Include the cost of computing
the bound and charge total CPU and elapsed. Use the same
coverage ladder. Test whether context helps over marginal
frequency here too. If a gain over breadth-first search
disappears against this control, limit the transfer claim
to the weaker baseline. If it holds, investigate how much
of the further improvement needs values, by checking
type-plus-relation against type alone.

## Transfer at the middle budget

![Two implementations of search on a new machine](../reports/traced-open-search-20261220/typed.png)

**The learning rule transfers. The features matter.** The
typed-list stream starts with no knowledge from the stack
learner. Before a search, it predicts a price for each
function. After a batch, the input and output features and
the names in the submitted chains update the same moments.
Only results so far can affect a price. We used the first
answer to each request, and the next request always has
a new input root. The learner uses no recorded optimal path,
distance or grade. Requests specify one target value fully,
unlike the stack questions where examples leave ambiguity.
This is the discovery split only.

| Search | Attempts | Solve | 4+ | Job CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Breadth-first | 256 | 22.87% | 0.00% | 12.87 | 2.01 |
| Breadth-first | 320 | 24.89% | 0.00% | 16.61 | 2.60 |
| Marginal frequency | 256 | 25.48% | 0.03% | 14.75 | 2.38 |
| Types only | 256 | 26.95% | 0.28% | 15.12 | 2.42 |
| Relations only | 256 | 27.07% | 0.31% | 14.85 | 2.41 |
| Types and relations | 256 | 27.84% | 0.64% | 15.03 | 2.41 |
| Type bound, uniform | 256 | 31.06% | 0.50% | 12.69 | 2.04 |
| Type bound, uniform | 320 | 32.50% | 0.84% | 15.82 | 2.47 |
| Type bound, uniform | 384 | 34.04% | 1.60% | 18.81 | 2.85 |
| Type bound, frequency | 256 | 33.85% | 2.27% | 14.44 | 2.42 |
| Type bound, types | 256 | 33.60% | 2.74% | 15.08 | 2.48 |
| Type bound, both | 256 | **35.00%** | **4.34%** | 14.89 | 2.49 |

The primary type-only learner beats breadth-first search
at 320 attempts by +2.06 points [1.26, 2.85] using 9.00%
less CPU and 7.20% less elapsed. Type and relation features
gain +2.94 [2.09, 3.81] at 9.52% less CPU and 7.49%
less elapsed. Marginals gain only +0.59 [−0.20, 1.35].
Simple knowledge of which types are connected beats all
these at equal attempts. The bound is the shortest cost
between types in the graph of declared signatures. Every
actual path must pay at least that much. We queue pending
calls by the cost including the bound and break ties by
insertion order.

**With this bound, the type-only result no longer clears
the bar.** The 320 uniform control is cheaper on elapsed
by a narrow margin. At 384 the type-only learner changes
the solve rate by −0.44 [−1.31, 0.39]. Combining types with
relations gains +0.96 [0.09, 1.83], +2.74 [1.93, 3.61] on
4+, using 20.83% less CPU and 12.65% less elapsed. Relations
compare opaque leaves, overlaps and repeated symbols across
examples. On the same cap they improve on the type-only
learner by +1.40 [0.90, 1.93], with 1.27% less CPU and
0.47% more elapsed. They add +1.15 [0.59, 1.76] over the
marginal at 3.11% more CPU and 3.04% more elapsed. The
learner keeps 0.308 MiB in numerical statistics with the
combined features or 0.027 MiB using types alone.

### Sensitivity to the attempt budget

Without the type bound at 64 attempts, types alone give
18.01% vs 16.81% fixed. Uniform at 96 reaches 18.88%
with slightly less elapsed, and at 128 reaches 19.79%
covering both clocks. The combined model reaches 18.58%
and loses to the covering control at 96. At 1024 attempts
the combined learner reaches 39.98% vs 36.44% at 1280
fixed, +3.55 [2.57, 4.54] with 17.43% less CPU and
14.81% less elapsed. On 4+ it improves 3.19% → 8.12%.
Over the same control types alone gain +1.38 [0.51, 2.27].

Job means over orders 0, 1 and 2. Intervals resample roots
and keep all orders of each together. All returned paths
replayed successfully in a separate executor. Uniform
search reproduced every queue path and attempt count.
All matched uniform type-bound solutions had the same
length as breadth-first solutions when both found a path.
All stages match the preceding submissions by digest.
Clocks include launch, reading prepared requests, online
training, search and verifying the answers. Offline sampling
of questions, preparing the sanitized input and the second
audit are separate. Process clocks use monotonic time because
the host wall clock occasionally jumped. Closely matched
time estimates warrant a fresh interleaved comparison.

See `launch/{deepinit.py,deepsolve.py,deepaudit.py,typebound.py,typedcheck.py}`,
`launch/{typed-first,typed-orders,typed-bound-check,typed-control-budgets,typed-strong-control,typed-check-cost-ladder}.sh`,
`deep-{in.jsonl,meta.json}`, `dp-repeats.json`, `da-check.json`,
`d{p,a}-cover-*.json`, `d{p,a}*-*.monotonic.json` and
`launch/plot-typed.py` in the campaign directory.

### Rebuild without the stack adapter

Extract the estimator as a small array-based API. Require
identical model parameters and rounded prices on the stack
stream. Replace the experimental typed-list adapters with
the same API and verify agreement on the ordered paths
above. Recheck the middle budget in interleaved order with
the covering controls, and test the type bound at 1024
against 1280, extending the comparison if either clock
requires it. Keep the same rule, tie order and features. A
conditional predictor can reuse the compiled type priorities
within a batch for identical type pairs. Charge the actual
lookup and inference costs.

Test generality on a second stream consisting of the largest
task digest per discovery root. Leave out roots without a
different target. Start the learner empty, keep the type
bound and the combined features, and measure 256 and 1024
attempts with the same 25%, 50%, 100% ladder. Compare with
uniform and marginal frequency. Predict a positive mean
change overall and on 4+ over both controls in the larger
search. The earlier positive interval and full-cost criteria
still apply. This changes the sampled destinations while
retaining the root distribution. No comparison to validation
or test.

### How much do the question features buy over counting?

The pilot and the first shuffle with the shared implementation
show why the size of the control increment matters. At 1024
attempts in the first new shuffle the entire conditional job
costs about 4% more than learning just the action frequencies.
Moving up by 25% on the cheaper model can cover much more than
the difference.

Keep the registered 25% comparisons. Separately, measure the
simpler learner's gain over uniform search on both streams at
both budgets. Use the same grouping, averages and criteria.
If the conditional learner has a gain against frequency at the
same cap but does not win cleanly at covered cost, insert
frequency controls with 6.25% and 12.5% extra attempts, measured
fresh across all shuffles. Report the first control to cover
*both* clocks and the full ladder. Require a positive interval
on both streams at the same budget for a general cost claim
about conditioning. This is a sensitivity analysis following
a preliminary timing. Avoid interpreting point differences
within timing noise as evidence for more complexity.

## A common estimator on both machines

![First-encounter solve rates and total costs](../reports/traced-open-search-20261220/portable.png)

**The update transfers at the larger budget.** In the
[stack stream](traced-stream-statistics.md#what-the-initial-prices-buy)
it improves 69.80% → 71.26% at covered cost starting with
the standard prices. On the typed machine the learner and
its control both have the type bound, equal initial prices
and no demonstrations. We changed the target on every root
for the second stream, retained input roots and started
again. Scores come from separate runs of each stream.
Changes are relative to uniform search given extra attempts
until both cost measures cover the learner.

| Targets | Attempts learned / fixed | Fixed | Learned | Change in points, 95% | 4+ fixed → learned | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 256 / 384 | 34.04% | 35.00% | +0.96 [0.09, 1.83] | 1.60% → 4.34% | −19.21% | −12.73% |
| Changed | 256 / 384 | 33.35% | 34.02% | +0.67 [−0.09, 1.44] | 1.50% → 3.35% | −18.26% | −11.42% |
| Original | 1024 / 1280 | 42.02% | 44.95% | +2.93 [2.09, 3.78] | 9.15% → 14.33% | −8.59% | −7.92% |
| Changed | 1024 / 1280 | 41.54% | 44.13% | +2.59 [1.68, 3.53] | 9.14% → 13.95% | −8.20% | −3.10% |

At 256 attempts the second stream is inconclusive. On
both streams the fixed 320 control is cheaper in elapsed
time. At 1024, equal attempts give 40.37% → 44.95% and
39.26% → 44.13%. At the same cap counting actions alone
gives 44.06% and 42.70%. Relative to counting, conditional
learning gains +0.89 [0.28, 1.49] and +1.44 [0.80, 2.09]
but costs up to 2.55% more CPU and up to 2.48% more elapsed.
Giving counting 25% more attempts reaches 45.44% and 44.65%
at greater cost. This motivates the closer cost ladder above.

### What is shared

The [estimator](../experiments/search_prices.py) observes a
vector and a sequence of action identifiers, then predicts
an additive price for each action. It keeps a marginal count
vector, a feature Gram matrix and the sum of features for
each action. At a snapshot it regresses the relative usage
of each action on the request features. See the
[usage example](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).
Each machine supplies its own vectors, action set, executor
and search order. We reuse neither the weights nor the
answers between machines. Both solvers round twice the
negative log probability and clip the result to [3, 24].

* Rebuilding from the original [stack](../experiments/traced_fragments/stream.py)
  submissions reproduced 100% of the archived numerical
  parameters and rounded held-out prices for the equal
  and standard starts on seed 0.
* Replacing the typed prototype with
  [the shared update and a type-aware queue](../experiments/typed_prices.py)
  reproduced 100% of paths and work in the original 256-attempt
  comparison for all methods. This includes the version
  using [only relations between leaves](../experiments/relational_features.py)
  in addition to the two types. Caching rule tables by type
  pair where possible does not help the type-only model win.
  A separate executor verified all returned answers and
  checked the fit prefixes and digests.
* These are online training measurements. The second stream
  tests new goals on the same root distribution. The paired
  intervals resample roots conditional on the measured policies
  and orders. Each policy starts fresh at every budget. A
  larger budget can change the feedback, hence the later
  search order too.

See `launch/{portable-replay.py,portable-typed.sh,deepinit2.py,typed-clean.py,typed-clean.sh,typed-clean-check.py,typed-clean-check2.py,typed-equivalence.py,plot-portable.py}`,
`generic-replay.json`, `du-equivalence.json`,
`deep2-{in.jsonl,meta.json}`, `d{u,t}-check.json`,
`d{u,t}*-*.monotonic.json` and their associated scores and
paths in the campaign directory.

## What counting alone explains

**On typed lists at 1024 attempts, counting alone is a robust
improvement.** For each action, add one to its count for
each use in a submitted path. Add one pseudocount, normalize,
and order search by the same negative log probabilities. A
single constant feature in the common estimator produces these
prices. Use the same updates and include the cost of fitting
and compiling action priorities.

Compared to uniform search with 25% more attempts, counting
improves 42.02% → 44.06% on the original goals, +2.04
points [1.26, 2.84], with 10.86% less CPU and 10.15%
less elapsed. On changed goals it improves 41.54% → 42.70%,
+1.15 [0.35, 1.97], with 9.88% less CPU and 4.90% less
elapsed. On 4+ the gains are +3.08 and +2.16 points.
At 256 attempts the conclusion is sensitive to small time
differences. Against 320 uniform the changes are +1.35 and
+0.92 points, with elapsed time +0.67% and −0.23%
respectively. At 384 uniform both intervals span zero.

**Question features help at equal attempts. The gain over
counting at equal cost is less certain.** Columns below
show conditional pricing relative to counting. The first
comparison with lower costs on both clocks uses 6.25% extra
attempts for counting at 256 on original goals and 1024
on changed goals. In both of those comparisons the
conditional learner gains +0.74 points. The opposite
pairings require 12.50% extra and are inconclusive.
At neither budget does the conditional advantage over
counting clearly hold on both streams. Retain counting as
a strong simpler baseline. At the first covering cost the
4+ changes favor conditioning on both streams at 256
(+1.99 and +1.22 points) and 1024 (+1.01 and +1.66 points).

| Targets | Conditional cap | Extra for counting | Counting | Conditional | Change, points [95%] | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 256 | 0.00% | 33.85% | 35.00% | +1.15 [0.59, 1.76] | +1.61% | +0.34% |
| Original | 256 | 6.25% | 34.26% | 35.00% | +0.74 [0.16, 1.37] | −1.03% | −1.22% |
| Original | 256 | 12.50% | 34.73% | 35.00% | +0.27 [−0.34, 0.90] | −5.41% | −6.14% |
| Original | 256 | 25.00% | 35.46% | 35.00% | −0.46 [−1.10, 0.20] | −14.86% | −13.15% |
| Original | 1024 | 0.00% | 44.06% | 44.95% | +0.89 [0.28, 1.49] | +2.55% | +2.48% |
| Original | 1024 | 6.25% | 44.45% | 44.95% | +0.50 [−0.11, 1.10] | +1.53% | +2.55% |
| Original | 1024 | 12.50% | 44.82% | 44.95% | +0.12 [−0.46, 0.69] | −3.70% | −3.67% |
| Original | 1024 | 25.00% | 45.44% | 44.95% | −0.50 [−1.13, 0.12] | −14.68% | −13.53% |
| Changed | 256 | 0.00% | 33.37% | 34.02% | +0.66 [0.14, 1.19] | +2.97% | +2.31% |
| Changed | 256 | 6.25% | 33.72% | 34.02% | +0.30 [−0.21, 0.85] | +0.32% | +1.19% |
| Changed | 256 | 12.50% | 34.04% | 34.02% | −0.02 [−0.55, 0.53] | −4.28% | −3.44% |
| Changed | 256 | 25.00% | 34.70% | 34.02% | −0.67 [−1.21, −0.12] | −13.73% | −13.20% |
| Changed | 1024 | 0.00% | 42.70% | 44.13% | +1.44 [0.80, 2.09] | +1.86% | +1.89% |
| Changed | 1024 | 6.25% | 43.39% | 44.13% | +0.74 [0.05, 1.44] | −2.75% | −3.41% |
| Changed | 1024 | 12.50% | 43.81% | 44.13% | +0.32 [−0.35, 0.99] | −8.52% | −8.13% |
| Changed | 1024 | 25.00% | 44.65% | 44.13% | −0.51 [−1.26, 0.21] | −15.93% | −15.07% |

All paths and prefix checks passed. Times vary both with
the host and with the different paths selected at larger
budgets. Intervals condition on these orders and costs.
See `launch/typed-prior.sh`, `d{u,t}-increment.json`,
`d{u,t}-check.json` and their clock and answer files.

### Doubling on the second machine

Use the [shared schedule](../experiments/search_prices.py)
from the [traced experiment](traced-stream-statistics.md#earlier-updates-help-from-an-equal-start)
on the same discovery questions. With the type bound and
both feature sets at 1024 calls the learner scores 45.20%
vs 44.95% for the known-length schedule. The change is
+0.25 points [−0.14, 0.64], with 3.51% more CPU and 12.07%
more elapsed. At 256 calls it gives 35.11% vs 35.00%,
+0.11 [−0.25, 0.46], with 16.01% more CPU and 27.18%
more elapsed. This preserves accuracy but misses the 10%
cost tolerance on this implementation. These comparisons
use the earlier timing controls. The Python runner forks
a new pool after each update and the unknown-length rule
updates more often. The experiment does not isolate the effect of that overhead.

The original launcher overwrote its worker script due to
a filename collision and recursively launched itself. The
process group was stopped before any timed cell ran.
Archived in `interrupted-typed-horizon/`. With separate
filenames all cells completed and grades agree 100% on
fresh replay. See `launch/{typed-doubling.sh,typed-horizon-cell.sh,typed-horizon.py,typed-horizon-check.py}`,
`th*-*.monotonic.json` and `th-check.json`.

## Can the same learner invent actions on the second machine?

The [bounded learner](streaming-function-discovery.md)
gained from replacing parts of its own answers with new
actions. The [earlier compression experiment](basis-growth-mdl.md)
found a large branching penalty on typed lists. Does
pricing the new functions using the same online statistics
pay that cost when every primitive is charged? There is
no interpreter shortcut here. The learner must get more
out of an equal budget by changing the order of search.

* Use the same originals, changed goals, type bound, joint
  features, initial prices and known-length updates as
  above. Use [the same candidate counters and price
  estimator](../experiments/search_prices.py). On a chain
  the analog of a subtree is a contiguous sequence. Count
  sequences of two to seven primitive actions at most once
  per path. Choose those saving the most tokens using the
  same rule as on stack trees with one argument. Keep the
  16× table with a cap of 96 functions. Also test limiting
  active additions to 8 or 24 while keeping the statistics.
* For a simple control on the cost of extra branches, allow
  a learned function only as the last step. Its result type
  must match the goal, and it may end the search but does
  not enqueue new nodes. Use the base type bound for this
  control only if admissible, otherwise lower it with all
  available final steps. Charge every primitive actually
  attempted, including calls within failed chains. Never
  expose intermediate results or reuse execution results
  across requests. Record and replay expanded actions.
* Screen at 1024 on the original seed 0. Compare to a fresh
  price-only learner, including the entire job. Predict a
  gain concentrated on distance 4+. Require at least half
  a point overall with positive 4+ or a saving of 10% on
  both clocks at no lower accuracy to pursue replication
  on more seeds and changed goals. For a positive result
  require the original paired and timing checks against
  prices alone. Cover higher costs with 6.25%, 12.5%, 25%,
  then 50% extra primitive calls if needed. No traced model
  selection from this comparison.

### Which parts transfer?

[![Learning from search on two machines](../reports/traced-open-search-20261220/transfer.png)](../reports/traced-open-search-20261220/transfer.png)

The most portable result so far is learning an action's
cost from its occurrence in the solver's own submission.
On typed lists, even counting alone improves on uniform
search with extra calls. On the [traced stream](streaming-function-discovery.md#changing-the-action-set-during-learning),
the same learner also benefits from creating new operations.
Whether a solver can usefully change its action space
depends on the cost of adding a branch and how often the
new action helps. The [traced dev comparison](traced-counterexample-teacher.md#training-and-one-dev-pass)
uses grades during learning and charges all training to
one pass. The streams learn from their own submissions
only. Accuracy levels across these settings are not
comparable. The figure compares each intervention with
its own control. It shows selected results at longer
budgets. See the shorter-budget limits above.

Source files for the figure are `launch/plot-transfer.py`,
`cd-extra-costs.json`, `cd-summary.json`,
`cd-prev-1500-summary.json`, `bo-orders.json` and
`d{u,t}-check.json` in the campaign directory.

### Invented functions cost more opportunities on typed lists

**The pricing rule transferred. The extra actions did not.**
The control with no library reproduces 100% of the original
seed 0 answers and work counts. All searches used 1024
primitive calls. When a chain is tried, each primitive
consumes a call, including exceptions and work duplicated
by the underlying search. Final-only chains can succeed
but cannot add intermediate states to the queue. Their
edges participate in the type bound when eligible.

| Active limit | Eligible | Solve | Change on 4+, points | Calls inside chains | Share of answers using chains | CPU s | Elapsed s |
|---|---|---:|---:|---:|---:|---:|---:|
| None | — | 45.05% | — | 0.00% | 0.00% | 47.10 | 7.18 |
| 8 | All | 44.04% | −1.18 | 9.51% | 4.11% | 46.35 | 6.93 |
| 96 | All | 43.88% | −1.34 | 13.42% | 6.55% | 46.29 | 6.98 |
| 8 | Final | 44.68% | −0.42 | 7.87% | 1.79% | 46.27 | 6.95 |
| 96 | Final | 44.31% | −0.84 | 11.09% | 3.00% | 45.33 | 6.77 |

At limit 24 the scores equal those at 96. The unrestricted
96 variant changes accuracy by −1.17 points [−1.76, −0.59].
Even restricting to final steps at limit 8 gives −0.37
[−0.80, 0.00]. None pass the replication screen. The
intervals cover roots in this order only. A high fraction
of the call budget goes to chains compared with their
share of successful answers. This is descriptive and
does not measure the value of an individual call.
Expanded paths replayed and their selected definitions,
primitive budgets and training prefixes all checked.
See `launch/{typed-chain-pilot.sh,typed-chains-cell.sh,typed-chains.py,chaincheck.py}`,
`dx-chains.json` and `dx0-1024-*.{json,rows.jsonl}`.

### Is repeated work responsible?

An action can usefully change the order of execution
without needing to repeat earlier calculations. Cache
primitive results for this request only, keyed by action
and the same state identity used for search. Share both
successes and failures between a chain and single steps.
Charge every cache miss one call, all hits their actual
lookup time. Do not change learned costs, eligibility,
or the visible intermediate states. Include a control
that still debits hits to check identical answers and
prefixes. Try the largest library and the small final
library, and a version that only caches operations
that occur in active chains. Compare to the original
uncached price learner on the same seed. I expect a
smaller loss per call, but a trade against elapsed
time if cache lookups are expensive. Apply the same
screen to any solve or efficiency gain. A nominal tie
in calls without cost coverage is insufficient.

### Sharing repeated work recovers part of the loss

With the 96 limit and every cache hit still charged, 9.68%
of requested primitive calls were repeats. All actions,
grades, budgets and update digests matched the original
exactly. Allowing hits for free in the **call** budget,
while charging the actual time, gives the following.
Each cache is per question. Keys preserve signed zero.

| Method | Solve | 4+ change in points | Cache hits | CPU vs prices | Elapsed vs prices |
|---|---:|---:|---:|---:|---:|
| Prices | 45.05% | — | — | — | — |
| Active everywhere, 96 | 44.47% | −0.67 | 11.02% | +43.63% | +35.28% |
| Only cache chain operations | 44.47% | −0.67 | 11.02% | +16.61% | +10.07% |
| Final only, 8 | 45.16% | +0.17 | 7.05% | +35.27% | +27.31% |
| Only cache chain operations | 45.16% | +0.17 | 7.05% | +8.40% | +3.70% |

The unrestricted loss narrows from 1.17 to 0.59 points,
with the remaining change at −0.59 [−1.12, −0.05].
Final-only improves from 44.68% to 45.16%, a difference
of +0.11 [−0.27, 0.48] from prices alone, at higher
cost. Neither passes the gate. Keep the simpler price
learner for this machine. These experiments do not
exclude benefits from other ways to find new operations.
All expanded solutions and training prefixes checked.
See `launch/{typed-reuse-pilot.sh,typed-memo-cell.sh,typed-memo.py,memocheck.py}`,
`dz-chains.json` and `dz0-1024-*.{json,rows.jsonl}`.

## Before changing the teacher on typed lists

The stack [student that finishes the easy teacher's work](traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate)
has access to inventions and checks on hidden
examples. Does a change of teacher also work
without either? Test just the schedule here.
Typed lists have an explicit type graph, a
different search and no held-out examples to
grade. The check is execution against the
requested outputs.

* Use both existing discovery streams, with
  the smallest and largest destination digests
  for the same roots. Learn separately from
  scratch on each. Split by root digest modulo
  three. Exclude each fold from practice in
  turn and only evaluate on that fold.
  Distance and root are for evaluation and
  splitting only.
* Search with uniform primitive prices and
  the type bound. Compare stopping at 256
  calls, continuing to 384 or 1024, and
  **restarting** unsuccessful 256 searches
  with the type and relation learner fit on
  the early successes. Give the student 128
  calls, or 256 as a sensitivity check. No
  inventions. Refit from all successful
  paths, one per request. Execute each
  returned path independently. Count failed
  calls and repeated work. A verified early
  answer stands.
* Evaluate the fresh learner on excluded
  roots at 256 and 1024. Average both budgets
  and both streams, resampling the same roots
  together. Show distance 4+ separately and
  each stream. Compare the share of remaining
  practice requests solved with 128 calls
  with the teacher continuing to 384 and to
  1024. Check a prefix against an independent
  short run.
* Expect the 128 student to beat the equal
  limit continuation on the remaining requests
  and retain transfer with at least 40% fewer
  practice calls than 1024. Advance to timed
  comparison if it also loses at most 0.25
  points overall and 0.50 at 4+ versus 1024,
  and beats stopping at 256. Report paired
  95% intervals. A call screen alone cannot
  establish a saving in time. No dev or test.
  Prefix `d28pc`. 2026-12-30 Pacific.

## A short student restart loses on typed lists

![Changing who finishes practice with a different search engine](../reports/learning-value-20261221/changing-the-teacher-on-typed-lists.png)

**Changing teachers alone did not travel.**
On requests left after 256 calls, the student
recovered 3.61% against 3.78% by just continuing
for the same extra allowance. Relearning on
the result solved 40.45% on new inputs. The
gain against stopping early was −0.03 points
[−0.29, +0.23] despite using more calls.

| Practice | Relative calls | Recovered | New inputs | 4+ |
|---|---:|---:|---:|---:|
| Full, 1024 | 100.00% | 12.66% | 41.30% | 10.86% |
| Stop at 256 | 28.33% | 0.00% | 40.48% | 10.00% |
| Continue to 384 | 40.97% | 3.78% | 40.66% | 10.17% |
| Restart with student, 128 | 41.04% | 3.61% | 40.45% | 10.21% |
| Restart with student, 256 | 53.17% | 8.26% | 40.72% | 10.58% |

* Against full practice, the 128 student lost
  0.85 points [−1.20, −0.51] overall and 0.65
  [−1.09, −0.21] at 4+. The overall change was
  −1.22 [−1.76, −0.69] on the original requests
  and −0.48 [−0.93, −0.03] after changing the
  destination. Giving the student 256 still
  lost 0.59 points [−0.92, −0.25] pooled.
  No timing claim.
* Deployment averages 256 and 1024, on
  excluded roots from discovery only.
  Replayed all returned paths and checked
  the short search against the longer search
  stopped at the same budget. Averages
  include both destinations. Resampled each
  root with both destinations and limits
  together. Training folds overlap. No tune,
  dev or test. Registration `9b34fc44`.
  See `checkpoints/learning-value-20261221/`
  for `d28pc.log`, `d28pc-results.json`,
  `d28pc-deep-uniform.json`,
  `d28pc-deep2-uniform.json` and
  `launch/d28pcgrid.py`. 2026-12-30 Pacific.

## Before measuring what the student repeats

Would remembering the teacher's computations
change the result? A policy update can change
the order without changing the execution of
a particular operation on a particular input.
Test a favorable case for retention before
engineering storage and retrieval.

* Recover the same first pass and provisional
  learner independently in each fold. For
  each unfinished request, log all attempted
  calls including failures in the first
  search. During the restart, identify repeats
  by operation name and exact input state
  within that request, distinguishing signed
  zero and ordering. Recompute every call and
  check its result or failure. No shared cache
  between tasks. Reproduce the original
  charged 128 and 256 results.
* Then debit only previously unseen calls.
  Measure the recovery rate after 128 and
  256 new calls. Refit on these solutions
  and score as before. Compare to continuing
  the teacher at equal limits, including a
  512 control, and show the change from
  paying twice. Apply the same paired
  intervals and withheld roots. Charge
  all first searches, even unsuccessful ones.
* Expect at least 25% repeats by 128, more
  recovery with reuse than continuing to
  384, and a positive point change over the
  old restart on new requests. Try a live
  implementation only if within 0.25 points
  overall and 0.50 at 4+ of full practice
  with at least 40% fewer calls and ahead
  of continuing at equal limits. This is
  optimistic for time because it ignores
  storage and lookup. No dev or test.
  Prefix `d28pf`. 2026-12-30 Pacific.

## Free repeats recover practice solutions but little transfer

![Replayed executions on typed lists](../reports/learning-value-20261221/giving-the-learner-its-past-executions.png)

**The new search repeated 80.75% of its calls
at 128.** Even with perfect recall at no cost,
solving more practice requests led to only
+0.12 points [−0.15, +0.39] on other inputs.
At 256, with 59.74% repeats, the student
recovered slightly more than the original
full teacher using 51.94% of the calls, yet
lost 0.56 points [−0.88, −0.23] on new inputs.
Skip the live cache for this purpose.

| Practice after 256 | Relative calls | Recovered | New inputs | 4+ |
|---|---:|---:|---:|---:|
| Teacher to 1024 | 100.00% | 12.66% | 41.30% | 10.86% |
| Continue for 128 | 40.97% | 3.78% | 40.66% | 10.17% |
| Student, 128 | 41.04% | 3.61% | 40.45% | 10.21% |
| Free repeats, 128 | 40.48% | 9.17% | 40.57% | 10.40% |
| Continue for 256 | 53.24% | 5.98% | 40.97% | 10.33% |
| Student, 256 | 53.17% | 8.26% | 40.72% | 10.58% |
| Free repeats, 256 | 51.94% | 12.77% | 40.74% | 10.61% |

* Free repeats at 128 gained 0.48 points
  [+0.05, +0.90] on original destinations
  and lost 0.24 [−0.59, +0.11] on changed
  destinations. Against just continuing,
  pooled changes were −0.09 [−0.41, +0.23]
  at 128 and −0.23 [−0.57, +0.12] at 256.
  At 4+ those contrasts were +0.23 and +0.27.
  Intervals pair both destinations and search
  limits by input root.
* Recomputed each call, including failures.
  Checked matching operations, ordered input
  values with signed zeros, results or
  exception classes. Excluded repeats from
  the simulated allowance. Verified the
  original prefix, charged restarts and
  fitted parameters. All returned chains
  replayed. No storage or lookup charges.
  [Earlier live retries](traced-unfinished-requests.md#accounting-for-the-cost-of-keeping-a-search-open)
  measured how expensive those could be in
  a different setting.
* Discovery split only. Registration
  `5069582e`. Under
  `checkpoints/learning-value-20261221/` see
  `d28pf.log`, `d28pf-results.json`,
  `d28pf-deep-repeats.json`,
  `d28pf-deep2-repeats.json`,
  `launch/d28pfgrid.py` and `launch/d28pcgrid.py`.
  2026-12-30 Pacific.

## Before separating which questions were solved from how they were solved

Both [stack](traced-sampling-deep-practice.md#changing-teachers-saves-time-with-a-loss-on-longer-problems)
and [typed list](#free-repeats-recover-practice-solutions-but-little-transfer)
students found about as many practice answers
as longer uniform or fixed-price search.
What is the cost of training on problems the
new model already knows how to solve?

* Reuse those practice histories without new
  exploration. Compare the original teacher
  to the library student in 10k on stack, and
  to the student with 256 new calls on typed
  lists. Both use the same prefix as their
  respective teachers. Reconstruct all the
  original fits and check the extremes before
  interpreting any change.
* Build a common intervention on the verified
  lessons. Vary which requests supply solutions
  and which solution is taught when both
  solvers got one. A unique solution is used
  only if its request is selected. Compare
  also the union of successes with either
  shared solution. Retain request order,
  independent price estimation, and, on stack,
  the full final library induction. Recheck
  exclusion and answers.
* Average the difference from changing either
  factor over both settings of the other.
  Report the interaction and effect of the
  union. Use the same excluded inputs,
  both deployment limits and paired 95%
  intervals by source or root as in the
  original experiments. Analyze the typed
  destinations separately as well as together.
  Include the overlap of solved practice
  requests after the shared prefix and how
  often the shared answers differ.
* Expect the loss on typed lists to come
  mainly from **which requests** supplied
  lessons. Predict a smaller selection loss
  on stack. Require a negative upper 95%
  bound for selection on typed lists and a
  larger point loss than the answer effect
  to pursue correcting selection. Consider
  more exploration only if the union wins
  by at least 0.50 points over the student
  with a positive lower bound and no 4+ loss.
  These are diagnostics with access to both
  histories. No cost claim, tune, dev or test.
  Prefix `d28ph`. 2026-12-30 Pacific.

## A bias in which requests get solved can survive retraining

![Changing the training requests separately from changing their answers](../reports/learning-value-20261221/which-solutions-the-student-teaches.png)

**Recovering as many answers did not recover
the same knowledge.** On typed lists, holding
the answer choice fixed and changing which
requests supplied training solutions lost
0.48 points [−0.78, −0.17]. The loss from
changing how shared answers were written was
0.08 [−0.20, +0.03]. The difference was
−0.40 [−0.73, −0.07]. On stack neither
component had a clear overall effect.

| Verified practice requests | Answer on shared successes | Typed lists | Typed 4+ | Stack | Stack 4+ |
|---|---|---:|---:|---:|---:|
| Teacher | Teacher | 41.30% | 10.86% | 76.94% | 63.97% |
| Teacher | Student | 41.26% | 10.73% | 76.89% | 63.34% |
| Student | Teacher | 40.86% | 10.81% | 77.13% | 63.20% |
| Student | Student | 40.74% | 10.61% | 77.16% | 63.69% |
| Union | Teacher | 41.18% | 10.98% | 77.42% | 64.54% |
| Union | Student | 41.17% | 10.92% | 77.45% | 64.68% |

* On typed lists the selection effects were
  −0.55 and −0.41 points on the original and
  changed destinations. At 4+ pooled, the
  expression effect was larger, −0.17
  [−0.33, −0.02] against −0.08 [−0.48, +0.32]
  for selection. On stack, selection gave
  +0.23 [−0.37, +0.83] overall and −0.21
  [−1.36, +0.95] at 4+. Corresponding
  expression effects were −0.01 [−0.40, +0.37]
  and −0.07 [−0.92, +0.76]. Each averages
  over both settings of the other factor.
  The [earlier test of expressions](traced-inventing-small-functions.md#earlier-inventions-change-which-lessons-survive)
  used a different control, a student with
  the same prices and calls disabled.
* Among pending typed requests, the teacher
  solved 12.66%, the student 12.77%, and both
  9.17%. Of the shared successes 11.16% had
  different paths. On stack the corresponding
  rates were 24.49%, 26.80% and 14.64%, with
  different normalized trees in 47.80%.
* **Do not pay for both searches on this
  evidence.** Adding teacher-only lessons to
  student practice gave +0.43 [0.15, 0.70]
  on typed lists and +0.29 [−0.29, +0.86]
  on stack, both below the 0.50 point target.
  The stack 4+ change of +0.98 [0.07, 1.98]
  is suggestive. These are interventions on
  recorded experience with no cost claim.
* Reconstructed the original fits, checked
  excluded roots or source programs and
  independently replayed answers. Paired
  95% intervals include all budgets and
  both typed destinations together. No tune,
  dev or test. Registration `9ba07ded`.
  See `checkpoints/learning-value-20261221/`
  for `d28ph-results.json`, `d28phs-results.json`,
  `d28phs-fits.json`, `d28ph.log`, `d28phs.log`,
  `launch/d28phcore.py`, `launch/d28phtyped.py`,
  `launch/d28phstack.py`, `launch/d28pcgrid.py`
  and `launch/d28oyfix.py`. 2026-12-30 Pacific.

## Before discounting lessons favored by the student

A learner may find more programs using the
operations it already expects, then learn to
expect them even more. Can it recognize that
preference from its **own** prices? This is a
different question from [matching request
features](traced-matching-demand.md#weighting-the-discarded-examples-fails-the-control).
[Learning from logged choices](https://proceedings.mlr.press/v37/swaminathan15.html)
motivates adjusting for how feedback arrived.
As in [deterministic logging](https://aclanthology.org/D17-1272/),
we have no randomized action propensities.
The following heuristic has no guarantee of
unbiased estimation.

* Use the student, prefix, pending requests,
  budgets and folds of [the selection study](#a-bias-in-which-requests-get-solved-can-survive-retraining).
  For a solution compute the average of
  (initial price minus student price) / 2
  over its operations. Use rounded solver
  prices on the same original vocabulary.
  Expand learned functions first and exclude
  copy instructions. A positive value means
  that the student made those calls cheaper.
* Center the score over later student lessons.
  Weight each such lesson by the exponential
  of the negative centered score, clipped to
  [0.25, 4]. Normalize to keep the original
  total number of priced actions taught by
  those lessons. Leave early lessons, feature
  normalization in the stack fit, and library
  induction unchanged. On typed lists weight
  every contribution to the action moments.
  Compare the opposite sign, the same factors
  permuted across late requests (seed 0), and
  ordinary training. Reconstruct unweighted
  fits and grade independently. No extra
  teacher requests enter the intervention.
* Separately, using both histories, measure
  how often a student-only success scores
  higher than a teacher-only success within
  the same fold, with ties worth half. Check
  whether reweighting reduces squared
  Hellinger distance from the teacher's
  late action distribution in the common
  vocabulary. Report the typed destinations
  separately. Compare new solves at both
  earlier budgets, pairing by root or
  generating source.
* Expect at least 65% correct ordering on
  typed lists, reduced distance, and recovery
  of at least half the observed 0.48-point
  selection loss. Advance only with a positive
  lower 95% solve bound over ordinary weight,
  a lead over both controls and no 4+ loss.
  Test transfer to stack using the same rule
  and require the same solve test for a
  cross-machine claim. No time claim, tune,
  dev or locked test. Prefix `d28pj`.
  2026-12-30 Pacific.

## Before testing the discount on fresh goals

On typed lists the discount moved 40.74% to
41.02% on the original pair of goals. Its
+0.13 point lead over a shuffle remained
uncertain. Does it help because the weights
go to the right requests?

* Freeze the typed training fits. Test on
  other goals from the same discovery roots.
  Keep the earlier split by input root. Select
  up to six other goals per root in the order
  of the SHA256 of each task ID with prefix
  `d28pk:`. Drop any goal equal to a previous
  goal or one already selected for that input.
  Do not select on difficulty. Check the
  original model digests before scoring.
* Use the original student, the discount,
  the opposite sign, the full uniform teacher
  and the mean of four shuffled controls
  (seeds 0 through 3). Keep lesson weights,
  search, features, training sources and
  the 256 and 1024 limits fixed. Use both
  training fits on every new goal from
  their excluded roots. Bootstrap by root
  across budgets, fits and new goals. Also
  show results for each original fit and
  each budget. Independently replay successes.
* Expect the discount to gain 0.20 points
  over the student. To credit targeting
  require positive lower 95% bounds over
  ordinary weight, mean shuffle and opposite
  sign, with no overall loss at 4+. Report
  distance to the full teacher separately.
  These are new goals on familiar roots,
  conditional on earlier fits, with no time
  claim. No dev or locked test. Prefix
  `d28pk`. 2026-12-30 Pacific.

## The price change identifies the solver better than it guides learning

![Discounting lessons favored by the student](../reports/learning-value-20261221/discounting-the-students-favorite-operations.png)

**A small gain on typed lists, none on stack.**
When comparing a student-only practice
success to a teacher-only success, the first
had a larger average drop in operation price
95.89% of the time on typed lists and 81.53%
on stack, with ties split. Discounting these
lessons in retraining gained 0.28 points
[+0.04, +0.52] on typed lists and lost 0.19
[−0.56, +0.15] on stack. The effect of
targeting the right lessons remains unclear.

| Weight for late lessons | Typed A | Typed B | Pooled | Typed 4+ | Stack | Stack 4+ | Stack wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 41.28% | 40.21% | 40.74% | 10.61% | 77.16% | 63.69% | 17.85% |
| Discount favored calls | 41.62% | 40.43% | 41.02% | 10.88% | 76.96% | 63.48% | 17.92% |
| Favor them further | 41.06% | 40.16% | 40.61% | 10.65% | 76.96% | 63.27% | 18.02% |
| Shuffle the discount | 41.41% | 40.37% | 40.89% | 10.81% | 77.13% | 63.41% | 17.80% |

* Typed lists passed the initial screen.
  Discounting beat the opposite sign by +0.41
  [+0.12, +0.70] but led the shuffle by only
  +0.13 [−0.12, +0.37]. The solve change
  over ordinary training was +0.35
  [+0.03, +0.66] on the original destination,
  +0.21 [−0.13, +0.56] on the alternative
  and +0.27 [−0.04, +0.60] on pooled 4+.
  [Test fresh destinations](#before-testing-the-discount-on-fresh-goals)
  before crediting targeted weights.
* Pooled squared Hellinger distance to the
  teacher's late operation frequencies dropped
  8.18% on typed lists but rose 1.49% for the
  alternative destination alone. It rose
  1.92% on stack, where neither selection
  nor expression showed a clear loss in the
  [preceding study](#a-bias-in-which-requests-get-solved-can-survive-retraining).
  On stack the change vs shuffle was −0.17
  [−0.57, +0.22] and vs the opposite sign
  0.00 [−0.51, +0.51]. Keep ordinary weights.
* Used both histories for diagnosis only.
  Weights require the student's own late
  successes and the prices that found them.
  Kept the total weight of late actions
  constant. Reconstructed ordinary fits,
  checked separation and replayed submitted
  solutions. Paired 95% intervals group
  budgets and fits by input root or generating
  source. No time claim, tune, dev or test.
  Registration `1e80aea5`. In
  `checkpoints/learning-value-20261221/`
  see `d28pj-results.json`, `d28pjs-fits.json`,
  `d28pjs-results.json`, `d28pj.log`,
  `d28pjs.log`, `launch/d28pjcore.py`,
  `launch/d28pjtyped.py`, `launch/d28pjstack.py`,
  `launch/d28phcore.py` and `launch/d28oyfix.py`.
  2026-12-30 Pacific.

## Discounting favored calls helps on fresh goals for typed lists

![The discount on other destinations from the same roots](../reports/learning-value-20261221/discounting-on-fresh-goals.png)

**Which answers get discounted matters here.**
Against the unweighted student, targeted
weights gained 0.19 points [+0.09, +0.28].
They beat mean shuffled weights by 0.18
[+0.10, +0.27] and favoring the same
programs by 0.28 [+0.16, +0.40].
The prediction was +0.20. All the tests
for targeting passed. The [stack result](#the-price-change-identifies-the-solver-better-than-it-guides-learning)
still rules out a claim of demonstrated
transfer to that machine.

| Model on new goals | Fit A | Fit B | Pooled | 4+ | At 256 | At 1024 |
|---|---:|---:|---:|---:|---:|---:|
| Student | 40.87% | 40.56% | 40.72% | 11.24% | 35.75% | 45.68% |
| Discount | 41.07% | 40.74% | 40.90% | 11.32% | 35.89% | 45.92% |
| Mean shuffle | 40.86% | 40.57% | 40.72% | 11.23% | 35.74% | 45.69% |
| Opposite sign | 40.78% | 40.47% | 40.62% | 11.21% | 35.58% | 45.67% |
| Full teacher | 41.24% | 41.07% | 41.16% | 11.25% | 36.10% | 46.21% |

* The pooled change vs the student at 4+
  was +0.08 [−0.04, +0.19]. At 256 it was
  −0.03 [−0.17, +0.12] on that subset, at
  1024 +0.18 [−0.01, +0.37]. Overall gains
  vs ordinary training were +0.20
  [+0.05, +0.34] using fit A and +0.18
  [+0.05, +0.30] using B. Pooled shuffled
  controls ranged from 40.70% to 40.75%.
  Differences computed before rounding.
* **The full teacher still leads.** The
  discount left a gap of 0.25 points
  [0.12, 0.39], down from 0.44 [0.30, 0.58].
  It teaches with the same student searches.
  This evidence concerns the [experiment
  with free repeated calls](#free-repeats-recover-practice-solutions-but-little-transfer).
  No claim about paid compute or live speed.
* Selected independent goals for 100% of
  eligible discovery roots with no goal in
  common with either original panel on its
  root. The same new inputs and targets
  evaluated fits trained on the original
  destinations A and B, respectively. All
  training excluded that root. Verified
  digests and split, checked shuffled weights
  and replayed successes. Paired 95% intervals
  group by input root across all goals,
  budgets and fits. The training fits and
  roots are reused. No dev or test.
* Registration `a18cbd12`. Under
  `checkpoints/learning-value-20261221/`
  see `d28pk-results.json`, `d28pk-deep0.json`,
  `d28pk-deep20.json`, `d28pk.log`,
  `launch/d28pkgrid.py`, `launch/d28pjtyped.py`
  and `launch/d28pcgrid.py`. 2026-12-30 Pacific.
