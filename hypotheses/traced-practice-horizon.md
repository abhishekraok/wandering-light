# When has the solver practised enough?

## Before freezing the early learners, 2026-12-25 Pacific

**Try stopping early.** [Selecting half the questions](traced-choosing-questions.md)
spends time estimating which ones would help. A learner might
simply take the first part of a stream, stop updating and spend
the balance on deeper search. This makes no assumption about
the inputs or how to compare them. The answer could depend on
[how many future problems share a training bill](https://proceedings.mlr.press/v235/sardana24a.html).

* Rebuild the [bounded learner](traced-stream-statistics.md)
  from its own logged submissions at the original update
  boundaries. Start from equal prices. Consider ungraded
  forward practice, ungraded two-way practice and
  [forward practice with corrections](traced-learning-from-corrections.md).
  Use the same training streams as before, 50k attempts,
  shuffled orders 0, 1, 2. Use only submitted paths for
  ungraded learners, and only accepted solutions in the
  corrected one. Check each snapshot against the next
  update's digest, vocabulary and extra definitions, and
  reproduce the final model numerically. Plot position by
  the average share of the training stream already seen.
* Evaluate snapshots on all of tune. Use the same one-call
  learned backward rules, delayed execution, caching, 10%
  joins and lifts. Compare 10k and 50k, including no
  practice and full practice. Begin with every boundary on
  order 0. Repeat the last two partial prefixes and the
  final estimate on the other orders. Report the share
  of the gain over no practice preserved, including 4+
  accuracy. Predict the last partial prefix retains
  at least 80% of the solve gain at 50k and the previous
  one at least 50%, even without grades. Separate the
  costs of replay from estimates of what an actual short
  practice session would cost.
* If a partial prefix retains 80% of the gain with a
  loss under two points at both budgets, measure the cost
  from scratch with that stopping rule. Contrast to the
  ordinary full stream, to keeping the corresponding
  fraction from every batch at random, and to active
  selection at a comparable share. Include an implementation
  that consumes only visible examples when learning from
  submissions. Any diagnostic replay of ungraded training
  happens separately. No held-out grades enter that learner.
  Keep evaluation grading in every deployment budget.
* Include complete training and inverse discovery in the
  job. At 50k, then 10k for the complete practice reference,
  reinvest in the cheaper method by increasing deployment
  attempts by 25%, 50%, 100% and doubling again until the
  reference is covered on both CPU and elapsed clocks.
  Report last affordable and first covering caps. The
  screen to continue requires a positive lower paired
  95% bound on solve gain, better 4+ accuracy and both
  bills no higher. To credit selection it needs to improve
  on stopping early. Require replication on excluded source
  groups with independent fits before proposing a dev test.
  Do not train on tune or dev. No locked test.

See `checkpoints/learning-value-20261221/` in the main
checkout for the private pilot and its inputs.

## Reconstructing practice, 2026-12-25 Pacific

All stored training digests, numerical state sizes, extra
definitions and word lists reproduce at every boundary for
each training recipe and order. The final estimates match
the original arrays exactly. The reconstruction used shown
features and the paths accepted by each configured rule.
It checked order and group membership, payload and stream
digests and the original independent audits. It used
separate cores during other work. Rebuilding a snapshot
from a log does not measure the cost of earning its labels.

See `launch/prefixes.py`, `px-prefixes.json`,
`px-prep.{time,log}` and `px?-{b,f,r}*.npz`. Letters b, f
and r distinguish ungraded two-way, ungraded forward and
corrected forward practice, respectively.

## Much of the gain arrives early

![Freezing models early](../reports/learning-value-20261221/practice-prefix.png)

**Dropping the final batch preserves 87.9% to 90.5% of
the gain at 50k.** The corresponding shares at 10k range
from 84.8% to 97.0%. These are ratios of differences in
mean solve rate over orders, relative to a solver with
equal prices and the same discovered reverse rules. More
is lost on longer requests.

| Training before deployment | Practice share | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|---:|
| None | 0.00% | 56.70% | 39.82% | 62.54% | 48.67% |
| Ungraded forward | 28.20% | 66.55% | 50.44% | 70.22% | 56.93% |
| | 55.63% | 67.81% | 51.62% | 71.71% | 60.47% |
| | 100.00% | 68.16% | 53.10% | 72.74% | 63.72% |
| Ungraded two-way | 28.20% | 66.21% | 48.38% | 70.45% | 57.23% |
| | 55.63% | 67.58% | 51.33% | 71.25% | 59.59% |
| | 100.00% | 68.38% | 54.28% | 72.16% | 62.83% |
| Corrected forward | 28.20% | 66.67% | 49.26% | 71.94% | 59.88% |
| | 55.63% | 67.58% | 50.15% | 72.51% | 61.65% |
| | 100.00% | 69.53% | 54.87% | 73.88% | 65.19% |

Only the 55.63% prefix passes both solve screens, for
each of the three learners. See `launch/{price-prefixes-pxt.sh,prefix_eval.py}`,
`pxt-read.json` and the corresponding deployment audits.

### Live comparison

Freeze after five nonempty batches. Run ungraded
training from visible pairs only, both forward and two-way.
Verify the full and prefix trajectories against the stock
runs, and compare the frozen weights against replay. Compare
to selecting 50% per batch at random, by estimated information
and by information times likely yield. For the last use the
probability of submitting any program. On the corrected
forward stream use the previous fully paid comparisons on
the same orders and the same counterexample procedure. Report
the difference in practice fractions. Keep the registered
cost tests with median paired job costs across orders.
For the ungraded trainer separately verify that its input
need contain no hidden pairs. Never use initial replay
cost as the price of practice.

## Replaying practice without access to grades, 2026-12-26 Pacific

**The original decisions and final weights reproduce from
shown examples alone, given the order.** Reran the first
five batches of ungraded forward training in order zero
with the reference programs, extra examples, source code,
task lengths and original tags absent. The projected payload
retains request identifiers, split, shown inputs and outputs
and a fixed set of dummy tags. Keep the disjoint scheduling
constraint by giving the trainer a route file containing only
source identifiers and the rank of each previously assigned
group. Computing those groups originally used solution code.
The learner requires none of the code to reproduce a given
schedule.

The resulting submissions, action paths, attempts, executions
and search terminations have 100% agreement with the original
training prefix. The learned definitions, word order, estimates,
training digest and numerical state size match exactly. All
grade fields are empty until the separate audit. Compared
to the stored prefix in `px0-f4.npz`. This checks what the
learner needs to see. Exclude these diagnostic timings from
budget comparisons. See `launch/pvhidden.py`,
`pv-projection.json`, `pv-blind.json`,
`audit-pv-blind.json` and `pv-blind-check.json`.

### Reproduction in the shared runner, before measuring

Expose the same ungraded learner without private adapters.
A stream file maps anonymous source identifiers to group
ranks, with no reference code. Keep the original training
subset, order, equal initial prices, growing library and
doubling schedule. Check that the policy at the end of the
fifth nonempty batch exactly reproduces the stripped replay
above. Then verify final weights and every submission for
one full order of learning with backward steps. Independently
audit using the original training payload only after learning.
Keep ungraded outcomes empty until then. This tests the
implementation and the data that the learner consumes.
It makes no new estimate of deployment accuracy or savings.
In particular, deriving an order in advance cannot be used
to claim a saving over methods paying for grouping.

### The shared runner reproduces training without access to grades

**The same code now trains from shown pairs alone.**
See the [guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
for `--feedback ungraded` and `--stream-batches`.
Reconstructed 100% of the original schedules using only
integer group ranks and request IDs after deriving the
split. The learner reads neither solution code nor
additional examples. Grades are null on both submissions
and misses. Its independent replay runs afterwards.

For order zero, the short forward stream and the full
stream using learned backward steps reproduce 100% of
the submitted paths, programs, work, stages and terminations.
Model arrays match bit for bit. Library definitions, names,
state size and training digests also match. Timing here is
a diagnostic only. This permits a [comparison of practice
with learning on first encounters](traced-learning-during-service.md)
without making the offline learner pay for training grades
it never uses.

See [the implementation](../experiments/traced_fragments/stream.py),
[runner](../experiments/traced_fragments/run.py) and
[tests](../tests/test_traced_fragment_stream.py) at
`e7c1507`. Checkpoints and evidence in
`launch/{blind-replay-raw.sh,checkguide.py,rawproof.py}`,
`guide-practice/preparation.json`, `raw-{forward,proj}.npz`,
`audit-raw-{forward,proj}.json` and `raw-verified.json`.

## A fixed stopping batch consumes more of a shorter stream

**The fifth batch is not a stable fraction of practice.**
On the [corrected forward stream](traced-choosing-questions.md)
the frozen rule saw 55.63% of available requests when
training for tune. On the smaller complements of the
excluded groups it saw 82.89%, ranging from 81.80%
to 84.00%. The random half saw 50.11%. Those methods
change both the choice of requests and the amount
of practice. The doubling policy refreshes at absolute
group milestones based on vocabulary size.

| Cost reference | Reference solves | Last affordable search | Prefix solves | 4+ | Change in points, 95% | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corrected forward 10k | 70.84% | 15k | 71.39% | 54.59% | +0.55 [0.13, 0.98] | −8.89% | −0.24% |
| Corrected forward 50k | 73.89% | 62.5k | 73.73% | 58.47% | −0.16 [−0.56, 0.23] | −8.05% | −0.35% |
| Multipass 50k | 75.69% | 200k | 75.61% | 61.28% | −0.08 [−1.08, 0.93] | −28.90% | −12.03% |

The first search covering both clocks reaches 74.28%
at 80k, 74.75% at 100k and 76.68% at 800k respectively.
These exceed the bills. Stopping after five batches
trails practising on every request at 25k by 0.86 points
[0.34, 1.39] at the primary 50k forward reference.
Requiring a common limit affordable on every order
keeps just 50k and 73.39%. Removing grouping costs
for both learners allows 75k and 74.12%. At 10k there
is no common tested prefix cap affordable in every
order. Mixing adjacent deployment limits by their mean
costs gives changes of +0.77 points at 10k and −0.03
at 50k. After ten deployments of the same size the
changes are −0.41 points at both.

Repeated each fit on complementary sources. The chosen
programs, search work and grades agree with the original
stream on its prefix. Checked both the initial submission
and the eventual training answer. See
`launch/{visiblepractice.py,qfsched.py,qfread.py,qfsens.py,qflottery.py}`,
`short-folds-qfp.log`, `qfp{10,50}-proof.json`,
`qfsP{10,50}.json`, `qflP{10,50}.json` and
`audit-qfp*.json`.

### Before controlling the share of requests

Use the first stretch of each order, stopping at exactly
the volume of the random half. Get the limit by adding
the rounded-up half of each original batch size. Preserve
every learning boundary, truncating the last batch and
exporting one final estimate. This comparison assumes
a known stream length. It does not select by difficulty
or inspect unseen features. Require exact parity against
the same training prefix of the original. Practice at 50k,
compare to the half chosen at random throughout the stream
and to practising everywhere at 25k. Use the same excluded
sources, orders, clocks, coverage grid, sensitivity tests
and solve criteria as [registered for the selectors](traced-choosing-questions.md).
At the 50k forward reference expect better cost than
the fixed batch, and similar accuracy to the random
half after buying more search. No dev. Prefix `qfh`.

## Before checking a shorter stream without external grades

The 50k live tune screen for ungraded forward learning
has closed. At the last affordable limits the learner
trained on the first five batches reaches 74.00% and
the information rule weighted by predicted submission
probability reaches 75.49%, against 72.74% for the
full stream. Both appear to pass. Check the archived
updates before interpreting. Training questions with a
useful submission may be easier to predict than those
with a **correct** submission.

* Use the same complementary training folds, orders
  and costs as in the [batch stop](#a-fixed-stopping-batch-consumes-more-of-a-shorter-stream).
  Practice forward on visible pairs without grades.
  Compare the full 50k stream to 25k throughout, the
  initial share matched exactly to the random half,
  and choosing half of each batch at random, by
  information alone, or by information times predicted
  probability of submitting. Check every submitted
  program independently after practice, outside the
  budget. No test feedback for the next batch.
* Use the [ungraded runner](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs),
  with an ID and group rank schedule. Measure generating
  the schedule from the benchmark separately and charge
  once per fold per learner. The arrival order is shared
  so this fee applies equally. Also show costs if the
  stream is supplied. Include discovery of the backward
  rules, used only on deployment. Keep the same affordable
  and covering grid as on tune. Sum across folds then use
  the median over presentation orders. Use the source
  bootstrap with all orders together.
* At the 50k deployment reference expect weighted
  selection to beat full practice but lose its margin
  over the simpler subset controls. At 10k expect
  shortening to help under most rules. Credit selection
  only with positive paired lower bounds and 4+ gains
  over full practice, both simple subsets and shallower
  practice at the primary budget. Check robustness to
  demanding both clocks fit in every order. If two-way
  ungraded practice also passes its tune screen repeat the
  comparison with that training recipe. No dev. Evidence
  prefixes `vgf`, `vgb`.

## Shortening ungraded practice helps on tune

![Keeping the initial stream or choosing a half in every batch](../reports/learning-value-20261221/visible-practice.png)

**Shorter practice buys useful search. The best way
to choose questions changes with the training solver.**
The initial stream consumes 55.63% of the requests.
The other selectors each consume 50.07%. The information
rule prefers questions that should constrain the price
estimator. Weighting this preference by the estimated
chance of a submission helps in forward practice only.

| Practice solver and rule | Same 50k | Affordable limit | Solve | 4+ | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Forward, full | 72.74% | 50k | 72.74% | 63.72% | — | — |
| Initial stream | 71.71% | 200k | 74.00% | 65.49% | −5.04% | −0.99% |
| Random | 71.48% | 200k | 73.08% | 65.19% | −11.81% | −1.36% |
| Information | 72.85% | 100k | 73.77% | 67.85% | −16.48% | −3.50% |
| Weighted | 73.54% | 200k | 75.49% | 69.32% | −11.20% | −1.10% |
| Two-way, full | 72.16% | 50k | 72.16% | 62.83% | — | — |
| Initial stream | 71.25% | 200k | 73.31% | 64.60% | −13.90% | −6.62% |
| Random | 72.05% | 200k | 74.00% | 66.96% | −19.80% | −3.58% |
| Information | 72.16% | 200k | 74.34% | 67.55% | −15.72% | −3.57% |
| Weighted | 70.79% | 200k | 73.65% | 66.37% | −22.96% | −7.56% |

* On forward practice the weighted half gains 2.75 points
  [0.65, 4.96] over full practice, 2.41 [0.57, 4.36]
  over random and 1.49 [−0.47, 3.49] over stopping at
  the prefix. Its first limit covering both clocks
  is 400k and scores 76.17%. The prefix itself gains
  1.26 points [0.12, 2.46] at its affordable limit.
* With learned backward rules also used in practice,
  the unweighted information rule gains 2.18 points
  [0.44, 4.11] and a random half gains 1.83 [0.35, 3.34].
  Both have a first covering cap of 800k, reaching
  76.06% and 74.68%. The weighted rule changes −0.34
  [−2.10, 1.39] against random at affordable limits.
  Confirm both practice recipes on excluded sources.
* With the smaller 10k full-practice reference, forward
  goes from 68.16% to 74.11% with weighted selection at
  80k, +5.96 [3.41, 8.74]. Two-way goes from 68.38%
  to 73.88% with a random half at 160k, +5.50 [2.86, 8.13].
* Separately the **externally corrected** forward prefix
  can afford 400k against 50k, scoring 74.91% against
  73.88%, +1.03 [−0.69, 2.85]. It affords 320k against
  10k, 74.91% against 69.53%, +5.38 [2.69, 8.30].
  This uses the full corrected reference `cp*-m50`
  already measured.

Timed once per order and cap. All deployments use learned
backward steps. Included scheduling, discovery and grading
new answers. Full and prefix training reproduce the recorded
paths and frozen estimates. Checked all histories and
independently graded submissions outside the training
process. The audit checks membership and order for subsets.
The loader passes through only visible examples but the
benchmark grouping stage still uses original solution code.
The [separate implementation](#the-shared-runner-reproduces-training-without-access-to-grades)
takes group ranks instead.

See `launch/{visiblepractice.py,pvsched.py,visiblecheck.py,pvpaired.py,plot-visible-practice.py}`,
`pv{f,b,r}{10,50}-read.json`, `pv-check.json`,
`audit-pv*.json`, `pv-paired.json` and
`practice-horizon-pv{f,b,r}.log`. The initial comparison
`pv-match.json` used lexical order on decimal ranks when
bootstrapping. Preserving numeric order exactly reproduces
the original intervals. Rates and group membership agree.

### A common budget for ungraded learners

The [corrected learners](traced-choosing-questions.md#does-the-advantage-depend-on-how-often-the-policy-is-used)
were sensitive to reuse and the spacing of tested
limits. Repeat the sensitivity analysis for ungraded
learning. There is no need to assume a smooth solve
curve between adjacent search limits. Randomly choose
the lower or higher limit for the whole deployment,
with probabilities determined from costs alone.
This gives an exact expectation over measured runs,
subject to timing noise. A particular job can overspend.

* Put both training solvers on the **same** full
  forward 50k practice and 50k deployment budget.
  Keep the previously registered comparisons by
  solver as primary. Compare once, twice, five times,
  ten times and in the limit of indefinite reuse of
  the frozen model. Reuse means equally costly jobs
  from the same distribution, with no new learning.
  Assume fixed deployment difficulty and charge
  ordering, discovery and practice once. Use mean
  CPU and elapsed over orders. Check both constraints
  in every order too.
* As in the earlier sensitivity, interpolate only to
  the next measured point after the largest affordable
  one. Leave a result unpriced if the grid does not
  bracket the reference. Use paired intervals over
  sources with orders held together. Show the 4+ rate
  and wrong answers. Expect simple shorter practice
  to gain on a single job and lose most of the gain
  by ten. Compare the information-weighted choice
  to random selection, the matched early prefix and
  shallower practice at each horizon. No new runs or
  change to the selection criterion. See `vgx` with
  the other evidence. 2026-12-26 Pacific.

## Matching the share does not make the early prefix reliable

![A prefix wins at median costs but falters when every order must fit](../reports/learning-value-20261221/shorten-or-skip.png)

**For a short job, halve search depth on every
question.** With the corrected forward teacher on
excluded training groups, this raised 73.89% to
74.59%, +0.70 points [0.16, 1.25]. It kept the same
100k deployment limit when both costs had to fit
for every order. All order effects were positive
(+0.68, +1.02, +0.39).

Stopping after the first 50.11% of training questions
looks good on median costs at the same 50k reference.
It affords 200k deployment, reaches 74.75% and gains
0.86 points [0.10, 1.65]. That beats the fixed batch
stop by 1.02 points [0.35, 1.71] and the random half
by 0.71 [0.13, 1.31], but differs from half depth by
only +0.16 [−0.55, 0.87]. It uses 3.68% less CPU and
just 0.33% less elapsed. Elapsed in separate orders
changes by −0.33%, +1.42% and +0.62%. A common limit
that always fits is 100k. The resulting 73.60% trails
half depth by 0.99 points [0.33, 1.66]. Choosing by
each order's own measured bills reaches 74.05%.
At 50k without reinvestment the prefix reaches 72.14%.

* With the smaller 10k reference, early stopping
  affords 80k. It improves 70.84% to 73.10% [gain
  1.44, 3.09], versus 73.08% at half depth and
  73.63% with a random half. The ordering is uncertain.
* With the larger multipass 50k reference of 75.69%,
  the prefix, random half and half depth afford 400k.
  They score 75.22%, 75.65% and 76.21%. Against half
  depth the prefix loses 0.99 points [0.39, 1.60].
* For the 50k forward budget, allowing randomized
  deployment limits that fit **in expectation** gives
  74.68% for the prefix, 74.83% for random and
  74.93% at half depth. Projecting ten equally costly
  deployments of the same model gives 72.68%, 73.03%
  and 73.60%, respectively. The full learner stays
  at 73.89%. Shortening helps most with little reuse.

These are source-paired 95% intervals, conditional on
the measured bills. Rechecked the first answers and
the answers after correction against the uncut stream,
and the share against random selection. The prefix
assumes known stream length and can end partway through
a group. The whole group stays on the training side.
No use of dev. A chart naming conflict was fixed before
rendering. See `launch/{fixedshare.py,qfhread.py,qfsched.py,qfsens.py,qflottery.py,plot-shorten-or-skip.py}`,
`equal-share-qfh.log`, `qfh{10,50}-proof.json`,
`qfsH{10,50}.json`, `qflH{10,50}.json` and
`audit-qfh*.json` in `checkpoints/learning-value-20261221/`.

## Can learning from requests alone beat spending it all on search?

Registered 2026-12-26 Pacific. **The training procedure
should work even if nobody has ever solved the practice
problems.** In the two-way ungraded comparison on
excluded training sources, halving practice to 25k and
doubling deployment to 100k reaches 74.62% against
73.63%, +0.99 points [0.50, 1.49]. This motivates a
stronger control. The learner still uses an order
derived from known solutions, and full practice could
itself be a poor use of compute.

* Repeat **25k practice, 100k deployment** in the ordinary
  runner. Give the learner only request IDs, split and the
  visible pairs on disk. Give each source ID in this file
  an integer rank in order of first appearance. Do not
  consult the original solutions even to group duplicates
  during practice. Shuffle IDs with the same three seeds
  and keep variants together. The external fold assignment
  still uses the generating solution to ensure independence
  between training and measurement. Do not interpret the
  answers during practice as held out. The only results
  that count are on disjoint sources after freezing.
* Use `--feedback ungraded`, initially equal prices,
  lifted operations, lazy search, cached calls, ridge
  updates on doubling, a final refresh and up to 96
  learned functions from a table of capacity 1536. Use
  the same discovered inverse rules for 10% joins in
  both practice and deployment. Charge for projecting
  and ordering, discovery, practice and one deployment
  including grading. Keep the independent replay outside
  all budgets. Check grades independently, reconstruct
  the updates and compare the final weights. Include
  a full 50k practice / 50k deployment check with the
  same ID-only setup.
* Give **more search** to three alternatives. Use
  handcrafted search with its original costs and joins
  (primary), equal costs with the discovered joins and
  no practice, and the same ungraded 25k learner without
  new functions. Only the last learns from requests.
  Pay for discovery wherever used. Try 100k, 125k,
  150k, 200k, 250k, 300k, 400k, 500k, 600k, 800k and
  double as needed. Compare to each first cap covering
  both CPU and elapsed. Rotate the solvers and orders,
  fresh processes for each cell. Sum over folds, then
  take medians over orders, including repeats for the
  deterministic controls. Report order sensitivity and
  wrong answers. No wall-clock stop, list decomposition
  or corrections.
* I expect at least a point gained over manual search,
  higher solve rate for length 4+, and positive effects
  for every order. Require this, a positive lower 95%
  bound paired by source, and a gain over equal-cost
  operations with discovered joins to justify checking
  learning against more search on dev. Credit the
  functions separately only with a positive lower
  bound and higher 4+ against learned prices.
  This is another comparison on the same training
  folds. No dev or locked test. Evidence prefix `arr`
  in `checkpoints/learning-value-20261221/`.

## Shorten ungraded practice before choosing what to skip

![Varying the work spent on each training request and the requests themselves](../reports/learning-value-20261221/ungraded-subsets.png)

**The information rule did not transfer.** On tune,
when practising forward, choosing the half with
high information and predicted chance of an answer
gained 2.75 points. On excluded training sources the
same choice loses 1.23 points [0.50, 2.00] at the
primary budget. A random half is 0.73 points better
[0.13, 1.32]. Practising on every question at 25k
is 1.69 points better [0.98, 2.42].

Each row pays for all practice and one deployment.
The reference pays for 50k practice and 50k on
new requests. Even the forward learner uses learned
backward steps for deployment. No external grades
or corrections in training. Numbers below use the
largest tested deployment within both median costs.

| Forward practice | Deployment | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Full | 50k | 73.71% | 58.38% | 17.71% | — | — |
| First half | 100k | 73.13% | 57.40% | 18.87% | −4.95% | −2.49% |
| Random half | 75k | 73.21% | 56.93% | 18.51% | −10.93% | −2.53% |
| Half depth | 100k | **74.17%** | 58.99% | 18.36% | −2.15% | −1.45% |
| Most information | 62.5k | 72.43% | 56.37% | 18.48% | −7.97% | −1.01% |
| Weighted information | 75k | 72.48% | 56.84% | 18.80% | −11.28% | −2.52% |

At 50k deployment without reinvestment half depth
loses 0.70 points. At 100k its gain of +0.45 points
[−0.03, 0.96] is uncertain. This cap fits in every
order. Removing the cost of constructing the common
route leaves 2.63% CPU and 3.52% elapsed savings.
Even the first cap covering both bills for the
weighted choice, 200k, scores 74.04% and costs
21.02% more CPU and 11.17% more elapsed.

With the **10k deployment reference**, half depth
buys 40k and raises 70.06% to 72.82%, +2.76 points
[2.06, 3.49]. At 4+ it raises 52.06% to 56.93%.
Wrong answers rise from 16.03% to 17.60%.
Savings are 3.16% CPU and 1.81% elapsed. All
orders fit. The early, random and weighted halves
also afford 40k and reach 71.57%, 71.85% and
71.34% respectively.

### Two-way practice

Starting at 50k deployment, half depth drops 0.37
points [−0.79, 0.03] but saves 19.54% CPU and
9.09% elapsed. **Reinvesting improves solves.**

| Two-way practice | Deployment | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Full | 50k | 73.63% | 57.96% | 17.89% | — | — |
| First half | 100k | 73.24% | 57.68% | 18.98% | −6.58% | −3.08% |
| Random half | 100k | 74.33% | 59.08% | 18.31% | −7.31% | −1.05% |
| Half depth | 100k | **74.62%** | 59.74% | 18.12% | −5.08% | −2.65% |
| Most information | 75k | 73.84% | 58.10% | 17.92% | −9.28% | −1.70% |
| Weighted information | 100k | 74.48% | 59.83% | 18.05% | −7.52% | −0.77% |

Half depth gains 0.99 points [0.50, 1.49]. Each order
fits and improves (+1.17, +1.12, +0.68). Without
the common grouping cost it saves 6.09% CPU and
6.02% elapsed. The weighted half gains 0.84 points
[0.23, 1.47] over full but only 0.15 [−0.44, 0.73]
over random and loses 0.15 [−0.78, 0.49] to half
depth. If every order must fit it affords 75k and
reaches 74.04%. There is no case here for using a
model to choose practice questions.

At the 10k reference half depth pays for 40k and
raises 70.29% to 72.89%, +2.60 points [1.92, 3.30].
Longer programs improve from 52.29% to 56.74%.
Wrong answers rise from 16.09% to 17.88%. CPU falls
9.59% and elapsed falls 4.60%. The simpler half
selections afford the same 40k. Random gets 72.58%
and the prefix gets 71.60%.

### The same budget for both practice solvers

With the [registered lottery](#a-common-budget-for-ungraded-learners),
either half-depth learner can beat full forward
practice at 50k in expectation over orders. This
sensitivity uses **all** measured deployment limits
from both grids, including 80k. The reference remains
73.71% overall, 58.38% at 4+ with 17.71% wrong.

| Equally costly deployments | Half depth forward | Half depth two-way |
|---|---:|---:|
| One | 74.23% | 74.34% |
| Two | 73.89% | 73.93% |
| Five | 73.34% | 73.72% |
| Ten | 73.16% | 73.60% |
| Negligible practice cost | 73.00% | 73.48% |

At one deployment forward improves by 0.52 points
[0.03, 1.02] and two-way by 0.62 [0.01, 1.24].
They reach 59.08% and 59.29% on 4+, with 18.37%
and 18.18% wrong. Requiring expected bills to fit
in every order brings both lower bounds below zero.
At ten deployments forward loses 0.55 points
[0.14, 0.97] and two-way changes by −0.11 [−0.73, 0.50].
The weighted learner trails its own half-depth
control at every reuse horizon under either cost rule.

These comparisons reuse the same requests. Paired
95% intervals resample sources, keep all orders
together and condition on measured timing. Checked
each schedule and updated model, independently
graded submitted programs and verified full and
prefix decisions against grouped runs that recorded
grades. Training groups only. See
`launch/{rankedpractice.py,vggrid.py,vgfirst.py,vgread.py,vgx.py,plot-ungraded-subsets.py}`,
`vg-route.json`, `ungraded-folds-{vgf,vgb}.log`,
`{vgf,vgb}{10,50}-proof.json`, `audit-vg*.json`,
`vgxf.json` and `vgx.json` in
`checkpoints/learning-value-20261221/`.
The [next comparison](#can-learning-from-requests-alone-beat-spending-it-all-on-search)
removes the need for solution metadata even for
the practice order.

## Practice without any solution metadata beats longer search

![Learning without external solutions improves solves over all the controls](../reports/learning-value-20261221/requests-alone.png)

**No answers, grades or solution-based order are
needed to learn from these practice requests.** The
learner uses its own programs, including mistakes.
Grouping duplicate solutions still matters outside
the learner for keeping the scored requests separate.
The [earlier learning rule](#can-learning-from-requests-alone-beat-spending-it-all-on-search)
passes the screen on these excluded training groups.

| Method | Deployment | Solve | 4+ | Wrong | Learner CPU | Learner elapsed |
|---|---:|---:|---:|---:|---:|---:|
| 25k practice and functions | 100k | **75.13%** | **60.11%** | 17.65% | — | — |
| Handcrafted search | 500k | 73.06% | 56.74% | 20.02% | −21.21% | −7.65% |
| Equal prices, discovered joins | 200k | 66.83% | 48.17% | 21.92% | −13.25% | −3.27% |
| 25k, learn prices alone | 100k | 73.79% | 58.29% | 19.14% | −2.29% | −1.77% |
| 50k practice and functions | 50k | 74.12% | 59.13% | 17.60% | −4.82% | −5.15% |

Negative costs mean the 25k learner spent less, counting
preparation through grading. Each control except the
prespecified double-practice check gets its first
tested limit covering both median costs.

* Against the original search the gain is **2.06 points**
  [0.83, 3.30], +3.37 [1.26, 5.55] on 4+. The gain by
  order is +2.14, +2.39 and +1.66. With equal prices
  and discovered joins alone the gap grows to 8.30
  [6.76, 9.89]. Both cost comparisons hold in every order.
* Learning functions as well as prices gains 1.33 points
  [0.56, 2.10], +1.83 [0.57, 3.11] on 4+. Costs are
  close. In the least favorable orders the learner
  spends 0.56% more CPU and 0.96% more elapsed. This is
  an effect of the complete growing learner, including
  the paths it takes while teaching itself.
* Against more practice, the gain is 1.01 [0.51, 1.53]
  with lower costs in each order. All comparisons reuse
  the training folds. Paired intervals resample sources
  across orders. Rechecked every order, accepted path,
  estimated policy and submitted program. See
  `launch/{arrival.py,arrive.py,arrsmoke.py,plot-requests-alone.py}`,
  `arrsmoke.log`, `request-only-arr.log`, `arr-verified.json`
  and `audit-arr*.json` in `checkpoints/learning-value-20261221/`.

### Before transfer to traced dev

Freeze this exact solver, budgets and comparison. Fit
on all mining sources, keeping the tuning split out.
The learner only receives the projected visible training
file and first-appearance ID ranks. Freeze before dev.
Verify disjointness by ID and generating solution, and
recheck grading, training histories and costs as above.
No learning or adjustment on dev. No locked test.

* Primary is 25k ungraded practice and 100k deployment
  against more handcrafted search. Use the same controls,
  orders, median bills, and price grid as above. Include
  projection and the measured discovery bill where used.
  The first cap covering both median clocks stays primary.
  As an extra sensitivity, keep going until covered in
  every order. At common caps check the deterministic
  solver against the previous dev runs. Use paired
  bootstrap intervals by generating source with the
  different practice orders together.
* Predict a gain of at least one point with a positive
  lower 95% bound and higher 4+ over handcrafted search.
  Also require improvement over the equal-price search
  with discovered joins to attribute value to learning
  from practice. Reserve a separate claim about functions
  for a positive lower bound and higher 4+ over price
  learning. Report wrong answers and costs. A pass
  does not establish an advantage over verified learners
  or a new long-search ceiling. File prefix `ard`.
  2026-12-26 Pacific.

## Functions help a learner trained from requests alone on dev

![Learning functions beats learning search priorities alone. The gain over handcrafted search remains uncertain.](../reports/learning-value-20261221/requests-alone-dev.png)

**The primary comparison is inconclusive. The function
comparison passes.** The training procedure receives no
solutions, grades, extra examples or external grouping.
It uses programs it finds that match the visible pairs,
including programs that would fail grading. The frozen
model solves **64.50%** on traced dev after 25k practice
and 100k deployment. This is a short, training-inclusive
budget. It is a different comparison from the
[longer dev run](traced-learning-without-requests.md#frozen-dev-transfer-with-training-charged-2026-12-25-pacific).

| Method | Deployment | Solve | 4+ | Wrong | Learner CPU | Learner elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Learn functions and prices | 100k | **64.50%** | **40.44%** | 19.06% | — | — |
| Handcrafted search, median | 300k | 63.17% | 38.33% | 22.50% | −9.46% | −0.31% |
| Handcrafted, every order | 400k | 63.50% | 39.00% | 22.83% | −27.89% | −20.54% |
| Learn prices alone | 125k | 63.06% | 38.44% | 22.06% | −10.10% | −8.73% |
| Equal prices, discovered joins | 200k | 58.17% | 34.00% | 23.67% | −15.73% | −9.23% |
| Double practice depth | 50k | 63.94% | 39.11% | 17.78% | −0.94% | −1.73% |

* Against handcrafted search the learner gains 1.33
  points [−1.12, 3.76] while giving 3.44 points fewer
  wrong answers [1.15, 5.71]. The difference at 4+
  is +2.11 [−1.88, 6.04]. At 300k the elapsed margin
  is narrow, with up to 7.93% more elapsed in a
  particular order. Giving the control 400k covers
  all orders. The changes are +1.00 [−1.51, 3.45]
  for solve and −3.78 [−6.11, −1.44] for errors.
* Against the ungraded learner that only learns
  operation prices, functions gain **1.44 points**
  [0.11, 2.80]. For 4+ they gain 2.00 [0.11, 4.05].
  Errors drop by 3.00 points [1.51, 4.55]. The
  confidence interval is conditional on the trained
  policies. Changes by presentation order are +1.50,
  −0.17 and +3.00. Costs fit in each order. At equal
  100k limits the gain is 1.72 [0.40, 3.11] but the
  learner takes 0.06% longer on median elapsed. This
  comparison allows the new functions to influence
  later practice as well as deployment.
* Against keeping equal prices and using only the
  discovered backward rules, practice gains 6.33
  [3.72, 9.04]. Against double practice with half
  the deployment allowance it gains 0.56 [−0.48, 1.63]
  and makes 1.28 points more errors [0.06, 2.56].
  The shorter practice comparison fits on median
  costs only. This is weak evidence about the best
  allocation of the ungraded budget on dev.

Used complementary teaching and scoring sets checked
by request ID and generating solution. The three trained
policies per method use different presentation orders.
Intervals are paired 95% bootstraps by generating source
with orders kept together. Charged for visible-file
projection and ID schedule, discovery where used,
practice, search and grading. Independent audit outside
the budget. Replayed every model from its visible inputs
and submissions. At common limits the fixed manual
solver reproduced the previous programs and work.
No change after seeing dev. The locked test stays closed.

See `launch/{arrival.py,ardlib.py,arrdev.py,plot-requests-alone-dev.py}`,
`transfer-requests-ard.log`, `ard-verified.json`,
`ardf0-input.json`, `audit-ard*.json` and the shared
`zdx.json`, `ad-groups.json` and `folds.json` under
`checkpoints/learning-value-20261221/`.

## Do earlier inventions teach the learner?

Registered 2026-12-26 Pacific. Learning functions
[improved dev accuracy](#functions-help-a-learner-trained-from-requests-alone-on-dev)
and [new calls helped immediately](traced-learning-during-service.md#new-functions-account-for-most-of-the-library-gain).
The [evolving learner](streaming-function-discovery.md#functions-against-a-more-expensive-price-learner)
changes what it can do both when learning and when
answering. Can it wait to use what it invents?

* Cross whether the growing learner can call its
  inventions in practice with whether the final
  solver can call them. Use exactly the
  [request-only comparison](#can-learning-from-requests-alone-beat-spending-it-all-on-search)
  on excluded training sources. ID order, 25k ungraded
  practice, 100k deployment, the same clocks including
  discovery, projection, practice, deployment and
  grading. No grade, known solution or later question
  enters the learner. Keep only the usual statistics.
* **After** counts candidates throughout but makes
  them executable only for deployment. **During** can
  use the calls throughout practice, then gives up all
  of them. Use expanded paths for primitive estimates
  and normalize prices over the active vocabulary in
  every case. **Both** and **neither** reproduce
  the original growing and price learners. Reconstruct
  updates, verify answer identities within each common
  practice condition and audit every deployment.
* Primary contrast, both versus after, measures the
  downstream effect of calling new functions during
  practice when both solvers get to keep the library
  they learned. Also compare during with neither for
  persistent changes to primitive estimates. Compare
  after with neither for the direct value of functions
  on identical experience, and both with during as a
  second check. Report how often practice answers
  differ and how much the final libraries share.
* I expect more than half the overall benefit to survive
  waiting. I expect any improvement in primitive estimates
  from using calls during practice to be smaller than half
  a percentage point. Treat the interactions as uncertain
  unless a paired source interval excludes zero. Report
  wrong answers, 4+ and order sensitivity. For each pair
  first measure at the same cap. If needed, give the
  cheaper control 110k, 125k, 150k, 200k then double to
  cover both median costs. Also cover both with after if
  after is cheaper. Use the first covering cap. Credit
  a solve advantage only for a positive 95% lower bound
  and higher 4+ at covered cost. Recommend waiting only
  if it saves at least 5% of both clocks and excludes a
  loss greater than half a point. These are repeated
  measurements on the same folds. No dev or locked test.
  Evidence prefix `tt` in the same directory.

### Can direct reuse explain the gain?

Registered 2026-12-26 Pacific. Look past
[whole-program replay](traced-open-search.md#do-the-new-functions-have-to-remain-executable).
A stored function applied to inputs in a new order can
already solve a new problem without composing any
operations at deployment. Measure how much of the
solve difference is left where that too fails.

* Freeze the [comparison above](#do-earlier-inventions-teach-the-learner).
  In each fold pool the submitted practice programs,
  including mistakes, and all learned libraries used
  during or exported after practice across orders and
  methods. Try complete programs unchanged. Then try
  every learned function as a single call on input
  slots in every order, allowing repetition. Use the
  ordinary stack expansion, first-example screen and
  full grading on a hit. A success at either stage
  marks the request answerable by direct reuse.
  Give this diagnostic access to grades and multiple
  attempts. It is an oracle for this restricted menu,
  never available to the solver.
* Partition **the solve difference** on all scored
  requests into contributions in percentage points
  from unchanged programs, direct calls only, neither
  and unresolved replay. Run the oracle only where at
  least one pair differs in correctness, since every
  other contribution is exactly zero. Keep the same
  classification across orders, methods and costs.
  Use source-paired 95% intervals. Separate wins with
  a learned call combined with other operations from
  wins using no learned call. Read this as evidence
  about solutions, without inferring causality from
  usage alone. Simpler primitives and approximate
  matches remain possible.
* Primary is **after versus neither**, on identical
  practice experience at the first price-only budget
  covering both costs. Expect at least half of any
  overall improvement beyond direct reuse. Check both
  versus neither, and both versus during too. Require a
  positive lower bound for the residual and report what
  fraction of gains use combinations. No new solver
  choices. No dev. Prefix `ttreuse` in the same directory.

## The functions pay off when solving new problems

![Crossing call availability in practice and deployment](../reports/learning-value-20261221/when-functions-help.png)

**91.46% of the measured benefit remains when new
calls first become available at deployment.** On
identical practice trajectories, enabling the functions
adds 1.22 points [0.58, 1.88]. Using those functions
during practice as well adds another 0.11 [−0.34, 0.58].
This is an attribution result on excluded training
sources. Practice and deployment both use the solver's
own search. No solution metadata or external grades
enter learning.

| Calls available | Solve | 4+ | Wrong | Deployment effect in points [95%] |
|---|---:|---:|---:|---:|
| Neither | 73.79% | 58.29% | 19.14% | — |
| After practice | 75.01% | 59.97% | 17.96% | +1.22 [0.58, 1.88] |
| During only | 73.96% | 58.38% | 18.98% | — |
| Both | 75.13% | 60.11% | 17.65% | +1.17 [0.46, 1.89] |

* Comparing within each pair holds the practice
  programs fixed, including errors. The estimator
  expands calls into original actions for the
  primitive statistics. At deployment normalize the
  prices over the available actions. Enabling calls
  changes that normalization too. New functions add
  1.69 [0.52, 2.89] on 4+ without earlier use, and
  1.73 [0.56, 2.93] with earlier use. Errors fall
  1.19 [0.57, 1.81] and 1.33 [0.62, 2.04] points.
* During practice, allowing calls changes **21.53%**
  of submitted programs or decisions to abstain.
  The final libraries share 51.76% of their union
  on average across folds and orders. Even so,
  transferring just the changed primitive estimates
  adds 0.16 points [−0.20, 0.52]. The interaction
  between call availability in practice and at
  deployment is −0.05 [−0.58, 0.49]. The ratio in
  the headline uses unrounded differences. The
  contribution of waiting exceeds half the total
  gain by 0.55 points [0.15, 0.96].
* At 100k after 25k practice, enabling calls on
  the same experience reduces total CPU and elapsed
  1.35% and 0.74% with no calls in practice, 1.64%
  and 0.96% with calls in practice. Both costs fit
  in every order. The solve gains by order are
  +0.93, +1.75 and +0.97 points for the former,
  +0.88, +1.41 and +1.22 for the latter. Timing
  differences are small. Each learner pays the
  measured cost of all of its own work, including
  input preparation, rule discovery and grading.
* **Keep the growing learner.** Waiting uses 0.40%
  more CPU and 0.28% more elapsed on the median.
  At 110k, using calls throughout covers both costs
  of waiting and leads by 0.23 [−0.24, 0.70]. The
  cheaper implementation criterion fails. Choosing
  when to turn on calls for other reasons remains
  plausible.

Rebuilt intermediate prices and library identities,
crossed the final estimates, checked disabled paths
against the earlier ungraded learners, and verified
all deployments with the independent grader. Intervals
pair sources across orders, conditioning on the fits.
No dev. See `launch/{tooltime.py,tooltime_test.py,whenfunctions.py,timing-functions-tt.sh,plot-when-functions-help.py}`,
`ttold-replay.log`, `tt-verified.json` and
`audit-tt*.json`. 2026-12-26 Pacific.

### Do the gains on dev require more than a remembered answer?

Registered 2026-12-26 Pacific before running the
[replay diagnostic](#can-direct-reuse-explain-the-gain).
Apply it to the already scored [dev comparison without
training grades](#functions-help-a-learner-trained-from-requests-alone-on-dev).
This analysis changes no answer and makes no further
model selection. It tests an explanation of the gain.

* Compare the frozen 25k learner with functions at
  100k to the price learner at 125k, covering both
  clocks. Use the price learner at 100k and the
  original solver at 300k and 400k as checks.
  Keep the same deployment orders.
* Pool the submitted programs, including unverified
  ones, and all available function definitions from
  all orders of **both** 25k learners. Check every
  unchanged program and then every single function
  call on any original input slots as in the training
  diagnostic. Use the union of requests where a
  comparison differs in correctness. Elsewhere the
  net contribution is identically zero. Do not infer
  the overall prevalence of replayable problems.
* Expect a positive residual after excluding both
  kinds of direct reuse. Test whether it exceeds
  half the gain, with paired 95% intervals by source
  combining orders, reporting unresolved cases and
  the fraction of wins involving a combination with
  an invented function. The control never gets this
  oracle. Only the diagnostic sees new grades. No
  training, no new solver search and no locked test.
  Evidence prefix `ardreuse`.

## A gain remains beyond direct reuse

![A paired breakdown of the gain beyond whole programs or single calls](../reports/learning-value-20261221/beyond-direct-reuse.png)

**Even with identical practice experience, enabling
learned functions gains 0.63 points [0.07, 1.21] on
requests where replay and direct application both fail.**
That is 52.00% of the measured gain on excluded training
sources. On dev the corresponding contribution is
1.00 point [−0.17, 2.21], or 69.23%. Dev alone leaves
the direction open. Neither interval establishes that
this part accounts for a majority of the gain.

| Contribution to the solve difference in points | Excluded training sources | Traced dev |
|---|---:|---:|
| An unchanged practice program works | +0.42 [0.18, 0.70] | +0.17 [−0.22, 0.57] |
| Only a direct call works among those two options | +0.16 [0.02, 0.34] | +0.28 [0.00, 0.70] |
| Neither works | +0.63 [0.07, 1.21] | +1.00 [−0.17, 2.21] |
| All requests | +1.22 [0.58, 1.88] | +1.44 [0.11, 2.80] |

**What did a new function do?** In a training fold
the learner made a callable `double(x) = x + x`.
On a new request it computed `double(min(a,b))`.
In every order the learner without functions chose
the same incorrect remainder-based expression.
On dev, one order solved a request by calling
`double` between decrement and integer square root.
The others learned the larger `double(x - 1)` as a
single function. The price learners instead tried
division by the integer square root of the decremented
input. These examples illustrate the mechanism. A
different primitive-only search could find these
answers too.

* Every contribution uses the **whole** scored
  workload. Of the wins where neither reuse method
  worked, 94.29% on excluded sources and 95.12% on
  dev combined a learned call with other operations.
  Others used only primitives. Adding functions can
  also change prices and the order of discovery.
* On excluded sources at 100k both learners had the
  same 25k practice trajectories. If the learner with
  functions can use them in practice too, the gain
  beyond direct reuse is +0.62 [−0.05, 1.29] over
  prices alone. Against using calls only in practice
  it is +0.57 [−0.06, 1.20]. On dev the growing
  learner faced 125k price-only search. Against
  100k the residual is +1.11 [−0.11, 2.37].
  Against handcrafted search at 300k and 400k it
  is +0.50 [−1.77, 2.73] and +0.17 [−2.15, 2.41].
* The paired excess over half the total gain is
  +0.02 [−0.30, 0.35] on excluded sources and
  +0.28 [−0.37, 0.92] on dev. These are paired
  source intervals conditional on the fits. The
  earlier costs and grades are unchanged. The audit
  used grading to check alternatives after scoring,
  across orders, including wrong training submissions.
  It tests sufficiency of the two reuse menus and does
  not rule out other ways of remembering.
* The diagnostic needed replay on 10.52% of the
  training-fold requests and 15.00% of dev. There
  were no unresolved replays. The rest contribute
  zero by construction. These figures do not measure
  how often a random request could be solved from
  memory.

See `launch/{directreuse.py,ttreuse.py,ardreuse.py,plot-beyond-direct-reuse.py}`,
`ttreuse-fold?.json`, `ttreuse-effects.json`,
`ardreuse-audit.json` and `ardreuse-effects.json`
in `checkpoints/learning-value-20261221/`. In
`tt00b100000-after.rows.jsonl` the minimum example
uses `min2` followed by `learn-6`. In
`ard00b100000-short.rows.jsonl` look for `dec`,
`learn-1`, `isqrt`. See the matching price-only
files `tt00b100000-neither.rows.jsonl` and
`ard00b125000-prices.rows.jsonl`.
2026-12-26 Pacific.

## How well does ungraded practice scale with more computation?

Before comparing stronger solvers, 2026-12-26 Pacific.
The [25k ungraded solver](#practice-without-any-solution-metadata-beats-longer-search)
is competitive with manual search and price learning
at short budgets. Ask whether it can replace a system
that can test programs on extra examples during practice.

* Use the same already trained 25k learner and all
  excluded training sources with the three practice
  orders. Start at **400k** deployment. Compare to
  the best verified [single pass](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k)
  with 100k practice and 400k deployment. Compare
  separately against the original corrected student,
  with 50k deployment after multiple rounds. Replay
  the frozen deployments in rotated order. Repeat
  each verified solver's timings across the same
  orders, using the identical frozen weights as in
  the timing comparison. Check program and work
  parity and audit the grades again. The verified
  solvers retain their original handwritten joins.
  This compares whole systems. A difference cannot
  be ascribed to access to grades alone.
* Include the measured learning bill for each order
  or repetition. Recheck the saved models, preparation,
  search, discovery and training charges at their
  original order and stage boundaries. Sum across
  folds, then take medians as before. For the **primary**
  comparison spend up to the cost of verified single
  pass. Choose the largest deployment fitting both
  median clocks. Try 400k, 500k, 600k, 700k, 800k,
  1M then doubling. If 400k does not fit, also try
  300k, 200k, 100k and halving as needed. Stop after
  the first covering cap for both comparison systems.
  Report the first covering and last affordable for
  each. Check coverage by order as a sensitivity.
* Predict the ungraded solver can recover the accuracy
  of the verified single pass to within half a point
  at the same total cost. Require a paired 95% lower
  bound over generating programs above −0.50 points
  to say so. To claim improved accuracy require a
  positive lower bound, gain on 4+ and no order with
  lower accuracy. Check wrong answers separately.
  Continue to dev for a match against the verified
  single pass and a solve improvement against the
  corrected learner, or for a clear advantage over
  the single pass on accuracy. Also continue for a
  match at equal 400k with both clocks down 15%.
  Check prices alone and manual search at covered
  cost on the folds before any new dev comparison.
  Only the short comparison in this study. No
  indexed search. No locked test. Prefix `chp`
  under `checkpoints/learning-value-20261221/`.

## More search narrows the gap but does not establish a match

![Ungraded learning against two teachers at their respective budgets](../reports/learning-value-20261221/cost-of-feedback.png)

**Keep the single verified pass as the stronger short-budget
reference when checks are available.** On excluded training
sources the 25k ungraded learner can afford 600k against
400k after a verified pass. It solves 76.59% vs 77.30%,
−0.71 points [−1.72, +0.29]. This misses the lower bound
of −0.50 required for a match. The interval includes zero.
The systems differ in practice depth, optimizer, update
schedule, initial prices, saved statistics and backward
rules, so this does not isolate the value of grades.

| Practice | Deployment | Solve | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Verified once | 400k | 77.30% | 64.04% | 18.07% | 396.72 | 64.82 |
| With corrections | 50k | 75.69% | 60.96% | 16.46% | 488.93 | 95.87 |
| Ungraded | 400k | 76.42% | 62.22% | 18.48% | 298.22 | 45.44 |
| Ungraded | 500k | 76.55% | 62.36% | 18.56% | 342.45 | 52.04 |
| Ungraded | 600k | 76.59% | 62.41% | 18.72% | 379.83 | 57.63 |
| Ungraded | 700k | 76.70% | 62.50% | 18.69% | 416.68 | 63.29 |
| Ungraded | 800k | 76.73% | 62.50% | 18.77% | 452.99 | 68.46 |
| Ungraded | 1M | 76.83% | 62.78% | 18.90% | 514.10 | 78.00 |
| Ungraded | 2M | 77.07% | 63.25% | 19.11% | 878.31 | 131.73 |

* At equal 400k the ungraded solver saves 24.83% CPU
  and 29.91% elapsed, losing 0.88 points [−1.90, +0.15].
  At 600k the savings are 4.26% and 11.10%. All orders
  trail on solves. At 700k CPU exceeds the budget.
  The first cap covering both clocks is 800k.
* Against the corrected learner, 800k is affordable
  and gains 1.04 points [0.00, 2.11]. The lower bound
  is **exactly zero**. Wrong answers increase by 2.31
  points [1.29, 3.33]. At 1M CPU exceeds the budget,
  and 2M covers both clocks. The gain at 2M comes at
  79.64% more CPU and 37.40% more elapsed.
* Training and discovery charges come from the original
  runs. Rechecked stage costs, model arrays, source
  separation and all new grades. Deployments ran in
  fresh processes, rotating the order. Timing repeats
  use identical weights in each verified arm and
  different practice shuffles for the ungraded learner.
  Median and every-order rules select the same caps.
  Intervals pair by generating program across orders.

No follow-up on dev or locked test. Evidence under
`checkpoints/learning-value-20261221/` in `launch/champ.py`,
`chp-prepare.log`, `strong-baselines.log`, `chp-verified.json`
and `audit-chpt*.json`. 2026-12-26 Pacific.

## Practising by ID in the shared runner

The [run guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
now uses `--stream-by-id --feedback ungraded` for this
procedure. No ranks or solution groups are needed.
On one different training fold per seed the new path
reproduced the explicit rank projection exactly,
including the update histories, programs, search work
and exported numeric arrays. See `launch/arrparity.py`,
`idmirror-check.json`, `idprod-check.json` and
`idprod-verify.log`.

### Before checking the documented commands on dev

Replay the fixed [short verified comparison](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
and the ungraded 25k then 100k learner here for each
original order using the exact argument lists in the
guide. Expect identical program, work and grade on
every request and identical policy weights. Check the
explored rules and regrade independently. Treat any
mismatch as a reproducibility problem. No search over
settings, new score selection, timing comparison or
locked test. Prefix `pub` in the same directory.
2026-12-26 Pacific.

## Guide commands reproduce the short dev results

**All programs, decisions, attempt counts and grades
matched.** With the public ID shuffle the ungraded
learner reproduced **64.50%** and 40.44% on 4+, across
the original training orders. Discovery reproduced the
same backward rules. The verified learner gave **67.50%**
and 43.67% on 4+. The fixed search at its covering
limit gave 64.17% and 40.00% on 4+. The two learners
use different budgets.

The check read command arguments from the
[guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
after the opt-ins landed at `efda2ef`. It compared
the learned arrays and complete ordered searches
to the earlier archives, ignoring timing. The first
verification incorrectly expected each training slice
to contain the entire training payload. Corrected it
to require exactly the opposite slice in the audit's
missing list, checked membership, then continued with
the existing completed outputs. The dev audits require
full coverage. Independent regrading agreed throughout.

The checkout was marked dirty during the reproduction
while editing a separate figure. The driver recorded
the guide digest. Evidence in
`checkpoints/learning-value-20261221/` under `pub/`,
`pub-verified.json`, `launch/pubcheck.py`,
`documented-commands.log` and `documented-split.log`.
No new timing or accuracy comparison. 2026-12-26 Pacific.

## Can the learner set its own practice depth?

The first job of a new program learner is often to
find a way of solving *some* requests it can build on.
Cap every request too low and we might learn only about
familiar operations. Spend too long chasing every new
problem and we could use up the budget before benefiting
from what we learned. The [previous result](#practice-without-any-solution-metadata-beats-longer-search)
uses a fixed 25k. [Intermediate difficulty](https://proceedings.mlr.press/v80/florensa18a.html)
is a useful idea in curriculum learning. Here vary the
search allowed to the student instead of generating
goals or [selecting requests](traced-choosing-questions.md).
The learner can't tell if a submission was correct.

* During a single practice pass target a **60% to
  75%** rate of producing a program. Start at 4k.
  After each ordinary doubling batch, double the cap
  if below this range and halve it if above. Keep
  it between 250 and 25k. Use the same cap for
  every request in a batch. Compare a more ambitious
  75% to 90% submission target, fixed 1k, 4k, 10k
  and 25k. Include both the early submissions and
  training cost. Refitting, learned joins and the
  growing library stay unchanged. No hidden feedback.
* Screen on training tune over three shuffles. Check
  the rate and chosen caps against an independent
  replay. Rebuild the learner and verify the 25k
  control against the published practice history.
  Independently grade all deployments. Measure the
  cost of practice including reading, filtering to
  visible data and rule discovery. First use 100k
  deployment. Predict the lower target saves at
  least 30% in CPU and 20% in elapsed in practice
  and comes within one point overall, two on 4+.
  Keep methods meeting these limits, including
  simple fixed alternatives.
* A fixed small limit may be just as good. If the
  100k screen misses, include one reinvestment at
  150k for methods meeting both practice savings,
  requiring a tie or better overall and no more than
  one point lost on 4+, at or below the total of
  25k practice and 100k deployment. This is a screen
  on a small deployment where savings are especially
  valuable. A final comparison needs both clocks on
  excluded sources with shorter and longer horizons.
  Require an advantage over fixed short practice
  there before crediting feedback. No dev or test.
  Prefix `cpr` under
  `checkpoints/learning-value-20261221/` in the main
  checkout. 2026-12-27 Pacific.

## Aiming for a submission most of the time passes the screen

**The feedback rule gives a much cheaper practice run.**
So does a small fixed limit. The difference between
the two on training tune is tiny next to the spread
across orders. Keep both for comparison. The learner
still needs to pay for finding backward operations and
preparing visible inputs. Both costs are included.

| Practice rule | Practice CPU saved | Practice elapsed saved | Solved at 100k | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|
| Fixed 25k | — | — | 72.51% | 62.24% | 20.16% |
| Fixed 1k | 76.48% | 51.95% | 70.10% | 56.64% | 20.96% |
| Fixed 4k | 62.37% | 41.40% | 71.59% | 60.18% | 20.16% |
| Fixed 10k | 41.64% | 27.64% | 71.48% | 60.77% | 20.85% |
| Target 60% to 75% | 63.30% | 43.33% | 71.71% | 60.47% | 20.05% |
| Target 75% to 90% | 25.33% | 19.02% | 72.28% | 62.83% | 20.16% |

The lower target started at 4k, rose to 8k in
some orders and always ended at 2k. The learner
submitted programs for 72.77% to 74.62% of practice
requests overall. The upper target always ended at
16k. At 150k deployment the 4k and 10k learners
both solved 72.05%, the 1k learner 70.56%. None
reached the control. Only the lower target passed
both screens at 100k. Its change against fixed
25k ranged from −2.41 to +0.34 points.

The first attempts for fixed 25k and learned arrays
matched the earlier histories. Reconstructed each
budget from the completed previous batch. All
deployments passed independent grading checks.
See `launch/cprlearn.py`, `launch/cprgrid.py`,
`calibrate-depth.log` and `cpr-tune.json`.
2026-12-27 Pacific.

### Before testing shorter practice on excluded training groups

Keep the 25k control, the 60% to 75% submission
rule and fixed 4k. Train from scratch,
repeating all shuffles on all folds. Compare 100k
deployment at equal limits, then buy the last affordable
amount of extra deployment with each cheaper learner.
Use 110k, 125k, 150k, 175k, 200k, 250k, 300k, 400k
then doubling, stopping at the first cap covering both
median clocks. Report the result there too. Repeat the
accounting for five uses of the frozen model, charging
five times the deployment bill on the same requests.
This projects the case of comparable demand.

* Predict a saving of 25% in practice CPU and 15% in
  elapsed. Require it in practice, and either half a
  point gained overall at affordable cost with positive
  source-paired 95% lower bound and positive 4+, or at
  least 10% less total CPU **and** elapsed at 100k
  with the lower bound above −0.50 points. One use
  is primary. Check each order. Report wrong answers.
* The simpler fixed 4k start is a necessary control
  even if it misses the pilot by a small margin.
  Require at least half a point advantage over it
  with positive lower bound and 4+ gain at matched
  cost before recommending feedback. A tie favors the fixed limit.
  Nothing trains on tune or dev.
  Check the archived trajectories, the schedule, the
  complete learned policies and grades. No locked test.
  Prefix `cph` in the same directory. 2026-12-27 Pacific.

## The savings were real but the shorter practice lost

![Solve rates and paired changes after reinvesting in deployment](../reports/learning-value-20261221/keeping-enough-practice.png)

**Keep 25k for this job.** The rule aiming to submit
60% to 75% of the time saved 61.61% of practice CPU
and 40.81% of practice elapsed. Fixed 4k saved 60.94%
and 40.88%. The cost of discovering the backward
rules and preparing the visible stream is included.
Neither recovered the lost accuracy with the extra
search. The losses were largest on longer programs.

| Practice | Deploy | Solved | 4+ | Wrong | Total CPU change | Elapsed change | Solve change in points [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25k | 100k | 75.13% | 60.11% | 17.65% | — | — | — |
| Adaptive | 100k | 73.06% | 56.46% | 18.40% | −24.17% | −18.79% | −2.06 [−2.72, −1.42] |
| 4k | 100k | 73.27% | 56.74% | 18.43% | −24.66% | −19.56% | −1.85 [−2.51, −1.21] |
| Adaptive | 175k | 74.22% | 58.01% | 18.46% | −3.61% | −1.17% | −0.91 [−1.53, −0.30] |
| 4k | 175k | 74.33% | 58.43% | 18.53% | −4.39% | −2.94% | −0.80 [−1.43, −0.16] |

The adaptive rule lost 0.11 points [−0.51, 0.28]
to 4k at 175k. Only 150k fit every order for the
adaptive rule. Both lost in **every** order against
25k practice even at 200k, which costs more on both
clocks. At five projected uses each could afford 110k
by the medians. The adaptive rule solved 73.27% and
4k solved 73.49% against the same 75.13%. Requiring
every order to fit left only 100k for the adaptive
rule. At 125k both exceeded both median budgets,
still losing over a point.

Each policy learned only from first submissions
outside the excluded generating programs and tune.
Rebuilt each policy, checked every limit and replayed
all grades. The 25k control reproduced the [earlier
trajectories](#practice-without-any-solution-metadata-beats-longer-search).
Intervals pair by generating program across shuffles.
The early tune screen underestimated the losses.
No dev follow-up. See `launch/cphgrid.py`,
`decide-practice-by-return.log` and `cph-results.json`
alongside the earlier screen. 2026-12-27 Pacific.

### Before checking the longer ungraded dev search

The [125k deployment](traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev)
has a larger advantage over prices alone than
the 100k deployment. Does that advantage still
require more than a remembered solution?
This is retrospective analysis of the same
dev split and the same practice, with no new
dev searches or model selection.

* Repeat the [direct reuse audit](#do-the-gains-on-dev-require-more-than-a-remembered-answer)
  on all disagreements in the frozen comparison.
  Pool all submitted practice programs and all
  intermediate or final learned definitions from
  the two learning methods across all orders.
  Check programs unchanged, then each definition
  on every assignment of original input slots,
  allowing repeats. Include unresolved cases and
  check consistency with the earlier replay on
  any overlapping requests.
* Primary is the share of the net dev solve gain
  beyond these two menus against prices alone at
  **125k**, the first control covering both median
  costs. Also check 150k for coverage in every
  order. Compare the same partition of the gain
  against the original 100k solver to isolate
  what the extra search buys. Include the 400k
  and 500k handcrafted controls for context.
* Expect a positive contribution against prices
  alone, with a positive paired lower 95% bound
  by source needed for a claim. Test whether the
  contribution exceeds half the whole gain with
  the same bound on the difference. Use adverse
  attribution of unresolved replays before any
  positive claim. Report composition among wins
  separately. The price learner can have a different
  practice history. No locked test. Prefix
  `kmrreuse`. 2026-12-27 Pacific.

## The longer search gains beyond direct reuse on dev

![Decomposition of the original and longer search gains](../reports/learning-value-20261221/composition-on-traced-dev.png)

**Of the 1.89 points gained over price learning,
1.44 [0.22, 2.73] come from requests that no
unchanged past program or single learned call
could solve.** The contribution on 4+ is 2.33
[0.32, 4.48]. This is an analysis of the frozen
[ungraded dev run](traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev)
that reached 64.94% against 63.06%. The audit is
a separate experiment with access to grades. It
changed no model, answer, budget or timing.

For example, one student learned to subtract a
list minimum from a number and to square a number.
On a new request it computed

    offset(x, ys) = x − min(ys)
    square(x) = x × x
    answer(xs, ys) = square(offset(min(xs), ys))

The new search found the answer after 99,434 forward
attempts. The 100k limit reserves 10% for backward
search, so this path was out of reach there. The
learner with prices alone returned nothing at
125k and 150k. Handcrafted search found the same
calculation using basic operations at lower forward
effort. This example illustrates composition.
It does not show only this solver can do it.

| Comparison solver | Net gain | Replay possible | Single call suffices after replay fails | Neither works [95%] |
|---|---:|---:|---:|---:|
| Prices alone 125k | +1.89 | +0.17 | +0.28 | +1.44 [0.22, 2.73] |
| Prices alone 150k | +1.83 | +0.17 | +0.28 | +1.39 [0.17, 2.66] |
| Original 100k | +0.44 | 0.00 | 0.00 | +0.44 [0.11, 0.81] |
| Handcrafted 400k | +1.44 | +0.39 | +0.44 | +0.61 [−1.69, 2.86] |
| Handcrafted 500k | +1.61 | +0.39 | +0.44 | +0.78 [−1.51, 3.04] |

All contributions are percentage points of the
full workload. Intervals pair by source program.
The median cost comparison uses 125k for prices
alone and 400k for handcrafted. The larger limits
cover every order.

* The primary estimate beyond both menus is 76.47%
  of the gain. Its excess over half the gain is
  +0.50 points [−0.18, 1.18]. **The data support
  a contribution. Its being a majority remains
  uncertain.** On these requests the learner gained
  solves on 2.61% of all requests and lost them
  on 1.17%. In 93.62% of those wins it combined a
  learned call with other operations. On the rest
  it used only primitives. Prices and practice
  trajectories can change as well as the vocabulary.
* Against the previous 100k solver the full 0.44
  point gain lies outside the two menus. 66.67% of
  the corresponding wins include composition with
  a learned call. Against handcrafted search the
  earlier uncertainty remains.
* Checked 15.33% of dev, all cases that could change
  any reported difference. No unresolved replays.
  The classification agreed in every case overlapping
  the earlier audit. The panels reuse the same dev
  requests. The intervals describe variation across
  sources, conditional on these fits.
* See `launch/kmrreuse.py`, `launch/directreuse.py`,
  `kmrreuse-audit.json`, `kmrreuse-effects.json` and
  `memory-and-search-on-dev.log`. For the example
  see `kmr1b125000-short.rows.jsonl` with `min`,
  `learn-19`, `learn-23` and the corresponding
  `kmr1b125000-short.json` for definitions.
  2026-12-27 Pacific.
