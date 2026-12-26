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
