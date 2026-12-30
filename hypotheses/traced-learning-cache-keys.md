# How can search learn when different inputs are interchangeable?

## Before remembering an answer under another answer

Suppose an expensive computation depends on
a list only through its length. A cache that
uses the whole list as a key will miss on every
new list. A cache keyed by an earlier answer
that tells us its length can recover even an
arbitrary function of length. This needs
neither the code for the expensive function
nor a formula relating the two answers.

Take the idea of testing [functional dependencies
by partitions](https://www.cs.helsinki.fi/u/htoivone/pubs/tane_99.pdf)
to a [library discovered by search](traced-sparse-sets-of-answers.md).
Each input supplies a row and each program
supplies a column. When two rows agree on a key
column, they must agree on the answer column
too. Learn which keys seem to work, then try
to skip actual calls on fresh rows.

* Reconstruct the full learned libraries,
  common panels, fuel meter and source splits
  of the [weighted equation study](traced-sparse-sets-of-answers.md).
  Work within each argument signature. Order
  calls by increasing total discovery fuel,
  breaking ties by library order. For each
  target consider input coordinates and earlier
  answers as keys. A missing key cannot be
  used. Treat a failure of the target as an
  outcome on which all rows must agree.
* Require no disagreement in discovery,
  variation among successful answers, at
  least four distinct available key values
  and at least sixteen repeat hits. Choose
  the key that would have saved the most fuel
  with empty caches. Test a stronger requirement
  of sixteen distinct keys **with repeats**,
  a raw-coordinate control, and a restriction
  to directly evaluated key providers. No
  skipping for an ordinary exact input cache
  since each input tuple is distinct.
* Freeze before running on fresh, wider and
  deliberately repetitive panels with no
  overlap. Start each panel with empty caches.
  Also test carrying over the discovery
  entries. Run direct calls on misses. Any
  value returned by a key lookup is what
  later calls see. Do not use the reference
  answers to fix errors. Check every output
  including failures and report both total and
  error-free savings. Identify skips on targets
  the earlier equations had to evaluate.
* Predict useful collisions beyond raw inputs
  but some spurious dependencies. Look for at
  least 5% of total interpreter fuel saved
  correctly, at least 2 points beyond raw keys
  and at least 99.9% correct hits to justify
  testing a live schedule. A silent error
  prevents calling this an exact optimization.
  Include discovery and lookup costs before
  making speed claims. Training programs only.
  No dev or test. Prefix `d28hx` in
  `checkpoints/learning-value-20261221/`,
  same generation seeds as the original
  libraries. 2026-12-29 Pacific.

## Earlier answers let different inputs share more work

![Reuse on unseen inputs using different keys](../reports/learning-value-20261221/another-answer-as-a-key.png)

**Correct hits accounted for 18.15% of
interpreter fuel. They were 99.626% of
hits.** Too many wrong answers for an exact
shortcut. On deliberately repetitive inputs
precision fell to 99.138%. Using only keys from
direct calls barely changed the error rate.
Requiring more varied repeats made it worse.

| Cache | Calls skipped | Correct hits | Fuel in correct hits | Fuel from error-free rules |
|---|---:|---:|---:|---:|
| Raw coordinates only | 0.14% | 89.300% | 0.65% | 0.00% |
| Earlier answers | 9.60% | 99.626% | 18.15% | 14.90% |
| More distinct repeated keys | 4.25% | 99.279% | 7.08% | 6.00% |
| Direct providers only | 9.06% | 99.629% | 16.71% | 13.47% |
| Include the discovery entries | 11.84% | 99.751% | 21.22% | 17.72% |

* Each panel starts empty except in the last
  row. The last column counts only rules
  without an observed mistake across the
  entire test, a diagnostic unavailable to
  the learner. For earlier answers 9.13% of
  total fuel was skipped using error-free
  rules on functions the [weighted arithmetic
  schedule](traced-sparse-sets-of-answers.md)
  had to call. Savings are before learning,
  storage, lookup or verification costs.
* Precision was 99.959% on the fresh panel
  and 99.922% on wider inputs. With an empty
  cache the entire vector of answers agreed
  on 99.25% of inputs across panels. Every
  failure of a key forced a direct call. A
  target failure could itself be cached.
* An instructive false dependency uses
  ⌊x/4⌋ as the key for ⌊2x/100⌋. The inputs
  48 and 50 have the same key and different
  answers. Even repeated hits on a variety
  of keys do not expose such a boundary if
  they fall inside regions of agreement.
* Registration `767a2030`, `d28hx-frozen.json`,
  `d28hx-results.json`, `launch/d28hxgrid.py`
  and `launch/d28hxplan.py`. Verified the
  original input tables and fuel totals and
  tested error propagation synthetically.
  2026-12-29 Pacific.

## Before searching for inputs that collide

To check whether a key determines an answer,
it can be wasteful to try inputs that give
a new key only once. First ask the cheaper
program or read the coordinate. Then spend
the expensive target queries on values that
make a test possible. Keep the original keys
and reject on a single counterexample. No
new key selection or tuning on holdouts.

* Use the same proposed rules as the empty
  earlier-answer cache. For each signature
  create a pool of 512 new argument tuples.
  Mix small and wide integers, arbitrary
  lists and repeated elements. Exclude all
  previous discovery and test tuples. Try
  limits of 8, 32 and 128 extra target calls
  per rule. Stop at the first mismatch.
* Compare random order, just ignoring inputs
  with undefined or untestable keys, and
  arranging useful tests by key. For the last
  method, first try a new input for each
  known key, then pairs with a common new
  key and finally additional repeats. Charge
  the key probes as well as target validation.
  Share observations across queries, never
  count validation examples as cache hits.
* Freeze keep decisions. Replay the original
  test for diagnosis and also fresh panels
  excluded from everything above. Include
  a new random mixture and broader integers
  with longer lists. Check both cold and
  discovery-initialized caches. The earlier
  mistakes motivated the study. No use of
  answers on either test for selection.
* Expect more wrong rules exposed at 32 target
  calls than with random sampling. Require
  higher precision without losing more than
  1 point of correct fuel saving, and a
  plausible repayment of validation costs.
  Look for 99.99% hit precision and 10% of
  fuel saved on the new inputs. A single
  error rules out exact equivalence. Seed
  894151, prefix `d28hy`. No dev or test.
  2026-12-29 Pacific.

## Checking a learned key can cost more than it saves

![Accuracy and cost of validating cache keys](../reports/learning-value-20261221/testing-a-learned-key.png)

**Grouping by key improved precision at the
same target budget. Looking up the keys used
10.95% of total direct fuel, more than all
the correct hits saved.** The larger grouped
check missed the 99.99% precision target
even before charging for discovery.

| Extra checks | Correct hits | Correct fuel saved | Validation fuel |
|---|---:|---:|---:|
| None | 99.7013% | 12.14% | 0.00% |
| Short random | 99.9451% | 10.14% | 0.39% |
| Random | 99.9451% | 10.14% | 1.68% |
| Skip untestable | 99.9451% | 10.14% | 11.87% |
| Group by key | 99.9742% | 10.13% | 11.86% |
| Longer grouped | 99.9889% | 10.13% | 14.21% |

* Empty caches on the new panels. The middle
  budget is 32 extra target calls per rule.
  Short gets 25% of this and longer gets 400%.
  Discovery costs another 15.07% of one such
  workload. No lookup or storage charges yet.
  Keeping discovery entries with the longer
  check gave 99.9899% precision and 10.89%
  correct savings.
* On the old panels the middle grouped check
  eliminated 60% of the known mistaken rules
  against 40% for random. The long grouped
  check eliminated 80%. Replayed the rounding
  counterexample at 48 and 50 directly.
* The long grouped check got 100% of new mixed
  hits right. Its remaining new errors were
  on longer lists. One key cost 1,348 fuel
  on one input and 2,044 on another. A sum
  needed 7 more, so only the former fit in
  2,048. The other error went in the reverse
  direction, reusing a failure for a successful
  call. A Python replay with more fuel gave
  the same answer within each pair, using
  2,051 and 2,067 fuel on the expensive inputs.
* Registration `ca12ac86`. See `d28hy-frozen.json`,
  `d28hy-results.json`, `d28hy-diagnostic.json`,
  `launch/d28hygrid.py`, `launch/d28hypool.py`
  and `launch/d28hydetail.py`. 2026-12-29 Pacific.

## Before predicting remaining work on a cache hit

Can a cache learn to carry the cost of a
missing computation as well as its answer?
That could identify exactly when an unchanged
value has become too expensive to use.

* Keep the learned key candidates fixed. For
  each rule, fit two cost models across all
  repeated keys in discovery. Either the
  target cost is fixed given the key, or its
  **difference** from the cost of computing
  the key is fixed. Accept a model only if the
  observed values and the chosen costs agree
  for every key. Prefer the difference on a
  tie. A raw coordinate costs zero.
* Test the short random and long grouped
  validation of the preceding study. Check
  costs as well as answers in the same order,
  with at most the same calls. Reject a rule
  on disagreement. Retain the original
  answer-only controls. Also test equality of
  both the key and its measured cost, and
  ignoring cost but refusing to reuse failures.
* Start each test cold. For the fitted model
  predict total cost from a stored success
  and the current cost of the key. Only reuse
  if the predicted cost is positive and within
  the budget. Never reuse a failure in a
  cost-aware method. Propagate the predicted
  cost along with the answer to later keys.
  Check predicted cost against direct calls
  separately, even when the answer agrees.
* Diagnose on all past inputs. Freeze before
  taking a new independent draw with a mixture
  of lengths up to 48 and integers up to 8192
  in magnitude. Exclude all earlier inputs and
  include a separate panel near the measured
  list length boundary. Expect no new errors
  from the long validated cost model and more
  saved fuel than exact cost matching. Seek
  at least 75% of the long validated answer
  cache's correct saving. Report validation
  costs and correct fuel including correct
  costs separately. Seed 894161, `d28hz`.
  No dev or test. 2026-12-29 Pacific.
