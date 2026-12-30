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
