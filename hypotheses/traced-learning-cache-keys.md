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
