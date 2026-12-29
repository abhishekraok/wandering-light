# Can the learner teach itself to choose between indistinguishable steps?

## Before collecting ambiguous choices

**Generate the missing comparisons from success.**
The [outcome-only judge](traced-credit-from-outcomes.md)
did poorly even within the same program. It also
has a structural limitation. When two operations
produce the same observed values on the same
arguments, their relation features are identical.
A linear logit with a separate name bias can
then prefer one operation to the other only by
a constant. The useful signal might be **which
operation makes more sense in this context**.

Inspired by [replaced token detection](https://arxiv.org/abs/2003.10555),
generate a substitute for an action in a working
computation. But here require agreement with
everything the predictor can see, and a known
disagreement elsewhere. We can do this without
a second search. First ask how often this
distinction arises and whether there is room
to improve an actual search.

* Use the verified first submissions at 100k
  before learning any calls, for mining sources
  only. Verify the same paths appear in the full
  `d28ax0` archive and the appropriate excluded
  `d28aw` practice folds. Treat each primitive
  application as a small problem of its own.
  Collect its arguments and its result on the
  displayed examples. Skip reads and operations
  without operands. Try other primitive actions
  with the same argument signature, using the
  bounded [probe](../experiments/traced_fragments/probe.py).
  A rival must agree on at least one example
  and differ on at least one **defined** result.
  Undefined and refused executions do not
  establish disagreement. Preserve all agreements
  as a reduced set of visible examples for that
  contrast. Replay the original results and
  check the archive and the bounded evaluator.
* Measure the fraction of verified requests and
  eligible sites with a contrast. Check how often
  **both** directions for a pair of operations
  occur in the other training sources. A
  frequency-only preference can exploit a rare
  action that appears almost exclusively as a
  proposed replacement. Keep a balanced comparison
  with both original directions equally weighted
  within each unordered pair. Expect coverage
  of at least 20% of verified requests and a
  nonempty balanced comparison in every fold
  before fitting anything.
* Separately inspect the [graded archive of
  single-operation replacements](traced-alternative-fragments.md#resolving-the-screening-discrepancy).
  The earlier study allowed arbitrary replacements
  with the same arity. Require the **same primitive
  argument signature**, no change in the visible
  value of the operation even inside a longer
  expression, and no missing executions. Keep
  all requests in denominators, including those
  without proposals. Check how much of the
  original oracle opportunity remains, and the
  fraction exposed to a harmful replacement.
  Preserve the original training exclusions.
  Report tune separately as replication.
* If at least 0.50 points of excluded-source
  headroom remain, try the frozen predictor on
  the natural alternatives as well. Smaller
  headroom can only support an ambiguity
  diagnostic. We are learning to identify the
  original action in a successful path. This
  need not recover a unique function or be
  sufficient to improve solves. No test, dev
  or new searches. Prefix `d28bt` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
