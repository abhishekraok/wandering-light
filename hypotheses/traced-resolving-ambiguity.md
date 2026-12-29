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

## Ambiguity is easy to generate and less common in real repairs

**Try learning from the synthetic choices.**
91.70% of verified requests and 83.13% of
primitive applications with operands admitted
a rival. It agrees on part of the panel and
disagrees on another defined result. On 49.48%
of the generated comparisons both directions
of that substitution occurred on other training
sources. The fraction with both directions
in **both** the fitting and scoring portions
was 36.96%, 34.67% and 33.48% on the respective
exclusions. This permits checking context while
balancing which operation was the original.

| Natural replacements at 50k | Original solves | Can replace | Possible gain, points | Risk | Share of prior opportunity |
|---|---:|---:|---:|---:|---:|
| Excluded sources | 75.69% | 18.95% | +0.68 | 2.53% | 35.00% |
| Excluded 4+ | 60.96% | 21.35% | +0.42 | 2.25% | 23.08% |
| Training tune | 73.88% | 14.43% | +0.34 | 3.09% | 20.00% |
| Training tune 4+ | 64.60% | 13.27% | +0.00 | 0.88% | 0.00% |

* Risk counts all requests on which a
  replacement could spoil a correct answer.
  Compared with [unrestricted substitutions
  of the same arity](traced-alternative-fragments.md#resolving-the-screening-discrepancy),
  requiring matching operand types and exact
  local results removes most of the opportunity
  and still leaves more risk than potential
  gains. Policies cannot add solves at 4+ on
  tune using only these alternatives.
* The verified practice paths and their labels
  matched across archives. Every original
  operation reproduced its results. The bounded
  probe returned no value for 22.36% of rival
  applications, including invalid executions.
  Those did not count as differences. The
  ordinary interpreter checked every agreement
  and disagreement used in a comparison. The
  replacement archive matched its graded record.

[Figure](../reports/learning-value-20261221/ambiguity-coverage.png).
See `launch/d28btcore.py`, `launch/d28btgrid.py`,
`d28bt-results.json` and `d28bt.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before teaching the learner to recognize a substitution

Can the rest of a computation tell the learner
which of two indistinguishable operations was
intended? Train on the generated examples above.
For each choice show only the examples with
identical results for the rival actions. Hide all
other observations, including their positions and
the fraction retained. Never use the original
program or source identifiers as features.

* Fit a linear score for each operation. Predict
  a preference using the score difference. Use
  [anonymous features](../experiments/relational_features.py)
  of the local application, those of the full
  problem, and the relation of the operation's
  result to the goal. Include whether this is
  the last operation. Standardize on training
  contrasts only, with scale floored at 0.25.
  Fit pairwise logistic loss with quadratic
  penalty 16, one unit of training weight per
  site across its alternatives. Include a bias
  per operation. Give ties half credit.
* Compare the combined features with the local
  observations alone, the outer context alone,
  just the biases, choosing the more frequent
  operation in verified paths, and shuffling
  all contextual features within unordered
  action pairs (seed 0). Compare to predicting
  the original action against the full vocabulary
  on the **same masked panels**, with matched
  weights and penalty. This separates the
  learning rule from the use of more observations.
* Primary measure on excluded sources is
  balanced accuracy. Retain unordered pairs
  with both directions in fitting and scoring,
  give the two directions equal weight within
  each pair and average across pairs and folds.
  Report accuracy on all comparisons too.
  Give 95% intervals by source and by unordered
  pair, freezing the weights before resampling.
  Predict at least 55% balanced accuracy for
  the combined learner with a positive lower
  bound over biases and shuffling. Credit
  outer context only for an improvement over
  local conditioning. Compare conditional
  likelihood with full prediction separately.
* Transfer every frozen fit to the eligible
  natural alternatives. Choose the rival with
  the largest positive logit advantage over
  the current action. Also try requiring odds
  above nine as a conservative rule. Retain
  the original on ties. Refit on all mining
  sources for the training tune replication.
  Expect no clear solve improvement with this
  little headroom. Proceed to live search only
  with at least 0.25 points, a positive lower
  bound and no 4+ loss on excluded sources,
  and no loss overall on tune. No dev or test.
  The cost of generating examples is outside
  this initial test. Prefix `d28bu`.
  2026-12-29 Pacific.

## Context helps identify the original step but switching loses ground

**Keep the first answer.** Under the balanced
comparison, local evidence plus context identifies
the chosen operation 58.27% of the time. The
gain over local evidence is 4.88 points, with
95% intervals [3.05, 6.71] across generating
programs and [3.41, 6.36] across operation
pairs. The rest of the task carries nearly
all the predictive signal. Ordinary action
prediction also works.

| Training on verified solutions | Balanced | All contrasts | Solves | Tune solves |
|---|---:|---:|---:|---:|
| Keep the first answer | | | 75.69% | 73.88% |
| Action frequency | 50.00% | 86.38% | 75.30% | 73.88% |
| Fitted biases | 50.00% | 85.76% | 75.45% | 73.88% |
| Local observation | 53.38% | 86.23% | 75.35% | 73.88% |
| Outer context | 58.15% | 85.85% | 75.60% | 73.88% |
| Both | 58.27% | 86.77% | 75.65% | 73.88% |
| Shuffled context | 51.13% | 86.04% | 75.40% | 73.54% |
| Full action prediction | 58.44% | 86.07% | 75.50% | 73.88% |

* Against shuffling, the combined learner
  gains 7.13 points [5.18, 9.04] by source
  and [5.45, 8.82] by operation pair.
  Against full prediction, the difference
  is −0.17 [−1.77, 1.33] by source. On all
  contrasts the improvement over frequency
  alone is only 0.39 [−0.50, 1.20].
* In replay, the combined learner switches
  on 2.05% of requests. It repairs 0.15%
  and spoils 0.19% for a net −0.05 points
  [−0.34, 0.25], computed before rounding.
  It holds 4+ at 60.96%. At odds above nine
  it switches on 0.19% and changes no grades.
  Tune holds at 73.88% overall and 64.60%
  at 4+ under either threshold.
* An operation in a correct program can have
  substitutes that are also correct. Hiding
  some examples creates many more forced
  choices than the original problem does.
  The new learner also competes against an
  answer already chosen with context. This
  test excludes even the cost of constructing
  the choices. Stop before live deployment.

[Figure](../reports/learning-value-20261221/ambiguity-choice.png).
See `launch/d28bucore.py`, `launch/d28bugrid.py`,
`d28bu-results.json` and `d28bu.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.
