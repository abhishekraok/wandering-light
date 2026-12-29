# Should a learner train with more functions than it can call?

## Before separating the training and deployment vocabularies

The [compression control](traced-keeping-new-functions.md#predictable-functions-still-deserve-shortcuts)
kept all training labels and dropped low-ranked
calls after training. Learning a larger vocabulary
can change which action gets credit in a solution.
A frequent operation buried inside a rare shortcut
might deserve a different price than the same
operation used alone. [Subclass Distillation](https://arxiv.org/abs/2002.03936)
learns additional labels for teaching a student.
Here the extra labels come from verified search
and we can keep the original policy. Compare
[earlier pruning](traced-retiring-functions.md)
and [choosing a smaller library](traced-diverse-inventions.md).

* Fix the deployment vocabulary at the first
  half of the usual 96 functions by estimated
  compression savings. Train with the full set
  and remove the second half from search
  without changing any prices. The direct
  control trains from scratch using just
  those same first 48. Check exact equality
  of callable definitions. Compare with the
  full learner as well. On the same practice
  data, report what happens if we drop all
  learned functions versus fitting ordinary
  actions alone.
* Use the same verified practice from the
  excluded-source comparison. Fit by PCG.
  At deployment allow 100k attempts, the 10%
  reserve and final fit for all. The cutoff is fixed independently
  of any test of reconstructibility. Confirm
  prices and regrade. As an additional check
  on the proposed mechanism, remove the unused
  actions from price normalization too. Report
  how often the common prices change.
* Expect training wide and searching with
  half the library to gain at least 0.25
  points over training at half size and to
  stay within 0.25 of full. Require at most
  0.50 points lost on 4+ and at most 0.25
  more wrong against either for a cost trial.
  Report 95% intervals paired by source.
  Stop this route if direct training works
  as well. No charge or dev claims from this
  screen. No locked test.
  Prefix `d28gs` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Half the calls and all the training labels pass the screen

![Training and deployment vocabularies on excluded sources](../reports/learning-value-20261221/training-with-extra-functions.png)

**Test this at matched cost.** With the same
functions available to search, learning prices
for the larger library reached 77.50% versus
77.06% for training at half size. The difference
of 0.44 points [−0.20, 1.08] passes the screening
threshold but includes zero. The corresponding
gain over deploying all calls was 0.63 [0.05,
1.18]. On 4+ these gains were 0.42 and 0.98
respectively. Wrong fell 0.39 points against
each. All intervals are 95% paired by source.

* Removing the tail from the normalization
  changed 17.28% to 18.90% of rounded action
  prices across the training exclusions. That
  version reached 77.20%, a 0.29 point deficit
  [−0.10, 0.70] against the full normalization.
  Directly training at half size changed 30.75%
  to 35.74% of prices. These are shares of
  request and action pairs. Label assignment
  and the total probability mass left on
  unavailable actions both merit controls.
* At the extreme, dropping **all** inventions
  without changing prices left 73.89%. Training
  directly for the original vocabulary gave
  75.45%, a lead of 1.56 [0.63, 2.52]. Each
  policy used the same verified practice, 10%
  reserve and final fit. Shrinking the menu
  independently of its effect on prices can
  hurt. The comparison includes training
  sources only.
* Verified call definitions, remaining prices
  and grades. Registration `1cb2de7c`,
  `d28gs-choices.json`, `d28gs-frozen.json`,
  `d28gs-results.json`, `launch/d28gsgrid.py`,
  `launch/d28gsfit.py`, `launch/d28gsscore.py`.
  No dev or locked test. 2026-12-29 Pacific.

## Before paying for the extra training labels

* Add a public option to expose only the
  first functions in the stored order. Keep
  all labels for normalization. Require exact
  parity with the previous private export,
  including task decisions and work. Leave
  existing behavior unchanged by default.
* Set the candidate at 100k, 96 learned
  functions and 48 callable, with a 10%
  reserve and final fit. Compare with the
  original full learner and the direct
  48-function learner. Also compare with
  ordinary action prices trained on the same
  practice. Keep the normalization ablation
  above as a mechanism check. All competitors
  get the same search options.
* Replay the same verified practice cost
  once per exclusion. Retime PCG and search
  in fresh processes over three rotations
  with warm builds, charging the common fit
  to both deployments when shared. Sum over
  exclusions before taking medians. Starting
  at 100k, allow 105k, 110k, 125k, 150k, 175k,
  200k and double. Move up only until both
  CPU and elapsed cover the candidate. Report
  the preceding budgets. Regrade and require
  exact agreement across rotations.
* Predict at least 0.25 points of gain on
  solves against each covering control, no
  drop on 4+ and at most 0.25 points more
  wrong. Require those margins and a positive
  95% lower bound by source against at least
  one of the full and direct half-size
  learners before a frozen comparison on
  reused dev. No dev or locked test here.
  Prefix `d28gt`. 2026-12-29 Pacific.

## The smaller menu leads at covered cost with an uncertain gain

![Training with more labels than the solver can call](../reports/learning-value-20261221/paying-for-extra-labels.png)

**Keep [the prefix option](../docs/GUIDE.md#limit-the-callable-library-after-training)
experimental.** The 100k candidate solved 77.50%
with 64.61% on 4+ and 17.49% wrong. Its gain
over the full learner fell to 0.54 points
[0.00, 1.07] once we covered both median
clocks. The lower bound is exactly zero.
Against training directly at half size the
gain was 0.29 [−0.34, 0.93]. Neither clears
the preregistered screen for a dev comparison.

| Competing learner | First covering budget | Gain on 4+ | Wrong change | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| All calls | 105k | +0.84 | −0.34 | −0.81% | −0.83% |
| Train for half | 125k | +0.14 | −0.49 | −2.40% | −1.21% |
| Prices alone | 125k | +3.65 | −1.90 | −2.96% | −1.19% |

Differences are candidate minus competitor,
in points for outcomes. Versus prices alone
the solve difference was 1.90 [0.83, 2.97].
This comparison uses the same excluded training
sources and 95% intervals by source throughout.

* At the preceding budgets the full library
  reached 76.86% at 100k, direct half 77.11%
  at 110k and prices alone 75.50% at 110k.
  At identical 100k the candidate actually cost
  1.12% more CPU and 0.81% more elapsed than
  full. The extra 5% of search for full put its
  elapsed time just above the candidate by
  median. One rotation still favored full by
  0.30%. Treat this as close on both clocks.
* The [public implementation](../experiments/traced_fragments/run.py)
  reproduced the private export exactly,
  including decisions and counters. All repeated
  fits reproduced their weights. Independent
  grading passed. Lint and available traced and
  pricing tests passed. The corpus-integrity
  test skipped for missing local Hub payloads.
  No dev or locked test.
* Registration `d2356e84`, code `0b1d966e`,
  `d28gt-tests.log`, `d28gt-frozen.json`,
  `d28gt-results.json`, `launch/d28gtgrid.py`,
  `launch/d28gtlive.py`. 2026-12-29 Pacific.

## Before separating label credit from the price of adding a step

Removing functions while keeping their prices
leaves some probability mass unavailable. If
the remaining probability sums to p, every
available action costs an extra −2 log p before
rounding and clipping, compared with normalizing
over just those actions. A read still costs
three. This prices how many operations a search
should use as well as which ones it should use.

* Check that identity at every deployment
  request, including clipping. Use only
  verified practice rows to estimate a fixed version
  of the missing mass penalty. Compare with
  a seeded reassignment from training inputs
  to separate the mean, spread and conditioning.
  Keep exactly the original active logits for
  all three comparisons, and use the same
  prefix of 48 functions.
* Cross these penalties with a policy trained
  directly on those 48. If the main benefit
  can be recovered by a constant or the same
  per-request fee after direct training, most
  of the evidence favors controlling length.
  The complementary check gives direct training
  its own fee by adding a single end label to
  the training counts for each verified
  solution. This label can never run. Compare
  with imposing the empirical constant for
  that label and fitting a separate binary
  continue or stop model. Also test this
  last group when all 96 functions can run.
* Use fixed 100k search on the same excluded
  training sources, with reserve and final fit.
  Reproduce both original price policies, verify
  all price offsets and check submitted answers.
  Report solve differences with 95% intervals
  paired by source. Treat the joint end label
  as the primary new learner and the other
  fees as mechanism checks. Predict the mean of the
  learned penalties explains at least half the
  gap to zero penalty. Allow 0.20 points as
  a practical tie with full normalization.
  For a different algorithm to warrant timing,
  require at least 0.30 points over the original
  training at the same size, no loss on 4+,
  no more than 0.25 points extra wrong, and
  at least a tie with the full-label prefix
  within that margin. No dev or test.
  Prefix `d28gv`. 2026-12-29 Pacific.
