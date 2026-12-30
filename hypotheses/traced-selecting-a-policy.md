# Can a learner predict which of its representations to trust?

## Before choosing the policy that will search

The [compressed policy](traced-learning-a-basis.md#a-small-fitted-basis-nearly-ties-the-full-search-policy)
gave about the same solve rate as the full one
despite changing most prices. How much headroom
does this conceal? Choosing a policy before a
request enters search avoids a [restart](traced-another-policy.md)
and avoids [paying to compare two answers](traced-agreement-across-searches.md).
The chooser needs evidence that predicts **which**
search would work. Predicting that disagreement is
likely is easier.

* Use the already graded and audited 100k training
  exclusions from `d28bh`. Compare the full and
  per-request rank 32 fits on the same library.
  Nothing on tune, dev or test. Pair by source
  and check 4+ separately. Partition differences
  into abstentions, conflicting answers and
  changes in correctness. Report the oracle
  improvement over the stronger single fit and
  the fraction that requires replacing an
  apparent solution. Check if **input PCA**
  offers as much complementarity.
* First try to choose from the price vectors alone.
  Measure total variation between the policies, how
  well it predicts a change in correctness and
  how much of the oracle gain occurs above the
  median disagreement. Test a preference for
  lower entropy. Also test the opposite choice
  and a fixed preference for the small model on
  the highest quarter by total variation. Rank
  thresholds here use all **unlabelled** requests
  in the deployment, so this last rule is a
  batch diagnostic.
* A different way to estimate confidence uses the
  same request with less evidence. Recompute each
  policy after dropping each shown pair in turn.
  Prefer the policy whose action distribution
  changes less on average in total variation.
  Also try reversing this preference. Fall back
  to the dense policy on ties. No conditioning
  on actual search behaviour. Charge **neither**
  the second fit nor the chooser for this screen,
  which can only disqualify a method.
* Expect at least 1 point of headroom, and at
  least 60% AUC for disagreement predicting a
  change in correctness. Expect the stability
  rule to recover at least a quarter of the
  possible gain. Require a 0.50 point gain with
  a positive lower bound over the stronger policy
  and higher 4+ before charging it live. If
  headroom is under a point even with perfect
  routing, stop. Otherwise look for ways to learn
  about the differences without a second search.
  Prefix `d28bn` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Confidence does not resolve the disagreements

**Most of the opportunity requires replacing
an apparent solution.** A perfect choice between
the full and compact policies could recover
1.07 points [0.63, 1.56]. Choosing by stability,
entropy or disagreement recovered none. No
live router warranted.

| Choose before spending 100k | Solved | 4+ |
|---|---:|---:|
| Full policy | 75.74% | 61.52% |
| Per-request rank 32 | 75.79% | 60.96% |
| More stable predictions | 75.79% | 60.81% |
| Less stable predictions | 75.74% | 61.66% |
| Lower entropy | 75.79% | 61.24% |
| Higher entropy | 75.74% | 61.24% |
| Compact if disagreement in top quarter | 75.74% | 61.52% |
| Perfect choice | 76.86% | 62.36% |

* The policies disagreed about submitting at
  all on 0.58% of requests. On 11.35% they
  returned different programs. Only 15.88% of
  those conflicts changed correctness. Relative
  to full, the small model solved a different
  1.12% while losing 1.07%. Of the possible
  improvement over the small model, 86.36%
  requires replacing a visible fit. Reopening
  only abstentions can gain at most 0.15 points.
* Disagreement in predictions had 56.99% AUC
  for a change in correctness. Just 59.09% of
  the possible gains over the smaller policy
  were above the median disagreement. At 4+
  the perfect choice could improve on the
  **full** policy by 0.84 points. Input PCA
  as the other policy lowered the overall
  opportunity to 0.63 [0.30, 1.00] over full.
* This comparison gives the selector all fits
  free and replays the archived programs.
  Neither the extra fit nor the cost of prediction
  could rescue this approach. The more important
  question is what makes one plausible answer
  better than another. Start with the [earlier
  shared searches](traced-behavioural-evidence.md#headroom-in-the-same-chart)
  where there was considerably more headroom.

[Figure](../reports/learning-value-20261221/choosing-the-search.png).
The price computation saw visible examples and
stored matrices only, before loading the already
audited outcomes from the excluded training folds.
See `launch/d28bngrid.py`, `d28bn-results.json`
and `d28bn.log` in `checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before learning where a policy update applies

Lower [model uncertainty](#confidence-does-not-resolve-the-disagreements)
was a poor reason to choose an alternative
policy. A correction gives us another option.
Learn the part of the input space where the
new policy got its extra lessons. Can local
updates retain the new successes and protect
the old ones?

* Use the [paid retry comparison](traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs).
  Hold the 200k deployment limit fixed. Compare
  the ordinary policy with diverse retries and
  repeat separately with uniform. Check prior
  grades, all memberships and original fits.
  Choose one policy from displayed examples
  before searching. Replay full responses from
  the already measured arms. Training sees only
  the corresponding practice sources.
* Standardize ordinary request features on
  practice with the usual floor of 0.25.
  Predict whether a request supplied a verified
  correction with ridge regression and penalty
  16. Use the update if the score exceeds the
  training mean. Also try the correction rate
  among the nearest 32 practice requests.
  As controls predict only whether a retry was
  attempted, shuffle correction labels within
  practice, route randomly at the same average
  usage in expectation, or choose the opposite
  policy. Report perfect choice separately.
* Measure selection rate, share of new successes
  and losses selected, solve, wrong and 4+ rates.
  Use 95% intervals paired by source. Test the
  prediction of a correction itself by leaving
  out each scoring group, using its own static
  practice result only to evaluate the prediction.
  Check the split and consistency of these labels
  independently. Use AUC with ties split equally.
* Expect predicting correction to exceed 65%
  AUC. For the ridge rule with diverse retries,
  expect at least half a point over ordinary
  search, an improvement over using all updates
  and no loss on longer tasks. Require all
  three, a positive paired lower bound versus
  ordinary, under half a point more wrong, and
  gains over random routing and predicting retry
  alone to test a live choice. Other comparisons
  are diagnostic. No timing, dev or locked test.
  Prefix `d28nl`. 2026-12-30 Pacific.

## Correction likelihood predicts a lesson better than its use

![Gating the update from the practice log](../reports/learning-value-20261221/knowing-where-corrections-help.png)

**Skip this choice.** From examples alone a
ridge fit predicted which practice requests
yielded a correction at **79.91% AUC** on new
sources. That is the chance it ranks a corrected
request above an uncorrected one, splitting
ties. Choosing updated prices on above-average
scores solved 77.55%. Applying the update
everywhere solved 77.59%.

| Diverse retries, policy used | Choose update | Wins kept | Losses kept | Solved | 4+ solved | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 0.00% | 0.00% | 0.00% | 77.30% | 64.89% | 18.31% |
| Always update | 100.00% | 100.00% | 100.00% | 77.59% | 64.33% | 17.92% |
| Predict correction | 42.86% | 64.71% | 54.55% | 77.55% | 64.61% | 17.97% |
| Nearby corrections | 18.31% | 29.41% | 27.27% | 77.40% | 64.61% | 18.12% |
| Predict retry | 44.86% | 64.71% | 54.55% | 77.55% | 64.89% | 17.97% |
| Shuffle labels | 49.78% | 52.94% | 63.64% | 77.40% | 64.47% | 18.27% |
| Opposite rule | 57.14% | 35.29% | 45.45% | 77.35% | 64.61% | 18.27% |
| Random, expected | 42.86% | 42.86% | 42.86% | 77.43% | 64.65% | 18.15% |
| Perfect choice from grades | 0.97% | 100.00% | 0.00% | 78.13% | 65.45% | 17.34% |

* The update added successes on 0.83% of
  requests and lost them on 0.54%. Wins and
  losses kept measure use within these groups.
  Perfect choice also avoids a wrong answer
  where both policies fail. Versus ordinary,
  predicting corrections gained 0.24 points
  [−0.15, +0.64] and changed 4+ by −0.28
  [−0.99, +0.41]. It gained 0.12 [−0.14,
  +0.38] over random selection and 0.00
  [−0.29, +0.30] over predicting retries alone.
  Differences use unrounded rates. Intervals
  pair generating sources at 95%.
* Predicting whether practice would even try
  again gave 80.87% AUC on **corrections**.
  Nearby corrections gave 67.44%, shuffled
  labels 49.78%. With uniform retries, the
  ridge predictor had 76.29% AUC and selected
  43.01% of updates. It kept 56.25% of wins
  and 75.00% of losses. Solve rates were
  77.30% with this choice, 77.50% always
  updating and 78.08% with perfect choice.
* Rechecked fits, membership, grade audits,
  answers and repeat labels across folds.
  Chose from displayed examples. Held-out
  practice labels only scored the predictions.
  This replay used 200k throughout. The updated
  model [exceeds the spending limit at 200k](traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs).
  No timing, dev or locked test.
* Registered in `e55ff858`. See
  `checkpoints/learning-value-20261221/` for
  `d28nl-results.json`, `d28nl.log`,
  `d28ni-frozen.json`, `d28ni-results.json`,
  `launch/d28nlgrid.py`, `launch/d28nicheck.py`
  and `launch/d28nipilot.py`. 2026-12-30 Pacific.
