# Can a small teaching set rule out the easy wrong answers?

## Before choosing which examples a practice solver sees

The [one-pass learner](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
checks practice answers on a larger exam than
the one used in its search. It discards many
plausible programs. [Including more cases
up front](traced-learning-from-corrections.md)
or [returning a counterexample](traced-counterexample-teacher.md)
can yield better demonstrations at a high
price. Can the teacher use the examples
it already owns to get a more informative
search with a **smaller** set of constraints?
Only the teacher constructing practice
problems gets this choice. The policy still
learns with the original question as input.
Deployment uses only displayed pairs.

[Pu et al.](https://proceedings.mlr.press/v80/pu18b.html)
suggest looking for examples that are hard to
predict from those already chosen. Use a
simple linear version. Give each pair a row
of features. Ask for a row with high residual
variance given the previous rows. With K the
Gram matrix of these vectors, the variance at
i given indices S is

    K[i,i] − K[i,S] (I + K[S,S])⁻¹ K[S,i].

This greedily increases log determinant.
The features summarize sizes, equality,
order and value relations as in the existing
[policy](../experiments/traced_fragments/policy.py).
Center inside each question and divide by the
standard deviation floored at 0.25. Add a
constant. Also try a cheaper representation
of each displayed pair from serialized length,
token repetition and overlap, with no parsing
or execution.

* First check the signal on incorrect practice
  proposals from the combined learner. Use
  `d28lp0-group` and verify the candidate
  programs on ordinary training data. Include
  a rejected early exit when present, otherwise
  a wrong submission. Require the candidate
  to pass the shown pairs. All scoring
  requests, including training tune, remain
  excluded. Select from the further **training**
  pairs alone in this diagnostic. The originals
  cannot expose these errors by construction.
  Never consult reference code or the identity
  of the mistaken program to select examples.
* Measure how often a randomly selected
  constraint, half the normal width, or the
  normal width would rule the program out.
  Use exact sampling probabilities without
  replacement and all pairs if there are
  too few. Compare to greedy selection in
  each representation, shortest and longest
  examples by joint string length, and taking
  the most unusual rows first without updating
  the residual. Prefer earlier positions on
  ties. Also compare cost proxies from the
  length of selected inputs and outputs.
  Check each greedy step by an independent
  calculation. Pair by source. This diagnostic
  cannot establish training efficiency or
  transfer to solving.
* Predict at least five points more rejections
  on the half-width exam with the policy
  representation than with random selection,
  with a positive lower 95% bound. To advance
  use the first representation clearing that
  requirement, preferring the cheaper one
  if within two points and requiring fewer
  characters at half width than random selection
  at full width. Test both widths live. Otherwise stop and reassess.
  A live test must reshuffle the whole
  teaching pool, verify every lesson on the
  entire original exam, charge selection and
  compare with uniform examples. No dev or
  locked test. Prefix `d28my`. 2026-12-30 Pacific.

## Unusual pairs miss many errors as a first test

![How often extra examples refute incorrect training proposals](../reports/learning-value-20261221/teaching-with-a-compact-exam.png)

**The first choice was poor.** On a single
additional test the policy features exposed
46.10% of existing errors versus 61.25% for
a uniform draw. Half the normal width of
checks exposed 80.60% versus 86.07%. The cheap
features did better, missing the five point
threshold at +3.10 [−0.11, +6.35].

| Selection rule | First | Half width | Full width | Length at half width | Length at full width |
|---|---:|---:|---:|---:|---:|
| Uniform random | 61.25% | 86.07% | 93.77% | 100.00% | 100.00% |
| Shortest | 38.29% | 67.25% | 84.13% | 67.16% | 71.95% |
| Longest | 62.47% | 84.89% | 91.18% | 134.84% | 129.32% |
| Unusual policy features | 46.10% | 73.05% | 86.65% | 76.01% | 80.36% |
| Diverse policy features | 46.10% | 80.60% | 93.45% | 76.86% | 82.96% |
| Unusual text features | 44.58% | 73.30% | 89.17% | 85.32% | 92.41% |
| Diverse text features | 44.58% | 89.17% | 96.98% | 96.28% | 98.21% |

* Diverse selection discounts the directions
  already tested. With the text features this
  gained 15.87 points [+11.59, +20.32] over
  picking outliers at half width. At full width
  it gained 3.20 [+1.23, +5.20] over random.
  The more elaborate features picked especially
  short examples and lost 5.46 points
  [−9.66, −1.37] to random at half width.
  Length compares total input and output
  characters to random at the same width.
* Eligible proposals occurred on 19.34% of
  practice requests. Early guesses supplied
  31.99% of the mistakes in this comparison.
  Each candidate already passed every shown
  example. Its accuracy on additional examples
  need not predict how often new problems
  could be solved after changing the exam.
  Paired 95% intervals vary the generating
  sources. Uniform rates are exact expectations
  for these pools.
* Verified the original grades by replay,
  the eligible set and each greedy choice
  by a separate solve of the linear equations.
  Both methods missed the screen. No live
  search, tune, dev or locked test here.
  Registration `13db3390`. See
  `checkpoints/learning-value-20261221/` for
  `d28my-results.json`, `d28my.log`,
  `launch/d28mygrid.py` and
  `launch/d28myselect.py`. 2026-12-30 Pacific.

## Before starting with a typical example

The diverse exam using text alone improved
despite doing poorly at the first step.
Start instead with the example closest to
the mean feature vector. Keep the same
greedy rule on the remaining pairs. Also
try starting with the longest, with the
closest to median length, and with a
uniformly drawn example. Use earlier
positions on ties and average over all
random starts within each request. Keep
the cheap features and the same eligible
mistakes. Compare to the original greedy
order and uniform selection without
replacement. Use the same replay and
paired intervals. Check residual updates
and recover both old rates.

Predict a half-width exam starting from a
typical pair beats random by at least five
points with a positive lower 95% bound and
is within a point of the original greedy
rule at full width. Require this to try
the shorter exam in new practice search.
Keep the alternatives as diagnostics.
These are follow-ups on the same mistakes.
No tune, dev or locked test. Prefix
`d28mz`. 2026-12-30 Pacific.
