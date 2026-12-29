# Does preferring a cheaper computation improve generalization?

## Before comparing execution cost with description length

Search learns a preference over actions from
earlier discoveries. Two programs it rates
similarly can do very different amounts of work.
Could the work to run a matching program reveal
whether it is accidental? The [speed prior](https://people.idsia.ch/~juergen/speedprior.html)
motivates this question. Here time is measured
with interpreter steps on the examples, and there
is no claim of implementing a universal prior.
[Pricing actions before search](traced-pricing-execution.md)
penalized some useful operations.
[Checking where programs run](traced-behavioural-evidence.md#the-local-domain-seldom-distinguishes-competing-answers)
rarely helped choose among completed programs.

* Use that same 50k archive on all excluded
  training sources with tune separate. Keep the
  first eight visible fits within 4,096 attempts
  of the first, and the 512 window as sensitivity.
  Retain every original task, fallback, join and
  miss. Check independent labels and model digests.
  Execute full candidate programs on shown
  inputs with the project interpreter. Do not
  use hidden inputs for the choices.
* Prefer minimum mean fuel on the shown inputs
  alone, or add its negative log to the original
  log preference (minus half the search cost).
  The latter is primary. Compare maximum steps,
  program token length, action count, reversed
  fuel preference, permuted evidence, and steps
  beyond the cost of reading the program. Use
  the same unit coefficient on logs. A correct
  output must replay on every shown input before
  it is eligible. Break ties by discovery order.
* Can earlier searches teach when speed matters?
  Fit the same logistic estimator as in the
  domain study on verified 100k practice, before
  any task in the scoring group. Compare the
  previous effort features (attempts, actions
  and tokens) against adding log mean and log
  maximum steps. Also try adding only the new
  terms to the original log preference. Fit on
  submissions with true and false feedback.
  No original solutions or task tags as features.
* Expect the combined price to give at least
  0.25 points overall with a positive change
  on 4+. Require this on excluded sources and
  a lead over token length, and check the paired
  interval before paying to collect alternatives
  live. Report ambiguity, pairwise ordering, gain
  and loss, and mean fuel saved across common
  successes separately. If the solve gain falls
  short, any method saving 10% in shown fuel
  with no loss in mean solves justifies testing
  the cost of executing the chosen programs on
  fresh inputs. No timing claim here. Prefix
  `d28ey` under `checkpoints/learning-value-20261221/`.
  No dev or locked test. 2026-12-29 Pacific.

## Faster explanations can lose correct answers

![Choosing by execution time or program length](../reports/learning-value-20261221/execution-as-preference.png)

**Keep the first program.** Adding a preference
for lower mean fuel changed solve rate on excluded
sources by −0.44 points [−0.88, 0.00]. On 4+ it
lost 0.56 [−1.15, −0.14]. Choosing by mean fuel
alone saved 8.66% of interpreter work on common
successes, but lost 1.02 points [−1.93, −0.15].
The measured cost is on visible examples. It
does not include search or selecting the program.

| Preference | Solved | 4+ | Pair order | Mean fuel | Tune |
|---|---:|---:|---:|---:|---:|
| First | 75.69% | 60.96% | 82.14% | reference | 73.88% |
| Add log mean fuel cost | 75.26% | 60.39% | 80.92% | −3.90% | 73.20% |
| Add log peak fuel cost | 75.26% | 60.39% | 80.92% | −3.89% | 72.85% |
| Add log token cost | 75.50% | 60.67% | 81.58% | −2.97% | 73.54% |
| Add log action cost | 75.69% | 60.96% | 82.25% | +0.38% | 74.23% |
| Reverse the fuel preference | 74.87% | 60.53% | 79.35% | +12.30% | 73.20% |
| Rotate fuel between candidates | 75.16% | 60.67% | 80.02% | +4.60% | 73.88% |
| Charge steps beyond reading the program | 75.35% | 60.39% | 81.47% | −3.95% | 73.54% |
| Least fuel | 74.67% | 59.41% | 78.57% | −8.66% | 72.51% |
| Fewest tokens | 75.21% | 60.67% | 80.25% | −8.02% | 72.16% |
| Fit on prior search effort | 74.62% | 59.97% | 79.24% | −5.65% | 72.16% |
| Fit on effort and fuel | 74.62% | 59.97% | 79.02% | −4.84% | 71.82% |
| Add only learned fuel terms to price | 75.21% | 60.67% | 80.69% | +0.74% | 73.54% |

* In the wider window, 65.17% of requests
  offered a choice. On the 21.82% with both
  right and wrong answers, pair order scores
  the first right against the first wrong,
  with half credit for a tie. This measures
  the price assigned to the answers before
  resolving ties. Perfect choice reached 79.44%.
  The primary change fixed 0.29% of all requests
  but spoiled 0.73%. It trailed the token cost by
  0.24 points [−0.55, 0.00]. The shorter window
  gave 75.50% against the same 75.69%. No method
  reached the follow-up criteria.
* Compared mean fuel on the requests where both
  choices were correct. Averaging the individual
  percentage changes instead gives −6.61% for
  least fuel. All alternatives replayed on the
  visible examples. Checked model and data
  digests, froze preferences and scored against
  the earlier independent grades. Intervals are
  source-paired 95%. No dev or test.
* See `vh-proof.json`, `d28ey-frozen.json`,
  `d28ey-results.json`, `d28ey-detail.json`,
  `launch/d28eygrid.py`, `launch/d28eyscore.py`
  and `launch/d28eydetail.py`. 2026-12-29 Pacific.
