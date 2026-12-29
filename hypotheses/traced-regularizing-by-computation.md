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
