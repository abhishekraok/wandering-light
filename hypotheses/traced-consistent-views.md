# Can a learner use a question even when it finds no answer?

## Before measuring stability under resampling, 2026-12-25 Pacific

The [online learner](traced-stream-statistics.md) records an
input covariance, action frequencies and their cross moments.
A request usually shows only a few examples. Which changes to
an action prediction reflect the task, and which depend on the
particular examples? Two parts of the same request give evidence
about noise even if search found no answer. We can use that
evidence without proposing a single additional program.

[Leave-one-out tasks](https://openreview.net/pdf?id=asgBo3FNdg)
and [adaptive regularization](https://arxiv.org/abs/1307.1493)
motivate the trial. Estimate how feature differences within
a task vary across the training stream. Penalize a change
in a predicted action score along these directions. Once
absorbed in the fitted coefficients this adds no solver work
and no dependence on training questions at inference.

* Start with the [ungraded learner](traced-learning-without-requests.md),
  50k mining stream, order 0. Reuse its exact final estimates,
  library, calls and synthetic backward rules. Rebuild the feature
  covariance from the submitted action counts with calls inlined
  as at each update. Verify against the released estimator.
  Never train from a grade, a held-out example, tune or dev.
* Form disjoint random halves of the visible pairs, and
  separately leave out one and compare with the complete
  question. Use a fixed seed. Average the outer product of
  the change in standardized features. Compare using all
  requests, only submissions and only unanswered requests.
  Compare directions with their diagonal, a random relabeling,
  or an equal-trace increase in the isotropic penalty.
  Add this matrix to the normal equations of the original
  predictor with mean diagonal 0.0125, 0.05 or 0.2 alongside
  the original 0.05. Keep priors, shrinkage and price scale.
  Check that the new rule actually reduces sensitivity. A
  stable action can still be wrong.
* Before launching a full comparison, test the original,
  all-questions and equal-trace controls on tune, then compare
  masks or strengths if informative. 10k and 50k, lifted
  vocabulary, lazy, call cache and 10% joins. Expect greater
  accuracy on 4+ steps, where correct programs need several
  choices. A useful result gains a point at one cap, loses
  at most half a point at the other and improves 4+ at the
  winning cap, or saves 10% solver CPU at equal or better
  accuracy. Compare against a uniform increase in shrinkage
  at the same scale before crediting consistency. If promising,
  check orders 1 and 2 and make the update live. Compare
  held-out training groups at the first attempt rung covering
  total CPU and elapsed including training. Increase the
  cheaper budget by 25%, 50%, 100%, then double further
  as needed. Require independent grading and a positive
  source-paired interval before a dev registration.

Private pilot under `checkpoints/learning-value-20261221/`
in the main checkout.

## The predictions change less, 2026-12-25 Pacific

**Neither stability penalty meets the solve or CPU rule.**
The ungraded learner did show a useful property. Penalizing
directions in which views disagree reduces variation almost
as much as shrinking the entire predictor, with much less
change to the size of the estimator. At a mean penalty of
0.05 the leave-one-out change in score drops by 15.67%
vs 13.09% for isotropic shrinkage. The weight norm falls
by 6.81% and 26.01% respectively. On disjoint halves the
corresponding reductions in disagreement are 14.31% and
12.49%. These are root mean square changes on the same
mining inputs used to measure the penalty.

| Penalty | Strength | 10k tune | 4+ | 50k tune | 4+ |
|---|---:|---:|---:|---:|---:|
| None | 0 | 68.38% | 53.98% | 72.51% | 64.60% |
| Isotropic | 0.0125 | 68.73% | 55.75% | 71.82% | 63.72% |
| Halves | 0.0125 | 69.07% | 55.75% | 72.16% | 63.72% |
| Leave one out | 0.0125 | 69.07% | 55.75% | 72.16% | 63.72% |
| Halves, diagonal only | 0.0125 | 69.07% | 56.64% | 72.16% | 64.60% |
| Halves, shuffled | 0.0125 | 68.38% | 54.87% | 72.16% | 64.60% |
| Halves, submissions | 0.0125 | 68.73% | 54.87% | 72.16% | 63.72% |
| Halves, unanswered | 0.0125 | 69.07% | 55.75% | 72.16% | 63.72% |
| Leave one out | 0.05 | 68.04% | 53.98% | 71.82% | 62.83% |
| Leave one out, unanswered | 0.05 | 69.07% | 55.75% | 72.85% | 65.49% |

The best result with unanswered questions costs an extra
2.87 CPU seconds for views in this offline implementation.
It gains 0.34 points at 50k. Stop before a live update.
The training replay reproduced the original prices and
feature statistics. All independent grades agree. See
`launch/{viewfit.py,views-vat.sh,views-vbt.sh}`,
`va-fit.log`, `va.json`, `v{a,b}t{10,50}-proof.json`
and `audit-v{a,b}t{10,50}.json`.

## Before using extra views of verified computations

A verified program can label many requests.
[Resampling visible examples](#the-predictions-change-less-2026-12-25-pacific)
reduced prediction changes. Here we can
also use the real examples already checked
during training. Can we get better predictions
and programs from the same search?

* Use the static 100k verified practice from
  the [combined solver](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver),
  with early checks on mining sources only.
  Reproduce the original words, definition
  choices, usage counts, prices and stopping
  model. Only change the features used to
  train prices. Each verified path keeps
  exactly the same total target weight and
  the same prior. Never use examples beyond
  the displayed ones on a scoring request.
* Compare the original fit with equal mass
  on the original request and one new view.
  For the latter choose uniformly without
  replacement from the combined examples,
  at the original width. Also use all the
  examples as one view, and use only the
  uniform view as a replacement. As controls
  split weight over the original plus a
  bootstrap of just the displayed pairs,
  or over the original plus a new view
  assigned at random from another task.
  Standardize by the features used to fit.
  Use 942773 and the same input-based draw
  as [the teacher](traced-teaching-with-fewer-examples.md#before-paying-for-a-second-exam-inside-one-practice-job).
* Evaluate on training tune with the original
  public deployment at 100k and 200k. Compare
  with the original fit and controls, using
  95% paired intervals by generating source.
  Check source exclusion, feature and action
  mass, decisions, prices and grades. Measure
  predictive loss on the actions in solutions
  verified by the original 200k deployment
  as a diagnostic with selection bias.
  Keep this score separate from solving.
* Expect at least half a point more solves
  on average with split mass on the original
  and the new view. To test it at full cost,
  require this much, no average loss at 4+,
  under half a point more wrong and at most
  2% more deployment executions. Also require
  better solves than both controls. If a
  single replacement passes the same checks
  and matches or beats it, prefer the simpler
  replacement. No timing, dev or locked test.
  Prefix `d28nj`. 2026-12-30 Pacific.

## A new view of a verified solution misses the solve threshold

![New examples of the same program](../reports/learning-value-20261221/new-views-of-a-verified-program.png)

**Keep the original request.** Splitting the
weight of a verified path between its original
and fresh examples gained 0.17 points on tune
[−1.37, +1.77]. It beat both controls in the
mean but missed the half point for a timed
comparison. Replacing the original altogether
fared worse.

| Price fit | Solved at 100k | At 200k | Mean | Mean 4+ | Wrong | Calls vs original | Loss vs original |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 76.98% | 77.32% | 77.15% | 68.58% | 17.87% | 0.00% | 0.00% |
| Original and new | 76.98% | 77.66% | 77.32% | 69.03% | 17.53% | −1.04% | +0.80% |
| New only | 76.63% | 76.98% | 76.80% | 68.58% | 17.87% | +0.70% | +7.69% |
| All pairs in one view | 76.29% | 76.63% | 76.46% | 68.58% | 18.21% | −0.49% | +4.82% |
| Original and resampled original | 76.63% | 77.32% | 76.98% | 69.03% | 17.87% | +5.66% | +0.16% |
| Original and shuffled new | 76.29% | 76.98% | 76.63% | 66.81% | 17.87% | +4.28% | +14.10% |

* New views drew uniformly without replacement
  from all previously checked training pairs at
  the displayed width. Shuffling assigned each
  path another task's new view. Calls are VM
  executions in deployment. For the split fit,
  4+ changed by +0.44 points [−1.22, +2.73]
  and wrong by −0.34 [−1.96, +1.23]. Intervals
  pair generating sources at 95%.
* Loss measures mean negative log probability
  of priced calls from the original 200k
  solutions. These labels are chosen by the
  original policy. 97.78% of its successes
  had a priced call. Copy and special completion
  markers were outside the price fit. No
  variant improved this diagnostic.
* Checked eligibility, verified paths, priors,
  standardization, target weight, fitted models,
  stopping decisions and grades. Used the same
  original displayed examples on every tune
  run. No timing, dev or locked test.
  Registered in `afbaa49c`. See
  `checkpoints/learning-value-20261221/` for
  `d28nj-results.json`, `d28nj.log`,
  `d28na-cells.json`, `launch/d28njgrid.py`,
  `launch/d28navgrid.py`, `launch/d28naread.py`,
  `launch/d28negrid.py` and `launch/d28auopt.py`.
  2026-12-30 Pacific.
