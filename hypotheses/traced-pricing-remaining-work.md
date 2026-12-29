# What should change when search has ruled out the easy answers?

## Before learning from the effort to reach each lesson

Suppose a question looks easy. A solver starts with
the likely short explanations and finds none that
works. What should it do differently now? Longer
search can use evidence from previous requests that
also took time to resolve. This draws on
[dynamic heuristic selection](https://arxiv.org/abs/2006.08246).
[Reweighting examples by learning progress](traced-learning-progress.md)
updated the guide for the entire search.
[Rewarding partial matches](traced-learning-from-partial-solutions.md#in-place-feedback-changes-few-answers)
examined candidate values during search. Try conditioning
an action estimate on the simple observation that
**the current search still needs an answer**.

* Use 100k verified practice and the 96-function
  [PCG fit](traced-fitting-search-prices.md) separately
  on each training complement. Reproduce predictions,
  counts and compressed labels, ignoring input copies.
  Observe whether the original untrained search on each
  practice request needed over 2,048 attempts for its
  verified program. Also test 512 and 8,192. Include
  inverse completions using the attempts actually paid.
  No information on a new request is available beyond
  its displayed examples and search so far.
* The primary statistic for an action is its log ratio
  of observed to expected occurrences on late solutions.
  Compute expectation by summing the original learned
  probabilities times each path's action count on these
  same questions. Add four to each sum before dividing.
  Add that statistic to each action's logit only for
  late searches. Freeze all shared weights. Include
  the same residual calculated over all examples and
  shuffling the late bit within compressed action count
  bands (one, two, three or more) at seed zero. Compare
  the marginal log ratio between late and all action
  distributions with the same smoothing, and simple
  temperature changes multiplying logits by 0.9 or 1.1.
* First score the verified programs from original 100k
  deployments on excluded sources. Measure relative
  negative log probability per action for solutions
  beyond each threshold. Report separately at 4+ and
  excluding backward completions. Check the effects
  on early answers as a diagnostic. No claims about
  finding solutions earlier from prediction alone.
  Pair 95% intervals by generating program. As a check,
  measure the same shifts on the untrained solutions
  rewritten in the learned vocabulary. They may use
  different algorithms. Do not train on either set.
* Test changing costs in a live search if either the
  primary or marginal statistic reduces action loss
  by at least 0.5% on late deployments and improves
  on their 4+ and forward-only subsets, beating the
  shuffle. Prefer 2,048 then 512 then 8,192. Give
  both simple temperatures a live control if it
  survives. If only the untrained solutions improve,
  identify what the new search changed before trying
  to adjust it. No new evaluation on dev or locked
  test. Records in `checkpoints/learning-value-20261221/`,
  prefix `d28tail`. 2026-12-29 Pacific.
