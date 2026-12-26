# Can the learner rebuild useful operations after losing them?

## Before changing the initial language, 2026-12-26 Pacific

A hard test of a system that grows its own code is to
remove useful code supplied by its author. Can it
reinvent what it needs? [DreamCoder](https://arxiv.org/abs/2006.08381)
motivates learning new primitives. Here the solver starts
with an explicitly reduced language. Contrast the value
of invention with its value when the original actions are
available. An apparent benefit could come entirely from
relearning the missing operations.

### Choose operations using the machine alone

* Use the [reconstruction study](traced-learning-prices-without-requests.md)
  which asked the solver to express one operation using
  others. Its task-independent example problems let us
  choose potentially redundant actions without seeing
  demand. A preliminary scan of the original probes found
  apparent alternatives for 54.62% of the eligible targets.
  This includes familiar operations such as addition
  and minimum. Some alternatives may be coincidences.
* Rank verified reconstructions by number of actions
  including reads, then target name and action sequence.
  Limit them to eight actions. Require agreement on
  valid examples of the target from the four other
  exploration seeds, with independent concrete replay.
  Check actual expansion and types. Walk in order and
  remove the target unless it is already removed or
  needed for a chosen reconstruction, or any ingredient
  has been removed. Keep emitted operations unchanged.
  The solver can still use the same underlying VM.
  The missing shortcuts disappear as **choices**. The
  learner does not receive their definitions or the
  reconstructions.
* These tests do not prove equivalence. In particular
  valid examples need not expose differing domains.
  Measure agreement on the original and additional
  probes together for any recovered functions, requiring
  the original argument types. Count binary functions
  matching with arguments exchanged as well, recording
  that separately. Count candidate calls only when
  executing them as actual actions on correct paths.
  Use these diagnostics after freezing the learner.

### Learning and performance

* Compare the original and reduced languages on training
  only. Remove dependence on handcrafted prices, numeric
  features and inverse operations. Use equal starting
  prices, the [anonymous relation encoder](traced-relational-transfer.md),
  forward search, call caching and lazy evaluation.
  No external solutions, grades or solution metadata in
  practice. Keep request order, refresh points and seed
  fixed across languages. Vocabulary size for the
  schedule stays at the original size.
* Use one pass of 25k practice. Compare learning only
  prices with also learning functions, keeping them
  [unavailable until deployment](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  so the two versions see exactly the same programs.
  Rebuild and check every history and estimate. Deploy
  on tune at 100k, the usual first order. Check the
  wrong-answer rate and longer problems, then replay
  grades independently.
* Primary measure is how much the gain from invention
  increases on removing actions. Predict a wider gain,
  covering at least a quarter of the initial loss from
  removal. Advance to all orders and excluded training
  sources if the initial loss is at least a point, the
  change in gains is at least half a point and the
  reduced learner with inventions improves both overall
  and on 4+. Also advance if the reduced learner with
  functions matches the original with functions to
  half a point at 15% lower CPU and elapsed, or beats
  it by a point at covered cost with no 4+ regression.
  On transfer require a positive paired 95% lower
  bound for a larger gain. Check whether the advantage
  comes from recovering the particular missing actions
  or inventing different code.
* Include preparation, practice, deployment and grading.
  This is a test of whether a learner can compensate
  for its initial language, not a proposal to spend
  compute constructing a restricted language in service.
  Report construction separately. To credit a solve
  advantage give the cheaper baseline 10%, 25%, 50%,
  then twice as much search and keep doubling until
  both clocks cover. No dev or locked test. Evidence
  prefix `lost` in `checkpoints/learning-value-20261221/`.
