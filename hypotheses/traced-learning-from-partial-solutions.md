# Can the solver learn from close calls on the current problem?

## Before observing partial fits, 2026-12-21 Pacific

Instead of waiting until after a solution, use evidence
available in an unsuccessful prefix of a search. A procedure
that already works on part of the input set may contain
useful calls. If all it did was return a common answer by
chance, boosting it can be harmful. Try measuring how much
better it did than expected from its own search distribution.

[Probe](https://arxiv.org/abs/2010.08663) learns a grammar from
partial solutions. The [credit experiment](traced-operator-credit.md)
rewarded new values regardless of the goal. Try to learn which
feedback predicts the final program on top of the existing
trained policy, using the same operations and no hand-coded
closeness for any particular type. Unlike the
[selector](traced-behavioural-evidence.md), change which
programs get tried before the first answer. No invented
output labels, reference code or grades at deployment.

* First use an eager prefix of 256, 1024 or 4096 forward
  attempts at the prices predicted for this request.
  Submit a full match immediately. For the rest, measure
  how often proposals containing an operation match a subset
  of the desired examples. Track distinct operations in
  the program and the final operation separately, including
  complete constant columns. Also measure matches against
  shifted answers as a control for outputs that are easy
  to hit. Record cheapest witnesses for different matched
  subsets. Never use the grading pairs to compute these
  features.
* Check whether the prefix helps predict the words of a
  verified solution. Use only the mining archive of the
  [corrected model](traced-counterexample-teacher.md). On
  tune, use the corresponding program targets when the
  ordinary continuation found a verified solution. Any
  target without an ordinary expression tree needs separate
  treatment and does not enter this diagnostic. Measure
  paired change in log loss relative to the starting model.
  Compare a common logit bonus for any calls in the best
  partial fits with a contrast against the shifted targets
  and a shared learned linear correction. Try bounded
  discounts of 1, 2 or 4 cost units or attenuate the fitted
  correction by half. Avoid re-learning the popularity of
  the most frequently attempted operations. Compare to just
  learning from visitation and word prices, including
  controls that ignore which answers matched. Keep the
  dictionary fixed. Use the original starting prices in
  any control for which the prefix supplies no evidence.
* Test promising rules at 10k and 50k total attempts on
  tune. The prefix comes out of the same budget. Include
  repricing, restarts, prefix work and verification in the
  timed cells. Use the unchanged delayed execution and
  10% joins for the remainder. Compare the original,
  the identical restart at original prices and updates
  using partial credit. Check full solves and longer
  problems separately. Include the cost of the prefix
  even when a restart repeats work. Where a simpler rule
  is cheaper, give it 25%, 50%, then 100% extra work as
  needed to cover CPU and elapsed. Keep process, native
  binary and clock controls the same. Recheck close or
  noisy timing comparisons in both orders.
* Predict a reduction in log loss for the real signal.
  Stop the supervised variant if it cannot outperform
  the price and visitation baseline on tune. Regardless
  of proxy quality run at least the unsupervised rules.
  For advancement require at least a point above the
  covered ordinary and restart controls on one budget
  with a positive change at 4+ steps, no more than
  half a point lost at the other cap, or 15% lower
  CPU and elapsed with no solve loss. Attribute a gain to
  partial solves only if it beats ignoring the matches.
  Verify any gain on excluded training groups with
  disjoint fits and a paired source interval before
  planning a dev comparison. Do not fit on tune, dev or
  test. Keep raw evidence, provenance and pilot sources
  in `checkpoints/learning-value-20261221/`.

A broader reason to try this is that a system which can
extract feedback from its own unsuccessful exploration
can adapt even on the first encounter with a new task.
It cannot assume that every partial agreement is progress.
