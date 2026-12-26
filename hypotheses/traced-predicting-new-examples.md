# Can a learner predict a useful counterexample to its own solution?

## Before transforming examples, 2026-12-25 Pacific

Many apparent solutions fail away from the shown examples.
A [training teacher](traced-counterexample-teacher.md) can
ask for a real counterexample. [Ranking answers by their
behavior](traced-behavioural-evidence.md) did not pay for itself.
Try changing the constraints of the search instead. An extra
example can distinguish otherwise identical intermediate results
before two programs have been constructed.

Learn what usually happens to an output if an input is transformed.
For instance, reordering an input may preserve an aggregate or
induce the same reordering of the output. The idea builds on
[augmented examples](https://glassmanlab.seas.harvard.edu/papers/ips_augex_uist20.pdf)
and [discovery of metamorphic relations](https://arxiv.org/abs/2312.15302).
The learner here gets no advice on which relations hold on new tasks.
The new pair is a conjecture and may violate a precondition.

* Begin with elementary transformations of numbers and sequences.
  Include simultaneous and single-argument changes, permutations,
  simple arithmetic and the possibility of unchanged output.
  Select candidate questions using only shown pairs, discarding known
  inputs and contradictions. Run **verified training solutions**
  on these hypothetical inputs to get noisy labels for when each
  relation holds. Record undefined outputs separately. Use the
  ordinary corrected student, training-fold models and 50k first
  fits, without test-time access to grading, descriptions, sources,
  or the generator. The trajectory archive is the only supervision
  for the predictor.
* Try empirical frequencies, conditional nearest-neighbor averages,
  regularized logistic or tree predictors. Condition on the displayed
  examples and the transformation. Check input-only invariance, joint
  transformations, unconditional frequencies and a random control
  at similar rejection rates. First screen on tune. For each request
  use the highest-confidence eligible contradiction, varying the
  threshold. Reserve a control with the original fit alone.
* Predict that we can challenge a wrong answer on at least 1.5%
  of all requests while challenging a correct one on at most
  0.5%. This optimistic screen measures how much could be gained
  before paying for a replacement. Require this on tune or a positive
  net difference of at least 1.5 points with 4+ also improving.
  Use paired intervals grouped by generating program in confirmation
  with all supervision outside the held-out training fold.
  Also measure the rate at which known training corrections pass
  the predicted example, using excluded sources. Never use a target
  on these new inputs to pick an answer on unseen requests.
* Only if there is room, rerun the solver with the new constraint
  debited from the original allowance. Keep the original answer
  if no alternative is found. Include inference, probes, restarts,
  training and verification in the time comparison and compare to
  ordinary search with sufficient additional budget to cover both
  CPU and elapsed time. Require at least one point on tune and a
  positive 95% interval on excluded groups to merit a frozen dev test.
  No locked test.

Pilot artifacts belong under `checkpoints/learning-value-20261221/`
in the main checkout.
