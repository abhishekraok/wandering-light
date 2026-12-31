# Should predictions over many requests recover the usage that taught them?

## Before balancing the forecast

A learner sees a stream of solutions. It
counts actions, then learns which questions
favour each action. With a fixed log frequency
as the intercept, adding even a centered
conditional score can make an action more
common on average. This changes the cost
of **every** use during search. Can we
keep the specialization while spending only
the probability mass justified by past calls?

Use [matrix scaling](https://arxiv.org/abs/1609.06349)
on predictions for the learner's own practice.
An [earlier application](learning-to-replay-search-decisions.md#before-hiding-a-family-of-policies)
balanced competing answers to the same
question across policies. Here adjust a
single policy across questions before any
new search. It uses no second teacher or
additional features at inference.

* Use the same learned functions, price
  weights and stopping rule as the 100k
  verified practice fits on the training
  complements. Reconstruct them. For each
  compressed solution i, let m_i be the
  number of predicted actions, excluding
  input reads. Normalize these weights to
  sum to one. Let p be the learner's stored
  add-one frequency distribution. Compute
  q by averaging the conditional predictions
  with weights m. Add log(p/q) to the
  action intercepts and repeat to agreement.
  Check the marginals and invariance with
  constant predictions. Keep total probability
  one on each request. This preserves the odds
  ratio between any two actions across any
  two requests.
* Compare to no change, one update, half the
  final adjustment, going the opposite way
  and a permutation of the final adjustments
  within argument signatures and support
  bands (zero, one, 2–3, 4–7, and so on,
  seed 0). Also match the mean entropy of
  the primary method by globally scaling
  the original logits. Hold the learned
  functions fixed. No new deployment data
  during fitting.
* Measure the distance between p and q in
  total variation. Score the same independent
  verified first solutions from excluded
  sources, compressed with the corresponding
  training vocabulary. Pool log loss per
  action. Compare programs by source,
  reporting relative loss and change in
  geometric action probability. Check ordinary
  scores and rounded prices separately.
  Expect a reduction in loss of 0.25% or
  more and a gain in most folds. A reversal
  favours leaving the existing intercepts.
* If the discrepancy exceeds 2% on average,
  test actual search at 10k and 175k even
  if the prediction diagnostic fails.
  Prediction and search have disagreed
  [before](traced-pairing-evidence.md#predicting-the-actions-better-did-not-improve-search).
  Require a gain of 0.5 points at one limit
  with no loss at the other, no increase in
  wrong answers above 0.2 points and no
  increase in executions above 2%, or a
  5% execution saving at both with no lost
  accuracy. Check any winner against entropy
  and permutation controls and on fixed
  training tune requests under multiple fits.
  New training and timing are unpaid until
  explicitly compared. No dev or test.
  Prefix `d28wk`, 2026-12-30 Pacific.
