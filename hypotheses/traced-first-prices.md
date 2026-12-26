# Can the machine teach a conditional policy before it sees a request?

## Before testing direct prediction from effects, 2026-12-26 Pacific

**Treat each operation as a demonstration.** Use the
same representation for the change it makes and for
the change a future user wants. A solver can then favor
operations with *similar effects*, even before it has
found a solution or learned which operations are common.
The question is how much of an everyday computation a
single operation can predict. Does this also help when
an answer needs several different operations?

[Learning from the machine](traced-learning-prices-without-requests.md)
set static prices that transferred poorly from synthetic
goals. [Pooling across actions](traced-sharing-across-actions.md)
uses real past solutions to learn a map between effects
and requested changes. Try doing without that map, using
the idea of [a prototype for each class](https://arxiv.org/abs/1703.05175).
No training of the encoder.

* Probe every lifted base operation using the existing
  common operand panels from the machine, seeds 0 and 1.
  Keep only successful examples and take their joint
  input-output summary. Use the [anonymous relations](traced-relational-transfer.md)
  as primary. Also try the standard summaries. Give no
  bonus for constants or operations with no usable
  demonstration. Keep the given read price.
* Center and standardize each coordinate on demonstrated
  actions with standard deviation floor 0.25. Divide
  each action vector by its length. Divide a request by
  the root mean squared length across demonstrated actions.
  Score a candidate by the dot product times 4. Check
  2 and 8 too. Add to uniform log scores, convert to
  prices as usual. This is one fixed matrix multiply.
  Compare to replacing vectors by signature means and
  shuffling within signature. The controls see the same
  argument types and result kinds.
* Predict operations in the verified 50k forward stream
  paths from [the sharing study](traced-sharing-across-actions.md#forecasting-rare-operations-2026-12-25-pacific).
  Use every batch, expand learned actions, ignore reads.
  Consider each presentation order and the longer tasks
  separately. Compare average log loss, recall at ten
  and within-signature ranking with ties split evenly.
  The paths are a diagnostic. They are never supplied
  to the model. Predict at least 3% less log loss than
  uniform pricing, better than shuffling, and a positive
  change on 4+ for one of the fixed strengths. Require
  this on both seeds for live search.
* For qualifying encoders run the full strength grid on
  tune, plus matched signature and shuffle controls.
  Use the learned one-operation inverses with 10% joins,
  equal initial prices, caching, lift and lazy completion.
  Compare to equal and hand-set prices at 10k and 50k.
  Include all preparation, inference, search and grading
  at deployment. Compare to ordinary learning with a
  short practice stream. Prefer anonymous, then strength 4,
  2, 8. Look for at least one point over uniform with 4+
  improving at one budget and at most half a point lost
  at the other. Require higher accuracy than both signature
  controls to attribute a gain to the specific action.
* If alignment carries information, check the identical
  rule on [typed chains](learning-to-undo-search.md), using
  only the relation coordinates on the same first-batch
  operand panel as in the action-sharing comparison.
  Keep the batch out of the measurement. Check whether
  a live prototype still helps once search teaches
  the solver. Shrink the score by 16 / (16 + occurrences)
  for each operation and add it to the ordinary estimates.
  Compare with the original learner and sharing on the
  ungraded forward stream, freezing each policy until its
  whole next batch is complete. Include simple fixed
  pricing. Require a positive source-paired lower 95%
  bound overall and higher 4+ at covered costs before
  considering dev. Use 25%, 50%, 100% more attempts then
  double until both CPU and elapsed of the dearer job
  are covered. No training on tune or dev, no locked test.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout.

## Similarity predicts useful operations on both machines

![Forecasts before seeing solved requests](../reports/learning-value-20261221/first-prices.png)

**Both stack encoders pass the prediction screen.** With
score multiplier 4 the size and equality summary reduced
log loss by 10.53% and 11.34% on two sets of probes.
The standard summary gave 9.63% and 9.43%. For longer
problems the anonymous version reduced loss by 7.12%
and 8.06%. Its top ten operations cover 32.60% of
observed steps versus 21.32% from signature averages
and 4.90% at random. Using twice the strength gives
the same ranking but raises loss by 0.20% on average
relative to uniform.

[An earlier direct prior](traced-sharing-across-actions.md#treating-an-action-as-a-request-fails)
hurt when added to a policy fitted on solutions. It
multiplied action features by the inverse regularized
covariance of past requests. Here we normalize direction
and use the same features on both sides. There is no
covariance estimate from real requests. Constants and
empty demonstrations get zero bonus in every control.
That can shift the within-type rank of a signature
model slightly away from 50%. Ties get fractional credit
at both ranking cutoffs. These are forecasts of previously
verified operations, which depend on how search collected
the paths. No solve claim.

On the typed chains the anonymous summary ranked the
observed action above a random alternative with matching
types 62.96% and 63.48% of the time. With multiplier 2,
loss fell by 4.92% and 4.51%. The effect on 4+ goes from
+0.05% reduction on the original goals to −0.43% on
the changed goals. With multiplier 4 the losses **rise**
by 2.62% and 3.98% overall. The ranking transfers more
reliably than the size of the score adjustment. The
first 12.5% of typed starts supplied probe inputs, with
no access to their goals or solutions for prediction.
Those requests are excluded from these scores.

See `launch/{prototype.py,protoscore.py,typedproto.py}`,
`prx-score.json` and `prx-typed.json`.

### Before mixing the first predictor with learned prices

Run both encoders on tune as registered. Use both panel
seeds and order zero's short ungraded forward practice
as a reference, rebuilt on displayed pairs alone.

For the ungraded forward stream itself, use order zero
and operand seed zero with the same doubling schedule,
50k cap and library as the [sharing study](traced-sharing-across-actions.md#before-buying-more-attempts-for-the-independent-learner).
Use the same encoder for learning and action demonstrations,
with the original learner as a control per encoder. Compare
the primary multiplier 4, the weaker 2, the signature and
shuffle controls at 4, and using 4 only until the first
update. Keep the new functions' original estimates.
Adding the two linear scores produces one matrix, so
no extra request encoding is needed. Also compare to
the fixed price rules and the earlier learner with
sharing. Test on first submissions before updates and
recheck the saved estimates. Predict the strongest
effect before the first update, followed by a smaller
gain on subsequent requests.

Continue a rule across orders if overall accuracy improves
by at least one point with better 4+, or if both clocks
save at least 10% with no accuracy loss. Confirm any
success from specific effects against the matched mean
and shuffle. Include direct timing costs of acquiring the
prototypes and updating. Use the registered cost ladder
and inferential criteria. No updates outside mining.
