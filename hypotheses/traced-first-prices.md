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

## Can experience on one machine improve the first policy on another?

### Before transferring learned weights, 2026-12-26 Pacific

[Sharing an estimator](search-learning-across-machines.md)
gave both machines the same **rule** for learning from
their own work. Now transfer what one of them **learned**.
If two lists have the same size, for example, how useful is
it to prefer an operation that usually preserves size?
The two languages share no action identifiers in the model.
They do share a [description of relations between examples](../experiments/relational_features.py)
and some operations mean similar things. This extends
[learning for unseen actions](https://proceedings.mlr.press/v119/jain20b.html)
to swapping both the language and its search algorithm.

* Learn on verified typed-list chains, test on stack
  operations. Reverse the roles and include both sets of
  typed goals. Use the demonstration panels, mining paths,
  typed discovery sets and anonymous encoder of the
  [forecast comparison](#similarity-predicts-useful-operations-on-both-machines).
  Use order zero for the source, the original typed goals
  and stack panel seed zero. Repeat with orders one and
  two. Test all orders, using both stack panels. No prices
  or solutions from the target learner enter the transfer
  weights. Its solutions only score predictions. Keep the
  typed probe prefix excluded as before.
* The direct score is a dot product of a normalized
  request and an operation's demonstrated effects. For
  each step of a solution on the source machine, subtract
  the mean effect of alternatives with the same signature.
  Take its elementwise product with the request. Scale
  these rows by the square root of the feature dimension.
  Predict a margin of one with ridge regression, penalty
  16 and no intercept. Skip absent demonstrations and
  signatures without an alternative. Use the positive
  part of the coefficients to weight the dot product on
  the other machine. Normalize the resulting effect vectors
  to unit root mean square norm over demonstrated operations.
  Only the feature weights cross machines.
* Compare to unweighted similarity, training with effects
  shuffled among actions of the same signature, permuting
  the learned coordinates and shuffling target effects.
  Also try keeping negative coefficients and using the
  positive mean margin vector without fitting. Use a score
  multiplier of two and also show four. Check the original
  dot-product results first.
* Primary readout is the probability of beating a random
  other action with the same signature on the stack, with
  half credit for ties. Predict a gain of at least a point
  over the unweighted score. Require a point over both that
  and source shuffle or a 1% reduction in prediction loss
  over both with better rank to try live deployment. Show
  4+ separately and paired uncertainty by stack source.
  Apply this screen to each transfer direction. For any
  solver claim pay for acquiring the source experience
  or specify reuse, and compare to learning directly
  on the target at both CPU and elapsed budgets. No dev,
  locked test or fitting on tune.

Same evidence directory, prefix `crossprice`.

### Other-machine weights move ranking and calibration in opposite directions

**The primary comparison misses.** On the stack, learning
which relations to favor from typed-list solutions improves
the chance of beating a same-signature alternative from
66.03% to 66.53%, +0.50 points [−0.05, 1.05]. On 4+
it moves from 64.25% to 65.03%. The other source orders
give 66.51% and 66.61% overall. Compared with shuffling
actions during training it gains 6.61 points [5.87, 7.35]
in the primary order, but that control itself ranges from
59.92% to 64.64% across orders. The cost is **2.94% higher**
prediction loss at multiplier two.

In reverse, stack experience reduces typed prediction
loss by 1.14% on original goals and 1.00% on changed goals.
Within-type ranking drops from 62.96% to 62.24% and from
63.48% to 62.11%. All source orders have the same signs.
Keeping negative weights on the stack can give a point
of ranking gain in a secondary order, with worse loss.
Permuting learned coordinates even beats the transferred
model on changed typed goals. No primary comparison
qualifies for live search.

The unweighted forecasts reproduced. The interval resamples
stack source programs, keeping all their steps, panels
and target orders together. See `launch/crossprice.py`,
`crossprice.json`, `prx-score.json` and `prx-typed.json`.

### Before changing the alignment

The teaching signal compares actions **within** a signature
but scaling coordinates also moves the average score of
entire signatures. Try to preserve the geometry of the
demonstrations, following [orthogonal alignment](https://aclanthology.org/D16-1250/).
Keep all data, controls, directions and thresholds above.

* Learn a rotation or reflection of action effects toward
  the normalized requests they helped solve. Compute the
  average outer product of the request with the demonstrated
  action minus the mean of its alternatives, as above. Add
  the identity scaled by the root mean square singular
  value to anchor weak directions. For the decomposition
  U S Vᵀ take U Vᵀ. No intercept. The anchor keeps the
  map close to the original representation on poorly
  observed dimensions.
* For a new machine, **move only deviations from each
  signature's mean effect**. This preserves the centroid
  and all pairwise distances within each signature. Compare
  to moving the entire vector, ten times and a tenth of
  the anchor, and to the earlier positive weights applied
  only to those deviations. Check shuffled source and target,
  and permuted coordinates. Predict a smaller cost in
  prediction loss and a point of ranking gain on the stack.
  Keep the original multiplier and the same threshold for
  continuing. If the primary transfer misses again, stop
  before live testing.

### Preserving distances does not solve transfer

The rotation preserved every within-signature distance and
centroid to numerical tolerance, but reduced stack ranking
to 64.10%, a loss of 1.93 points [1.39, 2.46]. The loss
at 4+ is 4.16 points. Typed rankings fall to 59.75%
and 61.79%. The stronger anchor almost recovers direct
comparison on all three. Keeping the type means with the
original positive weights does better on the stack (66.62%,
loss down 0.21%) but also misses. Other source orders agree
on the direction of the primary change. See
`launch/crossorth.py` and `crossorth.json`. Stop the
cross-language policy before live search.

### Is the transfer rule useful within a machine?

A bad result on another machine leaves open whether the
predictor learns anything useful at home. Use the same
histories to predict operations in the **last batch**
from earlier batches. Check the stack by source group
and typed lists by request. No last-batch solutions for
learning. The target actions are chosen by the historical
solver, which was itself learning from the prefix.

* Compare direct similarity, positive coefficients, the
  anchored rotation, and positive coefficients applied
  only to deviations from the signature mean. Keep every
  coefficient and penalty choice fixed. Fit locally,
  shuffled within the local signatures, or on the same
  prefix of the other language in the matching order.
  For typed goals continue to omit the first 12.5% probe
  batch. For the changed goals use their own prefix
  for local training. For the stack use the original
  typed goals for transfer. Use stack panel seed zero
  and the primary multiplier two.
* Average orders zero through two. Include a separate
  reading for actions absent from the prefix solutions.
  Explain it as absence in the observed labels, since
  the search engine could call them earlier. Predict the
  local rotation beats remote by two points and direct
  by one in same-signature ranking, yet loses its
  advantage on unseen actions. Check loss and 4+
  separately. This is a diagnostic of the transfer
  failure. No live solver selection from this score.

### The rule travels better than the weights

![Comparing action choices on later requests](../reports/learning-value-20261221/cross-language.png)

**Use experience from the target machine.** On the last
batch, learning the alignment locally improves on direct
comparison by 7.22 points [6.33, 8.16] on the stack, 2.30
[1.31, 3.29] on typed lists and 1.84 [0.64, 3.05] on changed
typed goals. Relative to transferring the other machine's
alignment, the gains are 9.19, 5.33 and 3.17 points.
Prediction loss falls by 2.65%, 1.23% and 1.29% vs direct.
No names or typed one-hot features enter the alignment.

| Which operation wins against a random alternative of the same type? | Direct | Other machine | Local | Local shuffled | Local, 4+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stack | 65.42% | 63.45% | 72.64% | 51.68% | 71.69% |
| Typed lists | 63.30% | 60.27% | 65.60% | 57.32% | 66.24% |
| Changed goals | 63.40% | 62.06% | 65.24% | 59.19% | 65.92% |

This is evidence about predicting solver choices after
learning on a new machine. It leaves open whether modeling
operation effects helps beyond just learning the local
action frequencies. Only 0.84%, 0.85% and 0.65% of ranked
labels use an action absent from earlier solutions. There
the local rotation loses to direct comparison in all three
cases. A control with positive coefficients instead of a
rotation reaches 68.67%, 65.74% and 66.31% overall. No
solve claim.

Averages weight orders equally. Intervals resample programs
on the stack and requests on typed lists, with all occurrences
together. These condition on the training histories.
The first readout stopped at a missing normalization function
before scoring. Restored it from the original code and reran.
See `launch/crossearly.py`, `crossearly-run.log`,
`crossearly-second.log` and `crossearly.json`.

## Recognizing a useful new function before it has a price

### Before testing a changing vocabulary, 2026-12-26 Pacific

Natural first appearances are rare by the end of a
stream. Creating new functions gives the learner an
entire batch of new actions at once. Can the comparison
it learned for old actions predict when to use these?
Compare with going through the archive and rewriting
old solutions in the new language. This is an opportunity
to measure how well the learned procedure works on
**new actions** without having it select its own answers.

* Work on the [single practice pass](traced-counterexample-teacher.md#one-pass-and-a-larger-deployment-on-excluded-sources).
  The initial solver has no learned definitions or prices.
  Keep the same complementary training groups and the
  functions they actually induced. Fit the anchored map
  above on **base actions alone**, from the verified
  original programs before rewriting anything. Obtain
  demonstrations for each new definition, using the
  same operands and the base vocabulary's normalization.
  Center deviations within signature among the new actions.
* On the held-out groups take the original 100k solver's
  verified programs from the other practice archives.
  Check that copies agree. These are targets for prediction.
  Encode each as compactly as the original compression
  algorithm permits under the learned vocabulary for
  its fold. Match the published compressor on its actual
  training inputs. Predict the new calls in the resulting
  paths. No definition or alignment is learned from the
  held-out paths. Measure use on 4+ steps and outside
  [complete program replay](traced-counterexample-teacher.md#the-entire-net-gain-is-outside-whole-program-replay).
* Compare the prior score to direct anonymous similarity,
  positive weights within signature, the same rotation
  trained on shuffled demonstrations, and permuting the
  new effects. Also check how much it helps to learn
  marginal rates and conditional prices by fitting on
  rewritten solutions as the original policy does. Report
  the probability of beating another new action with
  the same signature, loss over the new actions and
  inclusion in the top ten. Use multiplier two, also
  four, operand seeds zero and one, intervals by source.
  Check how much of the measured support is identical
  to a base demonstration. As a separate diagnostic use
  new calls in the same student's 400k deployments, whose
  choices already depend on its prices.
* Predict local alignment beats direct comparison by two
  points among new calls, with no gain from permuting the
  new effects. Test deployment only for a two-point gain
  over direct and shuffled comparisons with lower loss,
  or a 2% lower loss than the refitted policy with a higher
  rank. Report the cost of acquiring demonstrations before
  any deployment claim. No tune fitting or evaluation data.

Evidence in the same directory under `newcalls`.

### New functions benefit most from recoding the old solutions

![Predicting a call in an independently found solution](../reports/learning-value-20261221/new-calls.png)

**The alignment clears the forecast threshold, far behind
using the archive.** New calls beat a random new action
of the same signature 60.27% of the time with alignment,
57.87% by direct comparison and 55.13% after shuffling
the base demonstrations. The paired changes are +2.41
points [0.27, 4.51] and +5.15 [2.14, 8.07]. Prediction
loss drops 0.65% and 1.77% respectively. The panels give
different estimates of the first effect (+3.70 and +1.12
points). Learned prices on rewritten solutions reach
83.70%. Even their frequency prior alone reaches 66.84%,
though top-ten recall is lower. The refitted policy also
uses a richer representation of the request.

Rewriting alone introduces new calls on 24.26% of all
requests, 19.10% on 4+ and 22.31% outside replay. Across
both panels, 99.64% of target calls have a demonstration
and 32.85% have an anonymous demonstration vector identical
to a base operation's. When asked to predict actual new
calls in the learner's own 400k deployment, alignment gains
just 0.84 points [−0.83, 2.44] on direct comparison. There
the refitted prices already helped decide what program
would be returned.

Verified agreement between duplicate initial searches,
the relevant audits and training memberships. The frozen
rewriter matches actual training recodings and their
marginal prices. Intervals resample sources on calls with
within-signature comparisons in both operand panels.
See `launch/newcalls.py`, `newcalls-run.log` and
`newcalls.json`.

### Before using a new function without a history of its callers

A bounded learner can store a frequency and the mean
request features for **every candidate** function, including
those it will never use. Try retaining just the frequency
and reconstructing context from behavior on demand. Learn
the rotation from the same moments the base estimator
keeps. Check that this reproduces the fit on individual
action occurrences. Fold the adjustment into the model so
it costs no extra calls during search.

* Use the 100k training pass and the [bounded dictionary](traced-stream-statistics.md),
  capacity 1536 with at most 96 active definitions. Use
  the anonymous encoder. Match the base moments, counts,
  selected definitions and priors. For new actions compare
  counts alone, direct effects, the rotation estimated on
  the original vocabulary, shuffled base demonstrations
  and the existing estimate using a separate request sum
  per candidate. Also try combining that estimate with the
  rotated score, scaling the added term by the ordinary
  shrinkage mass of 16 divided by support plus 16. Check
  score multipliers two and four. Include the original
  recoded fit and a no-library control. Use panel zero
  first. Report numerical state separately from transient
  work and the deployed weights.
* Try 10k and 50k on tune with the same 10% handwritten
  joins, lifted actions, delay and call cache. Predict the
  rotation retains more of the ordinary bounded learner's
  solve rate than counts do. Repeat any simple counts or
  transfer rule within half a point of the bounded reference
  at both caps with at least 50% less retained numerical
  state, or a rule gaining one point overall with higher
  4+ and no loss over half a point at the other budget.
  Check a fresh panel and excluded groups where appropriate.
* Compare measured training and deployment costs, charging
  for learning as well as demonstrating actions. Before
  claiming a gain reinvest any difference in the cheaper
  side at 25%, 50%, 100% or more by doubling, using both
  CPU and elapsed time. Require a positive lower paired
  95% bound by source and improved 4+ for a solve claim,
  and beating shuffled and count-only controls for a
  claim about learning a map. No dev or locked test.
  Same evidence directory, prefix `nd`.

## Similarity misleads the search

![Search with prices set from demonstration similarity](../reports/learning-value-20261221/similarity-search.png)

**Reject this as a standalone policy.** On tune, with
the same learned backward steps, at 50k the anonymous
similarity rule with multiplier 4 gets 60.14% and 56.70%
on the separate panels. The mean is 58.42% against 62.54%
with equal prices. The standard summary gets 58.59%.
All strengths of both encoders lose overall at both limits.
At the main setting the anonymous rule beats shuffling
by 1.55 points on average at 50k and trails the signature
means by 1.37.

The largest difference is **wrong answers**. At 50k the
anonymous rule misses 15.64% vs 15.81% and submits wrong
programs on 25.95% vs 21.65%. Search CPU alone rises 27.39%.
At 10k it misses 25.77% vs 27.15% and gives wrong answers
on 20.45% vs 16.15%. Improving predictions of the operations
used in successful paths did not suffice to reach better
solutions. These results cannot tell us whether the
predictions will help once the learner observes demand.

The [short ungraded practice](traced-practice-horizon.md)
reference learns both prices and functions. It reaches
71.82% at 50k but adds 139.69% CPU and 111.86% elapsed
relative to equal prices when charged to one tune pass.
No fixed-cost claim from that comparison. That fit matched
the earlier one and all returned programs passed the
shown pairs. Independent grades agreed throughout. See
`launch/{prototype.py,prproof.py,first-prices-prm.sh}`,
`prm{0,1}t{10,50}-proof.json`, `audit-prm*t*.json` and
`first-prices-prm.log`.

### Can a function inherit when to run from the operations it calls?

Try a simpler alternative to demonstrating new operations.
Keep only a count per candidate. For each definition that
enters the vocabulary, average the conditional prediction
weights of its constituent actions. Keep its own smoothed
log frequency as the intercept. A single pass over the
short definition at build time suffices. This borrows the
idea of [representing new words through their pieces](https://aclanthology.org/Q17-1010/).
An [earlier retrieval test](traced-retrieving-rare-functions.md)
used constituent scores to admit rare functions to a
per-request menu. Here membership stays fixed and the
question is how much learning state we can discard.

* Fit the same bounded learner on the single 100k verified
  harvest per training fold. Recode the independent first
  solutions from its excluded sources using those definitions.
  Use the existing anonymous feature map. Compare counts,
  inheritance, a shuffle of inherited vectors among comparable
  calls, learning a context for each candidate, and adding
  the inherited estimate to that context at weight 16
  divided by support plus 16. Include summing instead of
  averaging. Identify comparable calls by the same argument
  types and observed result kind as above. Use panel zero
  for evaluation and shuffling only.
* Predict at least two points higher within-signature rank
  with the mean over counts, at least a 1% loss reduction,
  and a positive paired lower 95% bound over the shuffle.
  Use a source bootstrap and check 4+ separately. No fitting
  on the excluded requests. Save the memory figures and
  check the fitted scores against explicit sums.
* If the mean passes, include its controls and the mixture
  in the bounded search comparison above with the same
  solve, cost and memory criteria. Use one run for
  deterministic rules without demonstrations. This tests
  a new predictor on known training partitions. No dev
  or locked test. Evidence prefix `parts`.

## Inheriting context gets close to learning it from examples

![Predicting the next use of a new definition](../reports/learning-value-20261221/inherited-prices.png)

**Average the conditional weights of the operations in the
definition.** Repeated operations contribute repeatedly.
Use a separate smoothed log frequency for the definition
itself. The actual new call beats a same-signature peer
74.20% of the time, up 7.85 points [5.67, 10.06] from
counts and 11.63 [8.99, 14.27] from shuffling. At 4+
the gain over counts is 7.21 points [3.11, 11.24]. Log
loss falls 15.28% overall. All prediction criteria pass.

The ordinary bounded learner retains a separate sum of
request features for every candidate definition. It gets
76.17%, 1.96 points higher [−0.09, 4.03]. Combining both
estimates gives 76.67% and the best top-ten recall here,
59.78%. The simpler inherited rule saves 75.19% to 75.52%
of retained numerical state across folds. This excludes
the pattern identities shared by both rules, transient
fitting memory and deployed weights.

Freezing these libraries and rewriting independent verified
solutions introduces a call on 24.35% of all requests.
The prediction score conditions on those calls. The
dictionary differs from the archive rewriter above. Checked
equivalent scores from explicitly evaluating every part
on the request. See `launch/{parts.py,ndfit.py,newcalls.py}`,
`parts-run.log` and `parts-forecast.json`. Live search
with the same rules remains to be checked.

### Before transferring inheritance to sequential composition

Can the rule predict a new action in another language
without operational demonstrations or a search archive?
Use the existing [typed list first attempts](learning-to-undo-search.md#replaying-at-the-meeting-point)
on both discovery goal streams, all orders. Keep the
same relation features and types as in [typed forecasts](traced-sharing-across-actions.md#transferring-the-method-to-a-different-machine).
Reproduce each pricing update from the earlier batches.

* Track consecutive sequences of length two through four.
  Give one vote per solution containing the sequence. Use
  the same bounded table and dictionary sizes as on the
  stack. Save one action per internal edge per occurrence
  and charge the length to define it. Select on positive
  net savings. Before updating on the next batch, rewrite
  those paths for minimum call count with the vocabulary
  from the preceding batches. Prefer one primitive step on
  ties, then shorter definitions. Keep the original paths
  for the actual price updates.
* Predict the new calls, keeping the same parent operation
  estimator, frequency smoothing, averaging and comparison
  arms as on the stack. Match competitors on first input
  and last output type. Require at least two points higher
  within-type rank and 1% lower loss over counts, and rank
  above the matched shuffle on *both* streams for transfer.
  Pool calls over orders within each stream. Give a paired
  interval by request, treating the preceding fits as fixed,
  and show how often the new library applies. Check the
  last update separately.
* No feedback from the held-out split. No typed search
  claim from rewriting. If this works, consider whether
  actually adding the calls, paying for every constituent
  operation, merits a live test. Files prefixed `typedparts`.

## The inheritance rule transfers to typed lists

![New action forecast across languages](../reports/learning-value-20261221/typed-inheritance.png)

**The same averaging rule works in both goal streams.**
For a new call, the chance of outranking another of the
same input and output types rises from 59.89% to 66.44%
and from 60.50% to 65.58%. Improvements over counts
are +6.55 points [4.73, 8.42] and +5.07 [3.31, 6.82].
Against shuffling the respective changes are +8.82
[6.46, 11.23] and +8.77 [6.47, 11.09]. Log loss falls
19.49% and 16.80% from counts. The final update alone
gives +7.19 and +5.39 points in rank. A separate request
sum for each candidate gives 64.72% and 64.30%. Its
difference from inheritance is uncertain.

On average over orders, one of these sequences appears in
29.95% and 30.71% of the upcoming verified paths, covering
15.91% and 16.01% of all upcoming requests. The calls have
a same-type competitor 87.91% and 93.85% of the time.
Retaining counts saves at least 78.08% of numerical state
at the last update. A shuffle still predicts the general
kind of call. It reaches 61.02% and 53.96% top-ten recall
vs 64.44% and 60.05% from correct inheritance.

Every prior model, update order and path digest matched.
Intervals resample request IDs with all their occurrences
and orders together, conditional on earlier price estimates.
See `launch/typedparts.py`, `typedparts-run.log` and `typedparts.json`.

### Before actually executing inherited functions

Try making these sequences into additional forward edges
in the same typed discovery streams. Keep search bounded
by primitive calls. A failed intermediate call is charged.
A partial sequence cannot enter the chart. Compute the type
lower bound including the new edges, leaving the backward
proposals and validation in the original language. Learn
from the expanded primitive path. Answers affect only the
next batch. Require the unchanged solver to reproduce the
old paths, costs in calls and estimates. Replay new paths
on real inputs, including their checks in both clocks.

Use 1,024 calls per search on both goal streams. On
order zero compare ordinary prices, counts alone, a mean
of part weights, a sum, shuffled inheritance, separate
estimates and the combination. Measure first attempts,
late attempts and use of the new calls. Expect at least
one point from inheritance over ordinary prices and a
smaller gain over counts alone. Repeat across orders
if the gain over ordinary prices averages a point with
neither stream losing half a point, or if the estimate
matches the separate learner to half a point with at
least half its retained numerical state saved *and*
the separate learner improves by one point on average.
Check the same solve screen for the combination.

For a solve claim, compare with fresh prices without
extra edges and give the cheaper search 25%, 50%, 100%
more calls then double until both median total CPU and
elapsed are covered. Require a positive lower paired
95% bound by request on each stream. Attribute a gain
to inheritance only if it also beats matching controls.
Use discovery only. Evidence prefix `tg`.

## Price inheritance passes the memory screen on tune

![Comparing live search with the same library](../reports/learning-value-20261221/smaller-learner.png)

**Keep the prices of the parts.** A new function inherits
the sum or the mean of their conditional weights. In both
cases the learner discards 80.06% of its numerical training
state. Summing gives the same 69.07% and 72.16% as
retaining request sums for all candidates. Averaging loses
0.34 points at 10k and ties at 50k. Retaining just
frequencies loses 2.06 and 0.69 points. The interval for
the mean at 50k is [−1.74, 1.65]. A tie on tune leaves
room for a meaningful loss.

Keeping the separate context estimate and adding the mean
in proportion to its shrinkage also qualifies for further
testing, with no storage benefit. This gives +0.69 points
at 10k, +1.03 [0.00, 2.27] at 50k and +0.88 on longer
programs at 50k. Neither using the demonstrations directly
nor rotating them beats counts at both limits. No panel
replication for those rules. The mean and sum need no
demonstrations.

These are comparisons of bounded learners. With no new
functions, scores were 65.29% and 70.79%. The archive
rewriter trained with the standard representation reached
71.82% and 74.57%. It cost 27.75% more total elapsed at
50k, with several differences besides memory. The repeated
context and count controls match on programs and attempts.
Every grade replayed. See `nd-parity.json`,
`launch/{ndfit.py,parts.py,ndproof.py}`, `nd{10,50}-proof.json`,
`parts{10,50}-proof.json` and `audit-{nd,parts}*.json`.

### Before testing the smaller learner on excluded sources

Repeat at 10k and 50k with the same excluded groups,
fresh fitting per fold and the existing 100k harvest.
Keep the mean as the primary inheritance comparison.
Compare it with summing, the combined predictor, the
original context sums, counts alone, shuffle and no
functions. Measure the gap to the original at both limits,
include 4+, and compare the sum of retained numerical
state separately from deployed weights. Expect the mean
within half a point at both caps and more than half the
state saved. A practical memory gain needs that result
and no slowdown over 5% on either full clock. Require
the same for summing. Report uncertainty about the
accuracy margin. Retain the stricter solve and cost
tests above to claim a gain in solve rate. Prefix `ndf`.

## Can the learner discover and price functions as it works?

A fixed harvest teaches a useful price to a new definition.
In the actual [evolving learner](streaming-function-discovery.md)
a bad price could change which actions it observes next.
Test the same simple predictor in this loop. Check whether
the numerical saving has a counterpart in stored learner
state once all candidate identities are included.

* Use the [ungraded online comparison](traced-learning-without-requests.md#online-comparisons-including-discovery-2026-12-25-pacific).
  First attempts on mining requests at 50k. Learn the
  original backward steps and keep the same 10% budget
  for them. Begin at equal prices. Update after each
  doubling batch, expanding the submitted calls back to
  primitive steps. As in the earlier measurements an
  external evaluator grades the first answer. The learner
  does not see the grades.
* Begin on order zero. Compare separate context sums,
  counts, the mean, the sum, the combination, and no
  new functions. Use both the standard and the anonymous
  encoders. Verify the standard references against the
  earlier trajectories. Check each update from logged
  paths. Report retained numerical arrays plus a separate
  estimate from serializing the action moments and the
  candidate dictionary including definitions. Exclude
  the fitted model common to both, the fixed vocabulary,
  instrumentation and digests used only for replay.
  Include a peak process measurement for context if
  comparable. Do not call the numerical estimate a
  reduction in total RAM.
* Predict the mean preserves overall first answers within
  half a point on both encoders while saving at least half
  of numerical state. Require no more than 5% extra on
  either full clock. Take a qualifying memory rule per
  encoder across orders, preferring the mean then the sum.
  Also continue a pricing rule that adds a point overall
  with better 4+ or saves 10% on both clocks without losing
  accuracy. Test the simpler frequency option too if it
  qualifies. Confirm with all orders, the previous source
  intervals and the same cost ladder for a solve claim.
  A stronger claim of matching accuracy needs the paired
  lower bound above −0.5 points.
* Only after confirming a memory or solve gain on first
  answers, compare frozen snapshots on tuning groups.
  Nothing learns on tune or dev. Keep the locked test
  closed. Evidence prefix `pg`.

## Replacing the context sums loses accuracy at 50k

![Paired changes when functions inherit search weights](../reports/learning-value-20261221/inheritance-cost.png)

**Keep estimating a separate context for each candidate.**
On excluded training sources, either inheritance rule
saves 75.32% of retained numerical state across folds.
Neither keeps the loss within half a point at both limits.
Both cost within 1.14% of the full estimator on CPU and
elapsed time, including the common 100k verified practice,
fresh fit, search and grading. Their deployed weight arrays
are exactly as large. Numerical state excludes templates,
Python objects, transient work and any archive on disk.

| New actions and their prices | 10k | 4+ at 10k | 50k | 4+ at 50k |
|---|---:|---:|---:|---:|
| Separate context | 69.85% | 50.28% | 74.57% | 57.87% |
| Counts only | 68.73% | 48.88% | 73.45% | 56.88% |
| Mean of parts | 69.70% | 49.86% | 73.99% | 56.60% |
| Sum of parts | 70.04% | 51.40% | 74.04% | 57.58% |
| Shuffled mean | 68.83% | 49.16% | 73.36% | 56.60% |
| Separate plus mean | 70.09% | 51.54% | 74.67% | 58.85% |
| No new actions | 68.05% | 48.88% | 72.24% | 55.20% |

At 10k the paired change versus separate estimates is
−0.15 points [−0.59, 0.29] for the mean and +0.19
[−0.49, 0.89] for the sum. At 50k it is −0.58
[−0.96, −0.24] and −0.54 [−1.18, 0.10]. Mean inheritance
beats counts by +0.97 [0.44, 1.54] and +0.54 [0.05, 1.04].
Keeping the full table and adding the mean recovers only
+0.24 [−0.24, 0.73] and +0.10 [−0.34, 0.54] versus the
full reference. No solve gain established. These are
equal attempt comparisons. The cost ladders are in the
record, including a 62.5k separate estimate scoring
0.54 points higher than the 50k separate estimate.

Used the anonymous encoder, verified first paths from
the complementary folds and exactly the same definitions
across all arms with new functions. Checked original
predictions, formulas for the new weights, fold membership
and all grades. Evidence in `launch/{ndfold.py,ndfit.py,parts.py}`,
`ndff*`, `audit-ndff*.json`, `ndf{10,50}-read.json`,
`new-actions-folds-ndf.log` and
`launch/plot-inheritance-cost.py`.

## A new branch costs more than it buys on typed lists

![Cost of trying learned calls in two new streams](../reports/learning-value-20261221/typed-call-cost.png)

**The ranking gain does not transfer to solving.**
On first encounters, choosing the mean of component
weights to price new functions reduces 51.54% to 47.13%
on the first stream and 50.48% to 45.80% on the second.
These are −4.41 points [−5.43, −3.40] and −4.68
[−5.74, −3.67], resampling requests with the order
and learner fixed. The change relative to shuffling
the mean is +0.05 [−0.21, 0.32] and −0.21 [−0.53, 0.05].
Estimating each context from scratch still loses 4.15
and 3.72 points against the original operations. Nothing
qualifies for repeats.

* The actual mean rule spends 34.21% and 36.88% of
  primitive calls inside new functions. It completes
  99.34% and 97.96% of those invocations, but returns
  a successful path using a new call on just 6.49%
  and 7.55% of requests. Those paths could also be
  found by following ordinary operations. Function use
  does not establish incremental solves.
* By the last update the mean saves 78.20% and 76.92%
  of numerical state relative to the separate estimates.
  The losses persist on the final batch, 55.11% to
  48.19% and 51.70% to 44.68%. Relative to the primitive
  learner, CPU changes −1.39% and −9.71%, elapsed
  −0.74% and −9.57%. Single timings leave the
  matched-cost result open.
* Used the same initial prices, learned inverse menu and
  budget of 1,024 primitive calls. The original search
  matched the archived paths. Verified the updates and
  executed every returned solution after expanding the
  calls. Discovery only. See `launch/{typedgrow.py,typedgrow_test.py,tgreport.py,typed-live-tg.sh}`,
  `tg*r0b1024-*`, `tg-orders0.json` and
  `launch/plot-typed-call-cost.py`.

### Can we use a function without expanding the search frontier?

The [macro utility problem](https://ijcai.org/proceedings/2007/295)
arises when extra options crowd out useful work.
[Coles and Smith](https://www.cs.nott.ac.uk/~pszrq/PlanSIG/amandasmith.pdf)
give a simpler way to exploit repeated sequences.
Change which of the original actions gets tried first.
A familiar sequence can begin at any point and the solver
can leave it at any step. Compare this to the
[earlier local grammar on the stack](traced-expression-grammar.md).

* Keep the same typed streams, initial cycles and
  primitive costs. Count the same discovered sequences.
  Every proper nonempty prefix suggests the next step.
  At each visited state, use the longest suffix of the
  current path that is such a prefix. Consider each
  primitive at most once in that expansion, in its
  usual queue, with the usual type heuristic. Each
  execution still costs one call.
* Halve the predicted price of a suggested operation,
  rounding up, in forward scheduling and the accumulated
  path. Also try a small discount of two down to a
  minimum price of one, and breaking ties only. Use
  the same initial order as above and check stock,
  recording without a discount, and half off after
  permuting recommendations among operations with
  the same input and output types. Check all answers,
  budgets, suggestions and updates.
* Predict the half rule improves first answers by one
  point on average over primitive search. Repeat it
  or either smaller discount across orders if it gains
  that point, loses less than half a point on either
  stream and beats shuffling on both. Require the
  [same total cost and interval test](#before-actually-executing-inherited-functions)
  for a solve gain. Include a matched shuffle for a
  secondary rule before crediting the sequences. Only
  transfer a successful rule back to stack search.
  Discovery only. Evidence prefix `th`.

## A weak prior passes the first live screen

On the initial batch the standard encoder goes from
49.37% to 54.43% with either strength. The stronger
rule suggested by prediction fails on the whole stream.
The **weaker** one clears the solve threshold, at a
higher cost. The earlier [sharing learner](traced-sharing-across-actions.md#the-independent-learner-catches-up-with-longer-search)
does better in this order.

| Estimator, standard encoder | First answer | 4+ | After the first update | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| No demonstrations | 64.49% | 44.52% | 65.10% | — | — |
| Effect ×4 | 64.64% | 45.08% | 65.05% | +8.63% | +6.54% |
| Signature ×4 | 64.83% | 45.79% | 65.35% | +5.71% | +4.42% |
| Shuffled ×4 | 64.83% | 46.07% | 65.35% | +13.81% | +9.01% |
| Effect ×4 until first update | 65.42% | 46.35% | 65.86% | +0.87% | +2.28% |
| Effect ×2 | 65.56% | 46.63% | 66.01% | +11.92% | +10.34% |
| Hand prices | 59.62% | 36.52% | 59.78% | −31.12% | −15.78% |
| Equal prices | 51.49% | 32.58% | 51.57% | −3.75% | −3.60% |
| Earlier sharing, archived timing | 66.10% | 47.61% | 66.77% | −0.08% | +0.50% |

With the anonymous encoder the baseline is 63.81%.
Effect ×4 gives 64.05%, ×2 gives 64.25%, and using ×4
only for the first batch gives 63.71%. Stop there.
Everything here is one order at 50k. For each update
the prior on a primitive is attenuated by 16 divided
by 16 plus its frequency. Kept the new calls' estimates
unchanged. Replayed submitted paths, checked the fused
predictor against explicit score addition, verified the
saved weights and independently graded all answers. See
`launch/{proto_live.py,prlivecheck.py,direct-prior-prl.sh}`,
`prl0-*`, `prl0-proof.json`, `audit-prl0.json`.

### Before repeating effect ×2

Repeat the standard ×2 predictor including the original
order. Hold the demonstrations fixed at operand seed zero.
Rotate timing order and include the no-prior, matched
signature, within-signature shuffle and first-batch-only
controls. Give each of the first three controls its first
limit covering median CPU and elapsed across orders
at 50k, 62.5k, 75k, 100k, then double. Include the
earlier sharing results for comparison. Use the same
source bootstrap with all orders together. I expect a
smaller positive gain at 50k, lost once the baseline
gets more search. Use the [original solve criteria](#before-testing-direct-prediction-from-effects-2026-12-26-pacific)
and report the early and late contributions. Evidence
prefix `prc`.

## Can the learner wait before allocating memory?

The [per-candidate estimate](#replacing-the-context-sums-loses-accuracy-at-50k)
improved solves enough to keep it. But **when does a
candidate deserve its own weights?** Most candidates
do not become functions. Borrow the admission idea from
[S3-FIFO](https://www.cs.cmu.edu/~rvinayak/papers/s3-fifo-sosp-2023-fifo-queues-are-all-you-need-for-cache-eviction.pdf).
Keep the existing frequency table. Wait for evidence of
reuse before keeping the expensive part, a separate
sum of request features.

* Start accumulating on the second encounter since
  admission. Also test waiting for positive compression
  savings, exactly the existing eligibility criterion.
  No replay. Count all occurrences. For those missed,
  use the global mean in the regression so they have
  zero centered contribution. Try both rules with and
  without the [earlier prior](#can-a-function-inherit-when-to-run-from-the-operations-it-calls)
  on the conditional prediction from the mean of parts.
  Eviction resets both the count and the sum.
* Repeat the bounded learner comparison on the same
  excluded training groups, 10k and 50k. Verify the full
  reference against the previous runs. Keep the harvest,
  frequencies, selected functions and primitive weights
  identical. Measure numerical storage, serialized state
  including candidate identities and both clocks with
  training. Exclude any archive and distinguish live
  state from peak process memory.
* I expect the second encounter to keep the gap under
  half a point. To advance a rule require that at both
  caps, no more than a point lost on 4+, at least 50%
  of numerical and 25% of serialized state saved, and
  neither full clock higher by more than 5%. Prefer the
  simple second encounter rule, then waiting for savings,
  then adding inheritance in that order. Keep the same
  source intervals and require both lower bounds above
  −0.5 points for a stronger claim. Test a survivor
  in the ungraded online loop. This compares memory at
  the same attempt caps. Give any cheaper control the
  existing cost ladder before claiming a solve gain.
  Training only, prefix `ddf`.

## Suggestions alone lose fewer solves than extra branches

**Keep the original search on typed lists.** Half price
for a suggested continuation reduces 51.54% to 48.88%
and 50.48% to 47.87% on the two streams. The changes
are −2.66 points [−3.51, −1.81] and −2.61 [−3.51, −1.76]
on first encounters with the order fixed. CPU rises
11.81% and 12.45%, elapsed rises 8.34% and 12.07%.
The half-price rule also trails shuffled suggestions by
0.69 and 0.53 points. The smaller discount loses 1.54
points on each stream. Breaking ties alone gives the
original solve rates. No rule qualifies for repeats.

The disabled path recorded recommendations and preserved
every primitive path and call count. Checked updates,
prices, suggestions, debits, first-batch identity and
all returned solutions. One order, discovery only.
The [explicit functions](#a-new-branch-costs-more-than-it-buys-on-typed-lists)
cost more solves, but avoiding the extra branch did not
make guidance by old sequences useful.
See `launch/{typedhint.py,typedhint_test.py,threport.py}`,
`th*r0b1024-*`, `typed-hints-th.log`, `th-orders0.json`.

## Inheriting while the solver learns

On order zero at 50k, the **mean qualifies in both
encoders**. An external evaluator graded the first
submissions. Only shown examples and submitted paths
teach later batches. These are percentages on mining
requests, including those before the first update.

| New function pricing | Standard | 4+ | Anonymous | 4+ |
|---|---:|---:|---:|---:|
| Separate contexts | 71.41% | 56.18% | 71.26% | 53.93% |
| Mean | 71.55% | 55.90% | 71.21% | 54.35% |
| Sum | 71.31% | 55.62% | 70.53% | 53.65% |
| Count only | 70.58% | 54.78% | 71.16% | 53.37% |
| Separate plus mean | 71.65% | 56.60% | 71.12% | 55.06% |
| No new functions | 71.16% | 55.34% | 70.63% | 53.09% |

For the mean relative to separate contexts, source-paired
changes are +0.15 [−0.29, 0.59] and −0.05 [−0.49, 0.40].
The estimates use 60.52% and 59.19% less numerical state.
Including candidate identities and current definitions
in a serialization estimate reduces the savings to
58.02% and 55.38%. The deployed numerical model has the
same size. CPU changed −0.22% and +1.14%, elapsed
+0.16% and +0.33%. The simpler count-only rule passes
on the anonymous representation. Doing without functions
at all comes close with both. No evidence of a solve gain.

Reconstructed each estimate from submitted paths, matched
the reference paths and independently graded every answer.
See `launch/{pg.py,pgcheck.py,price-inheritance-pg.sh}`,
`pg0b50000-check.json` and `audit-pg0b50000.json`.
Across orders repeat the mean, separate contexts, counts
and no new functions for both encoders, holding the
underlying discovery and initial prices fixed. Use
medians of costs, ratios of summed bytes after training
and intervals resampling sources with every order
together. Check full learner state separately from
the arrays. Keep the registered thresholds.

## The prior helps before accounting for its cost

![Control rates and changes from pricing by demonstrations](../reports/learning-value-20261221/effect-prior.png)

**Keep independent learning.** Averaging presentation
orders, a weak prior adds 0.55 points [0.07, 1.04]
at 50k, with changes by order of +1.07, −0.39 and
+0.97 points. Median CPU rises 3.82% and elapsed 3.99%.
Ordinary learning at 62.5k covers both clocks and wins
65.40% to 65.04%. The prior's change is −0.36 points
[−0.84, 0.13] and −0.61 points at 4+. Signature alone
at its covering limit also wins, by 0.63 [0.21, 1.06].

The prior raises first-batch accuracy from 50.23% to
52.53%. After updating, it raises 65.01% to 65.50%.
Using the demonstrations only at the start yields 64.64%
overall. Keeping them in the estimator beats shuffling
their effects, but adds only 0.28 points [−0.15, 0.70]
over using the signature at 50k. The earlier sharing
learner reaches 65.51% using less time on both clocks.
No dev run.

Reran the original order too. Kept the seed fixed,
rotated within order, checked the streams, costs,
updates and first answers and independently regraded.
Intervals above pair by source across all orders. See
`launch/{proto_live.py,prcrun.py,prcverify.py,plot-effect-prior.py}`,
`direct-price-controls-prc.log`, `prc*b*-checked.json`,
`audit-prc*.json` and `prc-paid.json`.

### What does the frozen estimate retain?

A policy can match first answers by catching up late.
Test its last estimate once on tune. Keep the memory
and timing criteria above. Use whichever mean variants
pass across orders on mining, including their separate
contexts, count-only and no-function controls. Report
the training state and frozen weights separately. The
anonymous representation uses the same deployed policy
loader. Rotate learners across orders and caps at 10k
and 50k with the discovered backward rules. Charge for
discovery, practice, deployment and grading. Training
uses the already checked first submissions. Use the
source bootstrap including all orders together. Test
for preservation within half a point at each cap and
show the intervals. No solve claim or dev run on this
comparison. Evidence prefix `pgf`.

## Can proposed functions share evidence exactly?

Registered 2026-12-26 Pacific. A single successful
search can supply many candidate functions at once.
They start with **the same evidence about when to use
them**. Share one feature sum between all candidates
admitted on that observation. On further encounters
produce a new sum instead of modifying the old one.
A second variant also reuses each addition when the
old sum is shared and the observation is the same.
Maintain counts, votes and evictions separately.
This is a storage control for [deferring allocation](#can-the-learner-wait-before-allocating-memory).
It needs neither a price prior nor a threshold for
promoting candidates.

* Replay the ungraded growing learner on its logged
  training paths from the [inheritance comparison](#inheriting-while-the-solver-learns).
  Use every order, both encoders, with separate context
  estimates as the reference. Reconstruct the candidate
  updates and compare the full tables, selected functions
  and model weights after each batch. Check serialized
  states can resume through later updates. Include a
  control that removes the sharing by copying. Rebuild
  the earlier reference sizes before comparing.
* Predict more than 25% less total numerical state and
  20% less serialized state at the final update in both
  representations. Report peak retained bytes after
  observations separately. Include candidate counts,
  fixed action moments and covariance. Count a shared
  array once. Keep definitions in the serialization.
  The policy itself does not shrink. These measurements
  exclude the archived paths and process overhead.
* Prefer the first variant if it qualifies and costs at
  most 5% extra CPU in replay over rotated orders. Report
  arithmetic and allocation separately. Require exact
  equality throughout and a timed online check before
  changing the implementation. No solve claim. Keep
  training and evaluation unchanged. Evidence prefix
  `shr`.

## Inheritance works during ungraded learning

![First responses and state saved with inherited function prices](../reports/learning-value-20261221/memory-while-learning.png)

**For learning during use, a mean works with both
representations.** Keep a frequency for each candidate
function. When it enters the library, predict the
requests it will help by averaging the conditional
weights of its operations. This avoids updating a
separate vector of request features whenever a candidate
occurs. It still produces a full set of weights for
the deployed function.

| First answers at 50k | Separate weights | Inherit | Change in points [95%] | CPU | Elapsed | Numerical state saved | Serialized state saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard features | 71.86% | 71.98% | +0.11 [−0.24, 0.49] | +0.94% | +0.25% | 56.74% | 52.83% |
| Anonymous comparisons | 71.60% | 71.59% | −0.02 [−0.28, 0.25] | +0.96% | +0.82% | 76.07% | 70.67% |

The paired intervals exclude losses over half a point.
Differences before rounding across orders are +0.15,
−0.19 and +0.39 for standard features and −0.05,
+0.05 and −0.05 for anonymous features. Serialized
state includes the candidate keys and definitions.
The deployed numerical model is the same size.
These are memory savings during learning. Neither
clock improves. Use this result for first answers
on the stream, separately from the
[earlier frozen result](#replacing-the-context-sums-loses-accuracy-at-50k).

* With standard features inheritance improves on
  counts alone by 0.58 points [0.23, 0.96] and by
  1.14 [0.53, 1.78] in the second half. With anonymous
  features the overall change is +0.18 [−0.15, 0.51].
* Giving up new functions entirely costs 0.97 points
  [0.38, 1.59] and 0.84 [0.21, 1.50] relative to
  inheritance. These are matched attempt limits.
  Neither comparison is a claim that one can solve
  more at every total cost.

Replayed each update from the preceding submissions,
checked the estimate and independently graded the
answers. Includes discovery, search, grading for
measurement and training. Median job costs and ratios
of summed final bytes over orders. Conditional
intervals group orders by source. Both encoders
qualify for the frozen comparison. See
`launch/{pg.py,pgcheck.py,pgsuite.py,inherit-live-pg1.sh,inherit-live-pg2.sh}`,
`pg*b50000-check.json`, `audit-pg*b50000.json` and
`pg-orders.json`. 2026-12-26 Pacific.

## Sharing identical evidence helps most at peak occupancy

**Exact sharing misses the final-state target with
standard features.** It helps more at the busiest
point of the stream. All estimates match byte for
byte. The arithmetic is identical for the first rule.
Even when sharing additions the result is exact because
both the previous sum and the new observation must be
the same.

| Representation and rule | Final numerical | Serialized | Peak numerical | Additions | Array allocations | Update CPU |
|---|---:|---:|---:|---:|---:|---:|
| Standard, share at admission | −8.21% | −7.97% | −35.36% | 0.00% | +13.71% | −3.74% |
| Standard, also share additions | −16.14% | −15.67% | −40.31% | −11.77% | +4.15% | −4.89% |
| Anonymous, share at admission | −27.83% | −26.42% | −37.36% | 0.00% | +18.22% | −4.60% |
| Anonymous, also share additions | −33.35% | −31.66% | −41.82% | −11.63% | +8.47% | −6.33% |

All differences relative to a private copy per
candidate with in-place updates. New sums allocate
fresh arrays. Only the candidate table update is
timed, with the request features and candidate keys
already available, median over rotations. Peak here
is the largest retained numerical state at observation
boundaries per stream, summed over orders before
taking the ratio. No process RAM or end-to-end speed
claim. The final size is sensitive to where the stream
ends relative to eviction. No live change.

Replayed the same paths as the online comparison.
Checked votes, counts, sums, exact model weights and
training digests at each refresh and resumed from
serialized tables. An initial check indexed summaries
by update number instead of the corresponding stream
position. Corrected that comparison and reproduced
the original sizes. Evidence in `launch/{shrlib.py,shr.py}`,
`shr-{check,recheck}.log` and `shr-replay.json`.
2026-12-26 Pacific.

## A second use earns a context estimate

![Deferring context sums on excluded training sources](../reports/learning-value-20261221/wait-for-reuse.png)

**Count every occurrence, store a context from the
second one.** This saves 52.40% of retained numerical
state and 49.75% of serialized state across the
excluded-source fits. The score changes by −0.10
points both at 10k [−0.40, +0.20] and 50k [−0.38,
+0.15], before rounding. Costs for both clocks move
by less than 0.40% including practice. Waiting for
positive compression saves 66.07% and 62.72%
respectively, at greater risk to accuracy. Both
policies keep full deployed arrays.

| Start accumulating | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| At admission | 69.85% | 50.28% | 74.57% | 57.87% |
| Second use | 69.75% | 50.14% | 74.48% | 57.58% |
| Positive savings | 69.51% | 49.30% | 74.28% | 57.02% |
| Second use plus mean prior | 70.14% | 51.54% | 74.62% | 58.57% |
| Positive savings plus mean prior | 69.90% | 50.56% | 74.62% | 57.87% |

All four pass the screen on point estimates and costs.
Both versions with a prior and the simple second-use
rule exclude losses above half a point at both caps.
Positive savings alone has lower bounds of −0.77
and −0.68 points. These are paired 95% intervals
with sources kept together. This tests memory at
equal attempt limits using the same verified 100k
practice. No solve advantage established.

Checked the reference against the previous trajectories,
matched definitions, prices for primitive operations and
deployment model sizes, and replayed grades. Serialized
estimates include keys and action moments. See
`launch/{ddfold.py,ndfold.py,defer.py,ddextra.py,delayed-context-ddf.sh}`,
`ddf{10,50}-read.json`, `ddf-verified.json`,
`audit-ddf*.json` and `ddf-check.log`. 2026-12-26 Pacific.

### Can the learner defer storage while using the estimates?

Carry only the registered first choice, the second
occurrence without a prior, into the [live comparison](#inheritance-works-during-ungraded-learning).
Practice ungraded on the same streams, orders and
representations at 50k. Compare first answers and
both clocks with the stored full and inherited runs.
Keep the original memory and solve criteria relative
to full state. I expect less than half a point lost
but smaller savings as more of the table fills with
recurring functions. Replay with a dense estimate
that drops the first observation after every admission.
No dev or solve claim. Evidence prefix `dl`.

## The active stream changes the storage decision

![Memory and first answers for two representations](../reports/learning-value-20261221/function-memory.png)

**Use the average of parts for a small live learner.**
Waiting for a second use preserves the first answers
well but saves much less storage here than in the
[fixed harvest](#a-second-use-earns-a-context-estimate).
Different feedback, search and stream length all change
between those experiments. The mechanism only saves a
vector while a candidate has occurred once since
admission. The table measures final retained state
for learning, including keys in the serialized estimate.
The deployed policy has the same numerical size for
each representation.

| Delayed storage vs immediate, 50k | First answers | Change in points [95%] | 4+ | Numerical saved | Serialized saved | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | 71.86% → 71.86% | 0.00 [−0.26, 0.26] | 55.57% → 55.38% | 8.21% | 6.68% | −0.68% | +0.19% |
| Anonymous | 71.60% → 71.51% | −0.10 [−0.29, 0.08] | 54.45% → 54.45% | 40.91% | 36.46% | +1.18% | +3.16% |

Neither meets the 50% numerical saving. Compared
with the average of parts, waiting requires 97.83%
and 116.64% more serialized state, respectively.
Replayed updates with a dense table missing only the
initial observation at each admission and audited
grading separately. See `launch/{learn-on-repeat-dl.sh,dlo.py,dlocheck.py,defer.py}`,
`dl-verified.json` and `audit-dl*.json`.

### Freezing the live estimate

At equal caps on unseen tune requests, using the average
of parts after ungraded training stays close overall,
but the intervals allow losses larger than half a point.
Standard features miss the 4+ criterion at 50k.
Keep full estimates for frozen deployment when possible.

| Features | Cap | Full | Average | Change in points [95%] | 4+ full → average | Counts only | No functions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | 10k | 68.38% | 68.16% | −0.23 [−1.33, 0.89] | 54.28% → 53.69% | 67.35% | 67.01% |
| Standard | 50k | 72.16% | 71.94% | −0.23 [−1.12, 0.66] | 62.83% → 61.65% | 70.68% | 69.87% |
| Anonymous | 10k | 67.35% | 67.47% | +0.11 [−0.79, 1.06] | 51.33% → 51.33% | 65.52% | 65.64% |
| Anonymous | 50k | 70.56% | 70.90% | +0.34 [−0.63, 1.31] | 59.00% → 59.59% | 69.19% | 70.79% |

CPU and elapsed differ from full estimates by at most
1.21% and 0.67% respectively for the average, counting
discovery, practice, deployment and grading. Paired
intervals keep sources together across orders. No dev
run. See `launch/{inherit-frozen-pgf.sh,pgfread.py,plot-function-memory.py}`,
`pgf-frozen.json` and `audit-pgf*.json`. 2026-12-26 Pacific.

## Limiting functions to original inputs on typed lists

Registered 2026-12-26 Pacific. On the stack,
[functions of the original inputs](traced-calling-learned-functions.md#operating-on-original-inputs-retains-most-of-the-gain)
retain most of the gain. On typed lists the cost of
adding branches dominated. The same limit should bound
the cost per request even if the solver generates many
states. It is particularly simple on a chain. An
invented function can only start the program.

* Repeat the two typed streams of [the earlier
  trial](#a-new-branch-costs-more-than-it-buys-on-typed-lists)
  at 1024 primitive calls. Use order zero first. Keep
  the same updates, inverses, fully expanded solution
  checks, charges per primitive, and relaxed type bound
  that includes all learned actions. Removing choices
  preserves this lower bound. Compare to the ordinary
  learner, all calls allowed and a control that learns
  functions and uses the relaxed bound but never calls
  them. Check first-batch identity, previous trajectories
  and learning. Try the mean of component weights as
  primary, with shuffled inheritance and separate weights
  for comparison.
* Predict that restricting calls closes at least half the
  gap in solve rate against the ordinary learner on both
  streams. Also expect lower use of primitive calls inside
  functions. Report first encounters, paired 95% intervals
  with order fixed, use on returned solutions, and CPU and
  elapsed time for the entire job. One timing cannot
  establish efficiency.
* Continue a rule if both streams beat the ordinary
  learner by at least half a point, or neither loses
  accuracy with savings of at least 10% on both clocks
  on both streams. Then use all orders, cover both clocks
  with extra calls for the cheaper learner as in the
  previous comparison, and require positive paired lower
  bounds at covered cost to claim a solve gain. Check
  against the disabled control before attributing it to
  calling functions. No stack dev or locked test. Prefix
  `tip` under `checkpoints/learning-value-20261221/`.

## Starting with a function recovers most of the typed loss

![Where to call a function in typed search](../reports/learning-value-20261221/first-call-typed.png)

**Keep the primitive learner on both streams.** Letting
an invented function start a chain closed 96.39% and
98.86% of the solve deficits of unrestricted calls.
Neither stream improved over the original learner.

| Call rule, order zero | First goals | New goals | Work inside functions, first | New |
|---|---:|---:|---:|---:|
| Original learner | 51.54% | 50.48% | — | — |
| Learn but never call | 51.54% | 50.37% | — | — |
| Unrestricted | 47.13% | 45.80% | 34.21% | 36.88% |
| At the input | 51.38% | 50.43% | 1.13% | 1.23% |
| At the input, shuffled prices | 51.38% | 50.32% | 1.15% | 1.23% |
| At the input, separate estimates | 51.65% | 50.37% | 1.13% | 1.22% |

* Prices default to the mean of the component
  coefficients. Work is the fraction of charged
  primitive calls spent inside invented functions.
  Among successful paths, use fell from 13.77% to
  8.70% and from 16.49% to 11.08%.
* The change vs unrestricted was +4.26 points
  [3.30, 5.21] and +4.63 [3.62, 5.64]. Against the
  original it was −0.16 [−0.69, 0.37] and −0.05
  [−0.69, 0.59]. CPU changed by −0.95% and +2.33%,
  elapsed by +0.62% and +3.68%. Intervals pair
  requests in one fixed order. No speed claim.
* Checked stock and unrestricted parity, first
  batch identity, later updates, fully expanded
  paths, and primitive charges by independently
  counting executions again. Neither screen passes.

See `launch/{tip-cell.sh,tipgrow.py,tipcheck.py,tipreport.py}`,
`typed-first.log`, `tip-verify.log`, `tip-orders0.json`
and `launch/plot-first-call-typed.py` in the same
directory. 2026-12-26 Pacific.

## Before using a guessed implementation to price a new call

[Knowing the implementation](#inheriting-context-gets-close-to-learning-it-from-examples)
gave the learner a prior about where to use
a new function. What if it only has an opaque
handle? Ask it for examples, find a program
over familiar operations that explains them,
and inherit the average conditional weights
of that program. The explanation can be wrong.
The solver would execute the **real** new call.
This makes the consequence of a bad explanation
a poor search order.

* Reuse the [ordinary full practice](traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs)
  with each scoring source left out in turn.
  Fit base action weights with PCG, penalty 16.
  In parallel a provider induces the same
  library as the combined solver. Offer its
  functions in shuffled order with opaque names,
  input signatures and access to the outputs
  of calls. No bodies, internal steps, usage
  counts or old requests are available to the
  new pricing procedure. No second price fit.
  Hold all marginal prices for the new calls
  equal. Keep the original base weights fixed.
* Demonstrate on the standard [transfer panel](../experiments/traced_fragments/migrate.py).
  With the base vocabulary and uniform prices
  try 25k attempts per explanation. Blanks and
  explanations without priced operations get
  zero context. Count repetitions. Also try
  2k. Check recovery, acceptance on successful
  calls on fresh inputs and agreement on action
  counts with the hidden implementation.
  Use seed 368046 plus the fold for order and
  demonstration seed 40477.
* Compare the true implementation, no context
  and shuffling recovered vectors among calls
  with the same input signature. Also compare
  matching effects directly, and using old
  actions weighted by their probability given
  the demonstrations. The latter uses the
  old policy as a soft translation. Use cosine
  similarity times two for direct matching in
  the old standardized request representation.
  Use zero for missing demonstrations or no
  arguments. These controls summarize behavior
  from examples, related to [property signatures](https://arxiv.org/abs/2002.09030).
* Predict new calls in independent static
  practice solutions on held-out sources
  recoded by the provider. Check eligibility,
  recoding, word order, labels and old models.
  Compare the chance of beating a different
  new call of the same input signature with
  ties split, top ten recall and log loss
  among new calls. Pair 95% by source, score
  4+ separately. Predict at least five points
  above chance for the main explanation and
  a lead over shuffling and direct similarity.
  Require positive lower bounds on the latter
  two and at least half the gain over chance
  with true code for a live search. If soft
  translation or the shorter search also
  qualifies, test it too. No timing, dev or
  locked test. Prefix `d28nn`. 2026-12-30 Pacific.

## The old policy predicts how to use an unfamiliar function

![Predicting new calls without seeing their definitions](../reports/learning-value-20261221/when-to-call-an-unfamiliar-function.png)

**Ask the old policy about the new function's
examples.** Treat them as a problem. The old
policy assigns a probability to each familiar
action. Give the new call their average weight
vector, weighted by those probabilities. This
retained **94.14%** of the ranking advantage
over chance from knowing the code. It took no
search for an implementation.

| Conditional price source | Same-type rank | 4+ rank | Top ten | Loss change |
|---|---:|---:|---:|---:|
| None | 50.00% | 50.00% | 10.42% | 0.00% |
| Match the examples | 77.47% | 73.05% | 50.72% | −12.10% |
| Explain within 2k attempts | 70.02% | 64.08% | 47.97% | −15.41% |
| Explain within 25k attempts | 78.39% | 75.13% | 57.53% | −23.68% |
| Average familiar actions | 80.74% | 77.99% | 57.62% | −20.67% |
| Read actual code | 82.65% | 82.14% | 63.98% | −27.91% |
| Shuffle the averages | 48.02% | 51.81% | 18.64% | −1.64% |
| Shuffle 25k explanations | 48.62% | 47.71% | 18.76% | +6.93% |
| Shuffle 2k explanations | 48.91% | 48.38% | 18.35% | +5.32% |

* Same-type rank is the probability of
  beating another new call with the same
  input signature, splitting ties. Averaging
  beat direct matching by 3.27 points
  [+1.55, +5.02] and its shuffle by 32.72
  [+29.03, +36.42]. The difference from true
  code was −1.91 [−3.91, +0.04]. At 4+ the
  gap from true code was −4.15 [−7.96, −0.35].
  Intervals pair generating sources at 95%.
  Loss is mean negative log probability among
  new calls relative to no context.
* Searching for a program at 25k beat direct
  matching by 0.92 points [−2.20, +4.05].
  The shorter search fell behind by 7.45.
  Only averaging passed the live criterion.
  The longer search did better on loss.
  It explained 74.65% of functions. Of these,
  86.05% matched the true primitive counts.
  Across fresh successful calls 99.77% of
  values agreed. At 2k those figures were
  32.64%, 76.60% and 98.43%.
* The provider and old policy learned from
  the same practice sources. The provider
  kept the code and counts. We predicted
  use in its recoding of independent static
  solutions. 24.26% of held-out requests
  had a verified solution calling an invention.
  Same-type comparisons covered 98.57% of
  these call occurrences. Checked original
  fits, exclusions, repeated labels, expanded
  trees, demonstrations and inherited scores.
  No solve-rate, timing, dev or locked test
  claim.
* Registered in `82aa300d`. See
  `checkpoints/learning-value-20261221/` for
  `d28nn-results.json`, `d28nn.log`,
  `d28nn-0-fit.npz` and other folds,
  `launch/d28nncore.py`, `launch/d28nngrid.py`,
  `launch/d28lqcheck.py` and `launch/newcalls.py`.
  2026-12-30 Pacific.

## Before solving new requests with the averaged weights

* Deploy [the predictor](#the-old-policy-predicts-how-to-use-an-unfamiliar-function)
  at 100k and 200k attempts on the same
  held-out training sources. Keep the original
  displayed examples, search, prediction of
  early exits, joins, indexed and affine
  completions. Run the real new functions in
  shuffled order. Only the provider needs the
  implementation. The new weight estimator
  sees the frozen base model and successful
  examples. Verify every weight and independently
  regrade.
* Compare the old model alone with adding
  the functions. Use no context, the averaged
  weights, shuffled averages within signature,
  matching examples and actual code. Give each
  new call the ordinary initial price 13 as a
  log score of −6.5 before normalizing with
  the old ones. Also test using the ordinary
  fixed price without normalizing the old
  actions again. Report the original joint
  training reference with its own word order.
* Predict that averaging improves solves by
  at least half a point on average versus no
  context and beats shuffling and matching.
  For timing require a positive paired 95%
  lower bound over no context, a lead over
  both other controls, fixed prices and the
  old menu, no average loss at 4+ versus no
  context, under half a point more wrong and
  at most 5% more VM executions. Separate
  wins using new functions and whether they
  appear inside a larger solution. This
  compares attempts. No timing, dev or
  locked test. Prefix `d28no`.
  2026-12-30 Pacific.

## Useful functions but little benefit from the predicted prices

![Solving requests with unfamiliar calls](../reports/learning-value-20261221/live-use-of-unfamiliar-functions.png)

**Just adding the functions helped.** The
[averaged predictor](#the-old-policy-predicts-how-to-use-an-unfamiliar-function)
increased how often solutions used them.
The overall gain against no context was
+0.02 points [−0.25, +0.29]. Longer requests
gained +0.63 [+0.07, +1.26], matching the
fixed-price control. Skip timing.

| Menu and price | Solved | 4+ solved | Wrong | New call in a solve | In a larger expression |
|---|---:|---:|---:|---:|---:|
| Old calls only | 75.43% | 60.32% | 19.68% | — | — |
| Add at fixed price | 76.18% | 62.01% | 18.95% | 13.78% | 10.26% |
| No context | 76.08% | 61.38% | 19.09% | 7.36% | 5.51% |
| Match demonstrations | 76.16% | 61.59% | 18.97% | 10.30% | 7.55% |
| Shuffled averages | 75.91% | 61.31% | 19.14% | 10.49% | 7.73% |
| Average familiar actions | 76.11% | 62.01% | 18.97% | 13.89% | 9.60% |
| Read actual code | 76.25% | 61.73% | 18.83% | 20.44% | 13.99% |
| Joint training, original order | **76.94%** | **63.97%** | **18.14%** | — | — |

* Against old calls only, averaging gained
  1.14% of requests and lost 0.46%, net
  +0.68 points [+0.20, +1.17]. Against no
  context it gained 0.32% and lost 0.29%.
  69.23% of those gains used a new call in
  a larger action sequence. The lead over
  shuffling was +0.19 [−0.02, +0.41], over
  direct matching −0.05 [−0.37, +0.24] and
  over fixed prices −0.07 [−0.51, +0.35].
  Fixed pricing leaves old prices unchanged.
* Final columns are shares of solves with
  a visible new call, then also requiring
  another non-copy action. Indexed subcalls
  can be hidden. Rates average the two
  deployment limits. Intervals pair generating
  sources at 95%. Averaging used 1.46% fewer
  attempts and 0.06% fewer executions than
  no context. Joint training rewrites old
  solutions in the new vocabulary and refits
  all scores. Its 4+ advantage over averaging
  was +1.97 [+0.41, +3.60].
* Rebuilt the original and predicted weights,
  checked rounded prices on every request,
  budgets and early decisions. Matched earlier
  200k joint rows and independently regraded
  all deployments. Registration `96dfdede`.
  No dev or locked test. In
  `checkpoints/learning-value-20261221/`
  see `d28no-results.json`, `d28no.log`,
  `launch/d28nogrid.py`, `launch/d28noentry.py`
  and `launch/d28nocell.sh`. 2026-12-30 Pacific.

## Before splitting the advantage of joint training

The [live comparison](#useful-functions-but-little-benefit-from-the-predicted-prices)
changed several things at once. What would
the provider have to send for the user of
a frozen policy to match joint training?
A frequency for each call, a description
of when it is used, or a correction to the
old actions displaced by these new calls?

* Cross three binary choices at the same
  budgets and with the same real calls,
  demonstrations and shuffled handle order.
  Start from the averaged predictor. Replace
  each of the following with its value from
  the jointly fitted model, independently.
  Use the log frequencies for the new calls,
  their conditional weights, and **all** old
  scores including old log frequencies. Keep
  the original logit offsets, then normalize.
  Check identical request encodings, models
  and stopping rules. Repeat the original
  endpoint to confirm equality and compare
  the new endpoint with the original word
  order. Regrade independent deployments.
* Attribute the difference to each replacement
  averaged over all orders of adding them,
  with paired 95% intervals by generating
  source. Report each combination so that
  interactions remain visible. Score overall,
  at 4+ and on wrong submissions, attempts
  and executions. Predict the new frequencies
  contribute the most, at least half a point
  overall. Test whether sending **only** these
  frequencies recovers at least 75% of a gain
  above half a point on each solve measure.
  A cheaper form of supervision is interesting
  if it retains this share on both, improves
  over averaging with a positive lower bound
  overall and has no more than half a point
  extra wrong. This diagnoses a model, without
  timing or dev or locked tests.
  Prefix `d28nq`. 2026-12-30 Pacific.

## Before identifying an invention from somebody else's search

In [the first comparison](#the-old-policy-predicts-how-to-use-an-unfamiliar-function)
both learners saw the same successful requests.
The [earlier merger](traced-merging-skills.md#pooling-knowledge-helps-existing-specialists)
could compare expressions. Now separate their
experience and hide the provider's definitions.
Can the receiving learner recognize unfamiliar
calls **as parts of its own past solutions**?

* Use the same excluded generating sources
  as independent evaluation. Give one of the
  remaining folds to a provider and the other
  to a receiver. Try both directions. Start
  with the same verified first-pass search
  at 100k. This search is independent per
  request. Check identical paths where the
  earlier archives overlap. Keep the receiver's
  search history and the provider's functions
  separate. No provider frequencies, bodies,
  names, caller traces or requests in matching.
  Reveal argument signatures, keep the ordinary
  argument order and shuffle handles using
  seed 368047 plus the fold identifiers.
* The provider exports its usual induced
  library up to size 96. The receiver collects
  up to 384 templates from its own solutions
  that could shorten a path. Rank first by
  local support then by saved actions per use,
  breaking ties by the expression. Include
  templates seen once. Use the transfer panel
  and [adaptive identification](../experiments/diagnostic_queries.py)
  with no argument reversal. Try no checks,
  two checks and full-panel lookup. When
  assigning a local pattern, take the first
  matching handle. Compare to matching the
  true pattern, including when the local
  catalogue cut it off. Measure panel cost
  for external calls separately from local
  observation, false acceptance versus the
  panel and misses against exact syntax.
* Recode the receiver's successful solutions
  with each matching rule. Check how often
  their labels agree with recoding by syntax,
  especially on solutions that used a new
  call. Also test every changed expression
  on the original displayed inputs and the
  receiver's independent grading inputs using
  the real provider behind the handle. Missing
  results remain incomplete. This tests the
  consequences of mistaken identification.
  Never use grades to change a binding.
* Predict recovery of at least half of exact
  uses on the receiver's solutions by two
  checks, with at most 1% failures among
  recoded solutions and less than 10% of the
  full external queries. On independent scoring
  sources check what fraction of syntactically
  reusable calls could be charged to at least
  one past receiver use. Require at least half
  for a live transfer. Also report recovery by
  the full panel, the local vocabulary alone
  and a permutation of handles within type.
  No timing or live search yet. No dev or
  locked test. Prefix `d28nr`. 2026-12-30 Pacific.

## Call contexts account for most of the gain

![What joint training changes](../reports/learning-value-20261221/which-scores-change-when-learning.png)

**Learning when to call a new function
mattered more than learning its overall
frequency.** Replace just the conditional
weights on new calls. Relative to the
[averaged estimates](#useful-functions-but-little-benefit-from-the-predicted-prices),
solved rose **0.88 points** [+0.32, +1.45],
4+ rose 1.62 [+0.43, +2.89] and wrong fell
0.80 [−1.39, −0.25]. The frequency-only
prediction failed.

| Replacements from the joint fit | Solved | 4+ solved | Wrong | Attempts | Executions |
|---|---:|---:|---:|---:|---:|
| None | 76.11% | 62.01% | 18.97% | reference | reference |
| New frequencies | 76.42% | 62.08% | 18.70% | −0.36% | −2.24% |
| New contexts | 76.98% | 63.62% | 18.17% | −1.40% | −2.31% |
| Old calls | 75.86% | 60.96% | 19.24% | +3.19% | +6.15% |
| Both new terms | 77.08% | **64.26%** | 18.12% | −0.14% | −4.90% |
| Frequencies and old calls | 76.62% | 61.80% | 18.41% | +2.13% | +2.06% |
| Contexts and old calls | **77.16%** | 63.41% | **18.00%** | +0.32% | +0.67% |
| All terms | 76.89% | 63.83% | 18.19% | +1.13% | −2.61% |

* Average contribution over every order
  of adding replacements, in solve points
  with paired 95% intervals by source.
  Contexts +0.71 [+0.22, +1.20], frequencies
  +0.16 [−0.14, +0.46], old calls −0.09
  [−0.63, +0.46]. At 4+ the contributions
  were +1.99 [+0.94, +3.14], +0.41
  [−0.16, +0.98] and −0.57 [−1.68, +0.49].
  Effects depend on what else changed.
* Frequencies alone retained 40.63% of the
  overall gain and 3.85% at 4+. Contexts
  alone retained 112.50% and 88.46%. The
  lead of contexts alone over all terms
  was just 0.10 points [−0.60, +0.80].
  This diagnoses which numbers the learner
  needs. All replacements still come from
  a joint fit, so it has yet to save training.
* Averaged the 100k and 200k limits, kept
  the same call order throughout, checked
  common normalization and prices, reproduced
  the starting rows and independently regraded.
  The provider's original order gained 0.05
  points [0.00, +0.15] over the final row.
  No timing, dev or locked test. Registration
  `f73e72c0`. In `checkpoints/learning-value-20261221/`
  see `d28nq-results.json`, `d28nq.log`,
  `launch/d28nqgrid.py` and `launch/d28nogrid.py`.
  2026-12-30 Pacific.

## Recognizing a function in an independent search history

![Recognizing what a new function can replace](../reports/learning-value-20261221/recognition-between-learners.png)

**Two checks recovered 87.59% of exact call
occurrences but narrowly missed the reliability
target.** Rewriting the receiver's solutions
with the opaque calls left 98.93% of the changed
programs correct. The target was at least 99%.
Even the full panel had 0.80% failures. All
these mistakes were visible on the original
examples. A cheaper check using actual callers
looks useful.

| Matching rule | Call recall | Same labels | Rewritten | Correct if rewritten | Future reach |
|---|---:|---:|---:|---:|---:|
| Exact, own library | 81.33% | 80.00% | 23.12% | 100.00% | 70.60% |
| Exact, local catalogue | 96.02% | 95.66% | 25.83% | 100.00% | 86.14% |
| First match | 85.54% | 83.68% | 27.47% | 90.76% | 83.25% |
| Two checks | 87.59% | 86.45% | 26.04% | 98.93% | 79.52% |
| Full panel | 87.47% | 86.45% | 25.97% | 99.20% | 79.40% |
| Exact, no cutoff | 100.00% | 100.00% | 26.43% | 100.00% | 92.89% |
| Shuffled within type | 12.17% | 11.58% | 26.04% | 13.62% | 64.82% |

* Exact controls see the provider's expression.
  Recall measures agreement in which new calls
  and how often per solution. Same labels
  requires the full action sequence on paths
  that an exact rewrite could shorten. Of all
  the calls assigned with checks, 89.09% matched
  exact labels. Distinct calls can agree in value.
* The receiver and provider practised separately
  on disjoint generating sources. Future reach
  asks which new calls in exact recodings of
  **independent** solutions had been assigned
  somewhere in the receiver's history. Even
  incorrect assignments count here. Shuffling
  retains some reach while largely destroying
  correct use.
* The receiver observed all local candidates
  first. That cost **927.60%** of the calls in
  a complete external panel, before any queries
  to the provider. First matches took 2.17% of
  the external panel, with checks 4.54%.
  38.16% of offers were unfamiliar to the
  panel. False acceptance among those fell
  from 28.45% to 1.72%. Local observation
  could be reused, counted here per pairing.
* Verified archived paths and source separation,
  inlining of exact rewrites, adaptive replies
  and all changed receiver programs with the
  original grader. No live solving, timing, dev
  or locked test. Registration `6aa353f3`.
  In `checkpoints/learning-value-20261221/` see
  `d28nr-results.json`, `d28nr.log`,
  `launch/d28nrcore.py`, `launch/d28nrgrid.py`
  and `launch/d28nngrid.py`.
  2026-12-30 Pacific.

## Before asking a function about its possible callers

The [independent learners](#recognizing-a-function-in-an-independent-search-history)
paid for a full table of local observations
to find a few useful external calls. Try to
use the earlier search as the observation
table. The receiver already executed the
proposed templates on some operands. On
these operands a disagreement is evidence
against giving the template's credit to
that external function.

* Same disjoint provider, receiver, scoring
  sources, handles and receiver candidates.
  Recover the operand and answer of each
  template occurrence on the receiver's
  displayed examples. Check this table by
  replay and count the base operations needed
  to reconstruct it separately. This history
  can be logged at solution time. No provider
  request, frequency or body goes to the rule.
* Start with buckets by argument signature.
  Within each surviving bucket choose an
  observed operand tuple that gave the most
  different answers in the earlier traces,
  then prefer wider support. Compare taking
  the most frequent tuples, random historical
  tuples and random transfer-panel inputs.
  Use seed 368048 plus pairing identifiers.
  Ask every remaining local and external
  candidate for its answer unless cached.
  Partition by that answer. Drop buckets
  without both local and external candidates.
  Try four rounds, also two and eight.
* Choose the first remaining handle for each
  pattern. Challenge that choice with one
  further earlier call of the pattern if
  available. Discard the binding on a mismatch.
  Report also without this challenge. Apply it
  to the previous two-check identifications
  too. Repeat exact label comparisons, displayed
  tests and independent grading. Record actual
  external calls and new local template queries.
  Report the share of calls in independent
  solutions that receive local credit.
* Predict four rounds with the diverse tuple
  and a challenge will recover at least 80%
  of exact uses, leave at least 99% of changed
  programs correct, reach at least half of
  future calls and take under 10% of a full
  external panel in external calls, under 100%
  in new local calls. Require these for a live
  comparison. Credit diversity only if it beats
  frequency and random history on recall with
  at least as many correct rewrites. This is
  an identification study without timing, dev
  or locked test. Prefix `d28nt`.
  2026-12-30 Pacific.

## A previously successful expression can exceed a single call's allowance

The [history test](#before-asking-a-function-about-its-possible-callers)
stopped while checking the old executions,
before matching. Between 0.11% and 0.98% of
the distinct observed template inputs per
fold had an answer in the original sequence
but none when repacked into a single native
call. Single-input native replay also failed.
Independent program replay recovered **100%**
of these answers. All required more than
2,048 fuel, the per-call limit.

Keep the observations the receiver actually
made. If a new handle refuses such a call,
that counts as a disagreement. Check exceptions
with full program replay and recorded fuel.
Do not relax search limits or drop any calls.
See `checkpoints/learning-value-20261221/`
for `d28nt.log`, `d28ntdiag.log`,
`d28ntwhy.log`, `d28ntfuel.log`,
`launch/d28ntcore.py`, `launch/d28ntgrid.py`,
`launch/d28ntdiag.py`, `launch/d28ntwhy.py`
and `launch/d28ntfuel.py`. 2026-12-30 Pacific.

## Random old inputs beat the diversity rule

![Matching functions using past calls](../reports/learning-value-20261221/which-past-inputs-to-ask-about.png)

**The planned rule missed.** Favoring inputs
that had elicited many different answers left
95.78% of rewrites correct after a challenge.
Random old inputs reached 98.01% and recovered
more calls. Eight rounds on random old inputs
alone passed the screen by just 0.06 points on
rewrite reliability. Check sensitivity to the draw.

| Match and challenge | Local queries | External queries | Call recall | Correct on rewrite | Future reach |
|---|---:|---:|---:|---:|---:|
| Earlier table with challenge | 927.60% | 5.64% | 87.71% | 99.73% | 79.52% |
| Diverse, four rounds alone | 11.85% | 5.68% | 84.70% | 91.24% | 80.00% |
| With challenge | 11.85% | 6.97% | 85.54% | 95.78% | 80.00% |
| Frequent, four and check | 12.70% | 7.10% | 85.18% | 95.88% | 78.80% |
| Random panel, four and check | 24.60% | 8.15% | 83.61% | 94.99% | 76.87% |
| Random history, four and check | 14.62% | 6.62% | 87.35% | 98.01% | 79.52% |
| Random history, eight alone | **15.00%** | **9.68%** | **87.11%** | **99.06%** | **79.40%** |
| With challenge | 15.00% | 10.69% | 87.71% | 99.73% | 79.40% |

* Local and external queries are relative to
  a complete external panel. Reconstructing
  history from the saved solutions cost another
  240.44% in base operations. A running solver
  could log these values. No time or memory
  saving is established here. With eight random
  history rounds without a challenge, reliability
  ranged from 97.41% to 100% by pairing.
* Call recall and future reach use the
  [same definitions](#recognizing-a-function-in-an-independent-search-history).
  At four rounds with a challenge, the fraction
  of all receiver solutions successfully
  rewritten was 25.24% for diversity, 25.07%
  for frequency and 25.66% for random history.
  The two-round methods with a challenge left
  89.61% to 92.21% of changes correct.
* Registered in `2a5643d3`. Applied the
  [fuel check](#a-previously-successful-expression-can-exceed-a-single-calls-allowance)
  in `ea9840f4`. Verified the earlier records,
  historical calls, new calls and independent
  grades. No dev or locked test. In
  `checkpoints/learning-value-20261221/` see
  `d28nt-results.json`, `d28ntpast.log`,
  `launch/d28ntpast.py`, `launch/d28ntpastgrid.py`
  and `launch/d28nrgrid.py`. 2026-12-30 Pacific.

## Before repeating the random history test

* Repeat [eight rounds on historical inputs](#random-old-inputs-beat-the-diversity-rule)
  with seed offsets 1000, 2000, 3000 and 4000
  on all pairings. Show the original separately.
  Measure the same local, external, recall,
  reliability and future reach statistics.
  Rerun the original choices and independent
  grades as a control.
* A simpler alternative to long matching is
  to test the **proposed use** more thoroughly.
  After four random history rounds challenge
  each first binding on up to three distinct
  further historical inputs to that template.
  Prefer distinct observed answers, in order
  of occurrence. Share the results on repeated
  queries. Compare to using the first three
  and to a single check. Remove a binding on
  any failure. Never choose using hidden data.
* Expect eight rounds alone to fall below
  99% reliability on at least one new draw
  and multiple challenges to pass. Retain
  the same criteria in aggregate over fresh
  draws, also require at least 98% reliability
  for each draw pooled over pairings. Report
  the worst pairing. Prefer a qualifying
  procedure that takes fewer total calls.
  This is still a test of matching and the
  resulting training labels. No dev or locked
  test. Prefix `d28nu`. 2026-12-30 Pacific.

## Test the proposed use before trusting a match

![Checking possible uses](../reports/learning-value-20261221/checking-prior-uses.png)

**Take the first few historical inputs.**
Up to three checks of a proposed use after
four rounds of identification left 99.56% of
the receiver's changed solutions correct.
This took fewer calls than eight rounds of
identification alone. Preferring different
answers made little difference, with the
same call bill.

| Rule on fresh draws | Local calls | External calls | Exact call recall | Correct rewrites | Lowest draw | Worst pairing | Future reach |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight rounds | 14.66% | 9.59% | 87.35% | 99.19% | 98.66% | 96.52% | 79.43% |
| Four and one check | 14.36% | 6.51% | 86.72% | 98.30% | 96.67% | 91.30% | 79.22% |
| Four and first three | 14.36% | 8.68% | 86.84% | **99.56%** | 99.18% | 97.35% | 79.10% |
| Four and varied checks | 14.36% | 8.68% | 86.84% | 99.53% | 99.18% | 97.35% | 79.10% |

* Correctness refers to changed solutions
  after independent grading. Lowest draw
  pools all pairings for that draw. Worst
  pairing takes the minimum within a draw
  as well. Neither guarantees correctness
  on another distribution. The original draw
  reproduced 99.06% for eight rounds and
  98.01% for a single check. Both extended
  checks gave 99.20% there.
* Costs relative to a complete external panel.
  As [before](#random-old-inputs-beat-the-diversity-rule),
  add 240.44% in individual base calls if
  rebuilding history. No time or search claim.
  Reproduced original matches and histories,
  replayed new queries and verified the new
  labels. No dev or locked test.
  Registered in `debeeb04`. See
  `checkpoints/learning-value-20261221/` for
  `d28nu-results.json`, `d28nu.log`,
  `launch/d28nugrid.py`, `launch/d28nuexamine.py`
  and `launch/d28ntpast.py`. 2026-12-30 Pacific.

## Before using a stranger's inventions to solve new requests

Can a learner turn an unfamiliar function into
a useful addition to search without seeing
its definition, a single problem from its
provider or any evidence about its callers?
[Identification](#test-the-proposed-use-before-trusting-a-match)
gave the receiver labels for training. Now
deploy the **real** offered calls with what
the receiver learned about them.

* Keep the same disjoint generating sources,
  swapping provider and receiver. Use the
  first fresh draw, offset 1000, with up to
  three checks in historical order. Rebuild
  the queries. Keep every assigned label
  including mistakes. Fit from the receiver's
  changed solutions and all remaining unchanged
  ones. No provider information in this fit
  except opaque handles, argument types and
  the results of queries. Supply native code
  only to the executor for deployment.
* Compare with receiver base operations only,
  the receiver's own invented library, adding
  the external functions at fixed price 13,
  permuting matched labels among handles of
  the same signature and an oracle revealing
  the exact pattern. Also copy just the new
  conditional weights of the receiver's
  adapted model over the original base scores
  with the common new prior −6.5. Keep the
  provider order identical on all external
  menus. Use PCG with penalty 16 and receiver
  early-exit labels only.
* Deploy at 100k and 200k on the independent
  scoring sources with the same joins, exit
  predictor, indexed reserve and affine answers.
  Check producer and receiver memberships,
  prices, attempt limits and independent grades.
  Pair by generating source across limits and
  directions. Report where an assigned function
  appears in a larger solution and the rates of
  wins and losses against the fixed-price menu.
* Expect adapting to beat fixed prices by at
  least half a point, better 4+ and better
  overall than shuffling. For timing require
  positive lower 95% bounds on both overall
  comparisons, no more than half a point
  extra wrong versus fixed and no more than
  5% extra executions. Promote as an improvement
  over local invention only if also ahead of
  the receiver's own menu with a positive lower
  bound. There is no free provider in a paid
  comparison. No dev or locked test.
  Prefix `d28nv`. 2026-12-30 Pacific.

## Learning from unfamiliar functions reaches the exact match baseline

![Using another solver's library](../reports/learning-value-20261221/using-another-solvers-library.png)

**The receiver learned when to use the
functions well enough to match a solver
with their definitions.** With the same
outside calls at fixed prices as a baseline,
learning gained 0.52 points [−0.05, +1.10]
overall and 1.19 [+0.11, +2.30] at 4+.
The overall comparison falls just short of
the timing criterion. Better identification
alone has little apparent room to help.

| What the receiver can use | Solved | 4+ solved | Wrong | Attempts | VM calls |
|---|---:|---:|---:|---:|---:|
| Outside calls at fixed price | 75.29% | 59.97% | 19.43% | reference | reference |
| Permuted assignments | 74.04% | 58.46% | 20.63% | +4.99% | +6.33% |
| Learn from [matched uses](#test-the-proposed-use-before-trusting-a-match) | **75.82%** | **61.17%** | 19.12% | −0.53% | −2.00% |
| Only context weights on new calls | 75.52% | 60.50% | 19.35% | −1.83% | −1.67% |
| Reveal exact matches | 75.80% | **61.17%** | **19.09%** | −0.30% | −2.18% |
| No library | 74.66% | 58.99% | 19.92% | +1.94% | −0.70% |
| Local inventions | 75.28% | 60.96% | 19.41% | +3.56% | +1.41% |

* Learning on matched uses led shuffled
  assignments by 1.78 points [+1.18, +2.39],
  exact assignments by 0.01 [−0.17, +0.19],
  no library by 1.16 [+0.49, +1.83] and local
  invention by 0.54 [+0.04, +1.05]. The
  last difference varied by direction.
  The average gain over fixed was positive
  at both limits in both directions. These
  are paired 95% intervals over generating
  sources, averaging 100k and 200k and the
  exchange of roles. Multiple comparisons.
* Relative to fixed prices, 1.94% of requests
  became correct and 1.41% lost a solution.
  In 67.30% of wins a function recognized
  in the receiver's history appears with
  another non-copy operation. This holds
  for 22.81% of all successes. This counts
  only visible calls in the recorded actions.
  A function can also change the search
  without appearing in the answer.
* Reproduced assignments and checked source
  separation, projections, early exits, prices,
  attempt limits and independent grades. The
  terminal watcher stopped early. The capped
  service finished and verified the run.
  Work here covers deployment. Neither
  provider practice nor adaptation was free.
  No timing, dev or locked test. Registration
  `a3c7ea9f`. In `checkpoints/learning-value-20261221/`
  see `d28nv-results.json`, `d28nv.log`,
  `d28nv-cells.log` and `launch/d28nvgrid.py`.
  2026-12-30 Pacific.

## Before preferring inventions confirmed in a separate search

[Learning on another library](#learning-from-unfamiliar-functions-reaches-the-exact-match-baseline)
gave a small lead over inventing one locally.
Maybe a solver should prefer functions for
which two independent search histories show
demand. Test this **without buying extra
practice** or halving the examples for fitting.

* Use the verified 100k practice from the
  [joint fit](#useful-functions-but-little-benefit-from-the-predicted-prices)
  on both training partitions together.
  For a pattern seen in a requests on one
  side and b on the other, replace support
  a + b by 4ab / (a + b). This interpolates
  between ordinary support for equal demand
  and zero for exclusive use. Keep the original
  costs for defining the function. Recode
  **all** training examples under the chosen
  vocabulary. Keep the same PCG fit, early
  decisions and deployment on excluded
  sources at 100k and 200k, with joins,
  indexed reserve and affine answers.
* Primary choice splits requests with a fixed
  random permutation of the verified histories
  (seed 368051 plus fold), matching the sizes
  of the original partitions. Also use the
  actual source partitions as a diagnostic,
  and contrast with favoring lopsided use by
  adding the discount instead of subtracting
  it. A binary alternative only drops exclusive
  patterns. For each rule take the same 96
  slots, filling from the original ranking
  where necessary. Use ordinary savings order
  among selected entries and compare to that
  order with the original 96. Check row counts,
  menu overlap, compression, price and
  independent grades. Never use the generating
  source for the deployable learner.
* Expect the split to change the library and
  improve longer programs. For timing require
  at least half a point overall with a positive
  lower 95% paired bound over ordinary and
  lopsided, improvement at 4+, at most half
  a point more wrong and at most 5% more VM
  calls. Average over limits within source.
  Only try a fresh permutation if the conclusion
  depends on the split. No dev or locked test.
  Prefix `d28ny`. 2026-12-30 Pacific.

## Favoring even demand across searches did not help

![Selecting functions with a split history](../reports/learning-value-20261221/independent-demand-for-inventions.png)

**Keep ordinary selection.** Favoring even
use across random halves changed solves
by −0.02 points [−0.49, +0.44] and 4+
by −0.56 [−1.76, +0.57]. Favoring uneven
use instead was meant as a control. It
led ordinary by 0.56 [−0.14, +1.25] overall
and 0.70 [−0.71, +2.12] at 4+. Both
comparisons remain uncertain.

| Selection on the same practice | Solved | 4+ solved | Wrong | Overlap with pooled | VM calls |
|---|---:|---:|---:|---:|---:|
| Ordinary pooled support | 76.94% | 63.97% | 18.14% | 100% | reference |
| Prefer even use | 76.91% | 63.41% | 18.19% | 83.33% | −0.01% |
| Require use in both | 76.67% | 63.34% | 18.56% | 90.62% | −0.04% |
| Prefer even use by source | 77.18% | 63.69% | 18.12% | 81.25% | −0.72% |
| Prefer uneven use | **77.50%** | **64.68%** | **17.71%** | 59.72% | −1.29% |

* In the pooled menu 88.19% of patterns
  occurred in both source partitions.
  Favoring balanced demand across the
  actual partitions raised this to 100%
  but solves changed just +0.24 points
  [−0.27, +0.76]. For the uneven control
  this fraction fell to 66.32%. Its actual
  shortening of prior paths fell from
  15.99% to 15.44%. The solver trained on
  all practice solutions under every menu.
* Paired 95% intervals by generating source,
  averaging 100k and 200k. Checked every
  price vector and independent grade and
  reproduced ordinary deployments. The
  first audits expected identical action
  lists after sorting commutative operations,
  then compared the equal starting costs
  with the vocabulary's default costs.
  Compared canonical trees and used the
  original vocabulary for the equality check.
  Both stops preceded deployment.
* Registration `6c326e5e`. No timing, dev
  or locked test. In
  `checkpoints/learning-value-20261221/` see
  `d28ny-results.json`, `d28ny.log`,
  `d28nycanon.log`, `d28nycheck.log`,
  `d28ny-cells.log`, `launch/d28nygrid.py`,
  `launch/d28nycanon.py`, `launch/d28nycheck.py`.
  2026-12-30 Pacific.

## Before separating uneven support from an exploration bonus

With a fair independent coin for every request,
the expected squared difference in support
between the sides equals total support. Thus
the [unexpectedly competitive control](#favoring-even-demand-across-searches-did-not-help)
resembles giving a pattern credit for one
future use. That can change the selection
of rare long functions substantially.

* Keep the preceding folds, practice, ordering
  among selected entries, fit, audits and
  deployment. Reproduce ordinary pooling.
  Exclude the original random draw from the
  new estimate. Repeat uneven selection on
  independent random request splits using
  seeds 368061, 368071, 368081 and 368091
  plus fold, retaining partition sizes.
  Also try adding one to every pattern's
  support with no randomization. Keep only
  observed patterns. Use the true counts
  in fitting as before.
* Compare to a control that independently
  draws the support split for each pattern
  conditional on its total support. Use
  hypergeometric draws with the same margins
  and seeds as above. This preserves the
  marginal law and decouples patterns from
  the same requests. Measure turnover, single
  use, total shortening and call rates.
* I expect the single-use bonus to account
  for most of the original lead if the lead
  repeats. Test the deterministic bonus and
  the mean over fresh splits against pooling
  with the preceding thresholds. Credit
  splitting whole requests specifically only
  with a positive lower paired bound against
  independent noise as well. Combine seeds
  and budgets within source. Give each seed
  separately too. No dev, timing or locked
  test here. Prefix `d28oa`. 2026-12-30 Pacific.

## The split bonus behaves like independent noise

![Which part of the uneven selection matters](../reports/learning-value-20261221/credit-for-one-future-use.png)

**There is no clear benefit from splitting
whole histories.** On fresh draws the solve
rate led independent noise by just 0.02 points
[−0.28, +0.32]. Counting one extra use for
each pattern raised solves by 0.49 points
[−0.14, +1.10] over pooling and lost 0.35
[−1.64, +0.97] on 4+. Keep pooling.

| Choice | Solved | 4+ solved | Wrong | Shortening of practice | VM calls |
|---|---:|---:|---:|---:|---:|
| Pool | 76.94% | 63.97% | 18.14% | 15.99% | reference |
| Add one use | 77.42% | 63.62% | 17.78% | 16.10% | −0.20% |
| Prefer uneven use | 77.22% | 64.03% | 18.03% | 15.55% | −0.51% |
| Independent draws | 77.20% | 63.96% | 18.05% | 15.83% | −0.23% |

* Solves on fresh whole-request splits were
  77.64%, 77.11%, 77.06% and 77.06%.
  With independent hypergeometric draws for
  each pattern they were 77.28%, 77.03%,
  77.30% and 77.18%. The estimates exclude
  [the initial surprise](#favoring-even-demand-across-searches-did-not-help).
  Paired by generating source with draws
  and budgets averaged within request. The
  new difference from pooling is +0.28 points
  [−0.28, +0.84] for whole-request splits.
* With a deterministic bonus, 19.44% of
  selected definitions occurred in just
  one practice request. Such functions
  appeared in 1.52% of correct answers at
  100k and 1.45% at 200k, averaging folds
  equally. The total probability of any
  visible learned call among successes fell
  from 40.16% to 36.35% at 100k. All these
  calls still compete with the original
  operations. Check their actual contribution
  [by removing them](traced-retrieving-rare-functions.md#before-testing-whether-a-single-demonstration-paid-for-its-place).
* Reconstructed the ordinary control, checked
  prices, training memberships and grades.
  No timing, dev or test. Registration
  `02a5c220`. In `checkpoints/learning-value-20261221/`
  see `d28oa-results.json`, `d28oa.log`,
  `d28oa-cells.log` and `launch/d28oagrid.py`.
  2026-12-30 Pacific.
