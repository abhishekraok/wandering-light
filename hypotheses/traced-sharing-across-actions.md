# Can a solver infer how to use an operation from what it does?

## Before comparing action models, 2026-12-25 Pacific

[The stream learner](traced-stream-statistics.md) generalizes
to new problems. Its output weights for each action are
learned independently. A rare action gets a conditional
prediction close to its marginal frequency, even when
a familiar action has very similar effects.
[Action representations](https://proceedings.mlr.press/v97/chandak19a.html)
suggest transferring information between actions. Reuse
[exploration of the machine](traced-learning-without-requests.md)
to learn this similarity when compiling prices. No new
questions or execution at inference.

* For operations with matching argument types, generate
  common operand panels from the machine itself. Use
  seed 0, 32 bindings per operation where possible. Try
  similarity of outcomes by exact equality on these
  inputs, and **properties** of the transformation such
  as retaining an input, changing sizes or changing
  values. The latter includes the summaries used by the
  existing question encoder, a source of domain knowledge.
  Compare sharing only by type signature and permuting
  descriptors within signature. Keep ordinary global
  shrinkage as a control.
* Let each action have a vector of effects. Use the
  known actions to predict the mean request features of
  a related action. Fit a linear map by ridge regression
  from standardized effects to normalized request means,
  weighted by occurrence count. Scale to unit mean
  squared effect norm, penalty 16. Leave the target
  action out of its own fit. Check the analytic formula
  against separate fits. Use the prediction as the
  shrinkage target in the original price model, with
  the same 16 pseudo-observations. Keep marginal prices
  unchanged. Try full and half strength, and shrinkage
  alone with mass 4, 8, 32 and 64. Share across the
  original actions only. New library items keep their
  ordinary estimates.
* First predict the operations in the next doubling
  batch from the ungraded forward learner's past
  submissions. Use the verified paths of the corrected
  forward learner in that order as common prediction
  targets, with learned functions expanded to their base
  steps. Average negative log likelihood by occurrence
  over the base vocabulary, ignoring reads. Use orders
  0, 1 and 2. Repeat from the corrected learner's own
  prior history as a diagnostic. Report separately on
  actions absent or seen at most four times. This
  selects for predicting a particular solver's actions
  and could underestimate innovation.
* Predict that sharing by properties improves on signatures
  alone, shuffling and the original for rare actions.
  Continue to live search if any sharing method lowers
  overall log loss by 1% or rare loss by 3% without an
  overall regression, relative to the ordinary fit. Compare
  to changes in global shrinkage. If nothing distinguishes
  the effects from type alone, carry the simpler method.
  Check generalization to another panel seed before
  crediting effects.
* In a live test compare learning and deploying the new
  price rule to the old learner on the same streams.
  Include exploration, training and deployment. Use
  10k and 50k on tune with learned backward steps, then
  refits on excluded groups for a one-point gain with
  higher 4+ and at most half a point lost at the other
  budget, or a 10% saving on both clocks without solve
  loss. Give cheaper controls 25%, 50%, 100% more attempts
  then double to cover CPU and elapsed. Require positive
  lower paired 95% bound by group and better 4+ at covered
  cost before dev. No tune, dev or locked-test training.

Private artifacts under `checkpoints/learning-value-20261221/`
in the main checkout.

## Forecasting rare operations, 2026-12-25 Pacific

![Log loss by type of evidence shared](../reports/learning-value-20261221/borrow-effects.png)

**The machine can supply useful priors for actions with
little or no experience.** Sharing by properties of the
transformations lowers log loss by 6.25% for rare actions.
The drops are 6.05%, 5.77% and 6.94% in the different
orders. Using another seed for generating examples gives
5.94%. The improvement in predicting never-used actions
also survives. In absolute terms most such actions still
rank poorly.

| Decrease in log loss | Overall | Rare | Unseen | 4+ | Rare, fresh panel |
|---|---:|---:|---:|---:|---:|
| Signature | 0.37% | 2.52% | 4.18% | −0.19% | 2.32% |
| Equal outcomes | 0.57% | 1.88% | 3.35% | 0.45% | 1.76% |
| Properties | 1.87% | 6.25% | 7.42% | 1.09% | 5.94% |
| Properties, half strength | 1.44% | 3.60% | 4.10% | 1.08% | 3.45% |
| Properties permuted within signature | 0.37% | 1.50% | 1.71% | −0.21% | 1.85% |

The history uses ungraded submissions. The effect on
overall log loss is positive in every order. Changing
only the original shrinkage mass to 4, 8, 32 or 64
**increases** overall loss by 14.94%, 3.42%, 2.55% or
7.80% respectively. With a corrected history sharing
properties still helps, by 2.18% overall and 6.25% on
rare operations. The same changes using fresh panels
are 2.05% and 6.02%. Rarity means no more than four
uses in the history. Signatures include result type
inferred by execution, so that control can also change
with the seed.

All training digests reproduced. Removing the target
action's statistics by a rank-one update agrees with
brute force and zero transfer reproduces the original
weights. These are forecasts on paths found by the
original solver. Better forecasts could prioritize
the wrong computations. Follow through on live testing.

See `launch/{action_study.py,action_features.py,related_actions.py,test_action_features.py,test_related_actions.py,plot-borrow-effects.py}`,
`aks{0,1}.{json,time,log}`. The diagnostics ran on
separate cores. Their timing does not establish the
cost of a live learner.

### What the solver needs to know about actions

The properties mix general observations with the ordinary
stack question encoder. Separate structural effects alone
(validity, type, constant, identity and size relations),
that encoder alone, and their combination. Compare using
only the most generic observations by dropping tests for
specific literals. Also use probes drawn from the machine
itself. After each effect apply other operations where
possible. Retain success, identity or collisions of their
outputs, with no handwritten features about numbers or
lists. This asks whether operations have similar uses if
they support similar further computations. Use the same
forecast criterion and fresh seed before considering a
simpler method in the live comparison. Include a within-type
shuffle. Keep the full property rule as primary.

For live search start with order 0 and the ungraded
forward stream. Compare full and half transfer, signature
alone, shuffling within signature and a freshly timed
ordinary learner. Train and deploy each version. Include
the cost of deriving descriptors, use only past
submissions, and leave the prices of learned functions
unchanged. Check the budgets and grades from the stream
as well as tune. For an arm passing the live screen,
repeat across orders and with the corrected learner.
If the final policy falls short, also examine first
encounters during practice, where evidence is scarcest.
Keep these objectives separate.

## What the effects add, 2026-12-25 Pacific

**The existing question encoder accounts for most of the
improvement.** Applied to an operation's own examples it
lowers log loss 6.16% for rare operations, compared with
6.25% for the whole feature set. Simple observations of
type, identity, constant behavior and relative size retain
a smaller effect. That version avoids the special numerical
and list comparisons on the **action** side. It still uses
the existing encoder to represent requests.

| Effects | Overall | Rare | Rare shuffled | Rare, new seed | Unseen, new seed |
|---|---:|---:|---:|---:|---:|
| Structural with literals | 0.96% | 3.72% | 1.37% | 3.55% | 4.37% |
| Structural without literals | 1.04% | 3.58% | 1.55% | 3.41% | 4.02% |
| Question encoder | 1.82% | 6.16% | 1.44% | 5.85% | 7.09% |
| Further applications | 0.63% | 3.17% | 0.26% | 2.63% | 3.68% |
| Structural and further | 0.92% | 3.47% | 0.52% | 3.04% | 4.01% |

Cells show relative reductions in prediction loss using
the ungraded history. Structural features without literals
drop direct tests for zero, one and empty lists. Further
applications summarize success, identity, recovery of
an argument and frequency of equal outputs when applying
each compatible unary operation to a result. This costs
extra executions for a smaller effect. Keep the full and
half rules, the question encoder alone, structural effects
without literals, the signature, within-type shuffle and
the original learner for live testing. The forecast
comparison reuses the original labels on every row.
See `launch/{action_effects.py,action_pilot.py}`,
`akp{0,1}.{json,time,log}`.

### A simpler way to share

The encoder alone suggests using the feature vector from
each operation's own examples as a prior request for it.
Does this need any fitted mapping? Before trying it live,
compare that vector, normalized as a request, to the
fitted prior. Also center and scale across actions to
reduce the effect of distribution shift. Try the original
mass with strengths 1, 0.5, 0.25 and 0.125. Compare with
and without dividing out the fraction of usable calls.
Use the same training prediction screen and seeds. Require
forecasts competitive with the fitted mapping on both
rare and all operations to justify a direct version.

## Treating an action as a request fails

**Keep the fitted mapping.** Even the best direct prior in
the registered range raises log loss 13.58% overall, 24.14%
on rare and 29.35% on unseen actions. The best one centers
and scales across operations, retains weighting by usable
calls and takes the smallest tested strength, one eighth.
A fresh panel gives increases of 12.85%, 21.67% and 27.31%.
Both results use an ungraded history. The fitted mapping
with the same encoder reduces loss 1.82% and 1.75% overall.
Dropping the mapping would assume that problems solved by
applying a function *somewhere* resemble the primitive task
of replicating that function on a small synthetic input.
Scale mismatch alone could hurt this variant. No live
direct-prior comparison. See `launch/action_direct.py` and
`akd{0,1}.{json,time,log}`.

## Before using a common representation on two machines

It was enough to describe each operation **as a question**
with the existing question encoder, then learn the mapping
from those descriptions to requests. That encoder includes
specific tests for list and integer relations. Try
[anonymous comparisons](traced-relational-transfer.md)
for both sides. They require only aligned examples, sizes of
nested collections and equality between leaves. The same
estimator can also work on [a typed chain search](search-learning-across-machines.md)
with a different runtime and vocabulary. This is a test of
the method on other machines. Learn from scratch on each.

* Keep the same prequential forecast on traced training
  groups. Compare anonymous effects with ordinary request
  features, then with anonymous request features too.
  Probe with the previous operand seeds. No known
  transformations on literals without arguments. Give
  them either just a signature or zero relation features.
  Match the models with no transfer, type-only transfer
  and a within-type permutation. Compare relative to the
  ordinary independent model in each representation.
* Use the typed [verified inverse streams](learning-to-undo-search.md#replaying-at-the-meeting-point)
  on the discovery split with both sets of goals, orders
  0, 1 and 2, 1024 calls. The stream sees types and
  anonymous relations. Use the first 12.5% of starts,
  already processed before the first update, to give
  each operation some compatible operands. No reference
  goals needed for that step. For every input type
  try up to four starts in arrival order. Record mean
  relation features of the resulting transformation
  weighted by the proportion of successful calls. Give
  unobserved types no effect estimate. Compare to using
  declared signatures alone, combining them with effects,
  permuting the effects within types and the original
  independent estimates. Report forecasting for the next
  batch at each update, using the logged solutions and
  checking each original model digest. Rare and never-used
  actions supplied by the original searches may be poorly
  represented. Report their share of labels.
* Use full or half strength and the original penalty,
  mass and smoothing. Pursue a live test on a machine if
  the forecasts improve 1% overall or 3% for rare actions
  without an overall regression. Require the result on
  both typed goal sets or both stack probes for transfer
  of the forecast. Only credit the features if better
  than types and shuffling. The typed live screen requires
  at least one point higher solve and positive effect on
  4+ using the first order, or 10% less CPU and elapsed
  with no loss. Charge also the additional work to obtain
  descriptors. Repeat with the remaining orders, controls
  and coverage checks for a survivor. Keep the earlier
  stack criteria. No data from one machine to another
  and no dev or locked test.

## Which typed predictions matter for a decision?

The type-only descriptor clears the forecast threshold for both
sets of goals. Before interpreting a large rare action gain,
renormalize each model over actions with the demonstrated
input type, then over the exact input and output types of each
demonstrated step. The former approximates a choice at a forward
node. The latter tests discrimination within one signature. A
backward node gets the analogous output-only comparison. None
of these diagnostics captures how the solver ranks paths through
different nodes. A gain only over the whole vocabulary would
suggest most transfer repeats a known constraint. Keep the
live test either way.

## Transferring the method to a different machine

**The useful description differs on the two machines.** For
the stack, probing what operations do still works with just
anonymous comparisons. The original features for the request
plus anonymous effects cut overall loss 1.54% and rare action
loss 5.50%. With signatures too, the reductions are 1.65% and
5.69%. Shuffling effects within signature leaves just 0.36%
and 1.84%. With both sides anonymous, sharing signatures and
effects cuts loss 2.38% and 5.86% over independent anonymous
prices. That still leaves 4.36% higher overall loss than
independent prices on the original features. A fresh probe
seed gives reductions of 1.46% and 5.38% with the ordinary
request representation, 2.25% and 5.65% with anonymous requests.

For the typed machine, declared types already predict the
right request distribution well. On original and changed goals,
rare operations supply 18.44% and 18.72% of labels. Previously
unseen ones supply 1.89% and 2.37%. All original model digests
match on replay. These are relative loss reductions over the
next batch, averaged over orders before taking ratios.

| Action descriptor | Original | Rare | Changed | Rare |
|---|---:|---:|---:|---:|
| Inputs and outputs by type | 7.62% | 21.64% | 6.96% | 23.65% |
| Anonymous effects | 3.76% | 10.50% | 3.48% | 10.30% |
| Both | 6.88% | 15.97% | 6.53% | 16.52% |
| Both, effects shuffled within type | 6.40% | 14.33% | 6.07% | 15.20% |

![Forecast after filtering](../reports/learning-value-20261221/typed-forecasts.png)

Even among operations accepting the same input type, the
signature model cuts rare label loss 17.88% and 19.42%. Fix
both types and it still cuts 10.96% and 11.70%. An operation
with less evidence borrows more from its peers, so even
identical descriptors can change the ranking within a type.
The search also orders partial programs at different types.
Only a live comparison measures whether these forecasts help.

See `checkpoints/learning-value-20261221/`,
`launch/{anonymous_effects,typed_transfer,typed_narrow}.py`,
`akt{0,1}.json`, `typet.json` and
`typen-{input,output,both}.json`.

## Sharing while learning ungraded

![First use and transfer](../reports/learning-value-20261221/action-transfer.png)

**The effect appears largest during learning.** On the
first presentation order, borrowing half as much as the
original proposal gives +1.61 points [0.88, 2.38] during
practice. At 4+ it moves from 44.52% to 47.61%. This is
a frozen learner per batch with no grade for learning.
Grading still runs for measuring results. Both learners
start from equal prices, with no backward steps in practice.
Keep the learned backward rules at deployment. Check the
final frozen policy separately, since selecting better
submissions now can change the training of later versions.

| Prior | First try 50k | CPU | Elapsed | Tune 10k | Tune 50k |
|---|---:|---:|---:|---:|---:|
| Independent | 64.49% | base | base | 68.04% | 73.54% |
| Signature | 64.83% | −0.44% | +2.84% | 69.07% | 73.20% |
| Structural | 65.51% | −0.63% | +2.57% | 69.07% | 73.20% |
| Request encoder | 65.90% | +0.53% | +3.94% | 68.04% | 72.51% |
| Both, full | 65.95% | +0.57% | +3.57% | 68.04% | 72.16% |
| Both, half | 66.10% | −1.09% | +2.67% | 69.07% | 73.20% |
| Both, shuffled | 64.98% | +0.02% | +3.44% | 67.35% | 71.13% |

Here CPU and elapsed include the whole practice job and
probes. There is no fixed-compute claim. On tune the
half-weight change at 10k is +1.03 [−0.69, 2.85] with
+3.54 on 4+. At 50k it is −0.34 [−1.83, 1.07].
The signature and structural variants have the same
overall changes and also pass. Replay of stream order,
learning state, outputs and independent grades agrees.
See `launch/{action-live-ak.sh,action_live.py,akread.py}`,
`ak-summary.json` and `audit-ak0*.json`.

### Follow-up on unseen orderings

Repeat half, signature and structural against stock in
the remaining presentation orders and all orders of
forward practice with correction. In the ungraded run
also take full strength and the within-signature shuffle
through both orders. Check the first and second halves
of practice separately. Predict more improvement on the
first half. Treat the three orders of each source as a
unit. For any primary candidate passing the original
solve criterion on the pooled deployment comparison,
test costs on excluded folds. For a positive lower bound
on ungraded first tries and improved 4+, test whether a
baseline with more attempts can catch up while paying
for every probe and update. Do not transfer an online
conclusion to frozen deployment.

## What if the learner sees only anonymous comparisons?

On the first ungraded stream the same split between practice
and deployment recurs. The effects of operations can be
observed without a dedicated question encoder. For the final
two rows the **questions themselves** also use only type,
equality and structure. Each baseline uses the indicated
question representation, without sharing. Only the
original order was tried.

| Questions | Sharing | First try | 4+ | Frozen 10k | Frozen 50k |
|---|---|---:|---:|---:|---:|
| Original | None | 64.49% | 44.52% | 68.04% | 73.54% |
| Original | Anonymous effects | 65.76% | 47.75% | 68.38% | 71.13% |
| Original | Effects and types | 65.90% | 47.47% | 69.07% | 71.82% |
| Original | Shuffled | 64.88% | 45.65% | 68.38% | 73.20% |
| Anonymous | None | 63.81% | 43.68% | 69.07% | 73.20% |
| Anonymous | Anonymous effects | 64.98% | 44.94% | 68.04% | 71.13% |

With anonymous effects alone the online gain is +1.27
points [0.43, 2.11] with the original encoder and +1.17
[0.30, 2.03] with anonymous comparisons. Neither passes
the frozen solve criterion. See `launch/{at_live.py,atread.py}`,
`{atu,atr}-summary.json` and `audit-{atu,atr}0*.json`.

## Can the learner stop borrowing after practice?

The first-try and deployment results mix two effects.
Sharing may improve the experiences collected in a
stream and still hurt the final predictor on a fixed
set of experiences. Equally, fitting on the learner's
own guesses may reinforce bad habits. Separate **which
paths are kept** from **how to fit the final weights**.

* Use the live ungraded searches above without requesting
  any new grades. For the original feature space replay
  the stream using each actual trajectory. Hold the
  trajectory and its induced library fixed, then apply
  the previous estimator, or borrow across operations
  only in this last estimate. Use the original half
  weight as primary and full weight and type-only for
  diagnosis. Also check independent deployment of the
  paths found with anonymous effects in the original
  representation on order zero. For a given history
  keep the priors, scales and learned function parameters
  fixed. Verify reproduction of original arrays and
  outcomes before comparing changed ones.
* Predict independent deployment on trajectories learned
  with sharing retains most of the first-try benefit and
  gives better frozen 50k scores than keeping sharing on.
  Check whether the extra fits in practice passed an
  independent grade more or less often than fits already
  available to both learners. This is a diagnosis of
  training, never a weight or filter. Repeat half-weight
  comparisons over all presentation orders regardless
  of the first result. Use 10k and 50k on tune, all
  original budgets and the same criteria for a survivor,
  requiring a point over no sharing, better 4+ and at
  most half a point lost at the other cap. Training costs
  in any confirmation must come from running the exact
  update rule, not from replay. No dev or locked test.

## More accurate predictions rarely change which typed requests get solved

[Typed first encounters, 2026-12-26 Pacific](../reports/learning-value-20261221/typed-practice.png)

**Type and effect sharing miss the live threshold.**
The solver searches for a chain of typed operations from
the input to the goal, with the same learned backward
operations as before. Compare all estimates to the independent learner
with that same search, within each goal stream. These
are paired first-encounter scores with the first order.

| Information shared | Original | 4+ | Changed | 4+ |
|---|---:|---:|---:|---:|
| None | 51.54% | 24.69% | 50.48% | 23.92% |
| Types | 51.60% | 24.43% | 50.48% | 23.67% |
| Effects | 51.65% | 24.77% | 50.59% | 23.84% |
| Both | 51.60% | 24.60% | 51.12% | 24.67% |
| Both, shuffle effects within type | 51.65% | 24.85% | 50.53% | 23.84% |

On changed goals the strongest result is +0.64 points
[0.00, 1.28], with 1.96% less CPU and 3.10% less elapsed.
On original goals the same policy changes the number of
attempts on 35.64% of requests but recovers only 0.96%
and loses 0.90%. It saves 0.82% CPU with 0.35% more
elapsed. Changing the order of search often changes its
cost, but a better forecast of which actions will be used
has little effect on whether the search succeeds. Half
strength and the remaining shuffles also miss both the
solve and timing targets. No second order required.

Cold replay verified every solution. The original learned
inverse control matched the earlier paths and work.
Timers include probes and learning. The work comparison
also includes the extra operation calls to infer effects.
See `launch/{typed-policy-ty.sh,typed_live.py,tycheck.py,tyswitch.py}`,
`ty{1,2}-live.json`, `ty{1,2}-0-*.monotonic.json`
and `ty-switch.json`.

## Sharing helps while learning, 2026-12-26 Pacific

[First encounters over the three presentation orders](../reports/learning-value-20261221/sharing-orders.png)

**The improvement appears later than expected.** Borrowing
from actions with similar effects at half strength raises
the online solve rate from 64.49% to 65.51%, +1.02 points
[0.62, 1.45]. It improves each order by +1.61, +0.24 and
+1.22 points. The first half gains 0.65 [0.10, 1.23], the
second 1.40 [0.83, 1.98]. All learners search forward at
50k during practice and imitate submitted answers without
seeing grades. Intervals are paired by source across orders.

| Share by | Online | 4+ | CPU change | Elapsed change | Frozen 10k | Frozen 50k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nothing | 64.49% | 44.43% | — | — | 68.16% | 72.74% |
| Effects, half | 65.51% | 45.93% | −0.92% | +2.61% | 69.07% | 72.28% |
| Effects, full | 65.69% | 46.30% | −0.77% | +1.42% | 68.96% | 71.94% |
| Structure only | 64.98% | 45.51% | −0.99% | +2.02% | 68.84% | 72.39% |
| Signature only | 64.51% | 45.51% | −0.27% | +3.22% | 68.50% | 72.16% |
| Within-signature shuffle | 64.93% | 45.22% | +0.19% | +3.51% | 68.27% | 71.94% |

With half strength, 1.62% of requests get an answer where
the independent learner found none. These extra fits are
77.00% correct vs 82.94% when both submitted a fit. Losing
a previously available fit costs a correct answer on 0.32%
of all requests. The final student gets the same backward
rules as the independent control on tune. The gain at 10k
is +0.92 points [−0.32, 2.25] and changes to −0.46
[−1.53, 0.57] at 50k. No frozen policy clears the gate.

Probe, price and library replay matched each stored estimate
and audits agreed with every grade. See
`launch/{borrow-ak1.sh,borrow-ak2.sh,akread.py,axonline.py}`,
`akall.json`, `ax-early.json` and `audit-ak{0,1,2}*.json`.

### Before buying more attempts for the independent learner

Freshly measure independent prices and sharing at half and
full strength and with structural effects. Retain shuffled
effects to test whether the alignment matters. Use each
training order and rotate timing order. Require the same
search paths as before. Compare the median of total CPU
and elapsed per order, including probes and updates. Give
the independent learner 25%, 50%, 100% extra attempts and
then double until both bills are covered. Treat the first
point exceeding both costs as a conservative control. To
resolve close budgets, estimate a mixture of neighboring
caps within the same allowance for the independent learner.
A gain requires a positive lower bound by source and higher
4+ accuracy. Quote actual and expected costs separately.
This checks first submissions only. No frozen conclusions
from this comparison.

## The independent learner catches up with longer search

![How sharing compares with buying more attempts](../reports/learning-value-20261221/sharing-cost.png)

**The advantage survives pricing in expectation. It does
not clear the conservative comparison.** At 50k, fresh
timings for half strength give 0.17% lower CPU and 0.93%
higher elapsed vs independent. The learner at full strength
uses 0.43% less CPU and 1.28% more elapsed. Both improve
on the within-signature shuffle. The changes are +0.58
points [0.15, 1.03] and +0.76 [0.33, 1.21].

* At the median cost of a 62.5k search with independent
  prices both clocks cover each shared rule. It reaches
  65.40% vs 65.51% half and 65.69% full. The changes are
  +0.11 points [−0.27, 0.51] and +0.29 [−0.15, 0.75].
  For half strength that control costs 8.73% more CPU
  and 2.20% more elapsed.
* In expectation over orders and both clocks, an
  independent learner can spend the half-strength budget
  on 62.5k with probability 4.83% and 50k otherwise.
  This gives 64.53%, leaving +0.98 points [0.59, 1.39]
  for sharing, +1.43 [0.68, 2.22] at 4+. The corresponding
  advantage for full strength is +1.18 [0.74, 1.65].
  Requiring affordability in every order changes the
  first difference to +1.07 [0.68, 1.49]. Those are
  estimates conditional on the observed costs.

The fresh 50k runs matched the original searches and
weights exactly. All independent regrades agreed. Continue
to distinguish first answers from the final frozen policy.
See `launch/{sharing-cost-akc.sh,akc.py,akcheck.py,lottery.py}`,
`akc-prices.json`, `akc-verified.json` and `audit-akc*.json`.

## Sharing helps corrections more than the final solver

**Keep separate scores for first answers, corrections
and generalization.** Half-strength sharing gives more
successful practice programs with feedback, especially
in the first half of the stream. The final solver misses
the predeclared 10k and 50k criteria on tune.

| Sharing | First answer | After correction | 4+ after correction | Frozen 10k | Frozen 50k |
|---|---:|---:|---:|---:|---:|
| None | 65.16% | 72.17% | 51.26% | 69.53% | 73.88% |
| Effects, half | 65.43% | 72.84% | 52.76% | 69.76% | 73.20% |
| Structure | 65.32% | 72.58% | 52.67% | 69.53% | 73.08% |
| Signature | 65.12% | 72.53% | 52.01% | 69.64% | 73.31% |

The half-strength effect on corrected answers is +0.67
points [0.34, 1.02], with +0.91 [0.40, 1.44] in the
first half and +0.42 [0.03, 0.83] later. First answers
gain +0.28 [−0.05, 0.62], +0.45 and +0.10 respectively
by half. On tune the change is +0.23 [−1.30, 1.76] at
10k and −0.69 [−1.69, 0.12] at 50k. The 50k job uses
2.64% more CPU and 3.03% more elapsed. These compare
the same caps, with 95% intervals paired by source.

The model saw external feedback only after its first
answer. Verified regrades before and after correction,
reconstructed every final estimate and checked the
baseline against earlier deployments. See
`launch/{borrow-akr0.sh,borrow-akr1.sh,borrow-akr2.sh,akread.py,akrearly.py}`,
`akrall.json`, `akr-period.json` and `audit-akr*.json`.
2026-12-26 Pacific.

## Turning off sharing after practice does not recover the gain

![Accurate practice and worse transfer with shared evidence](../reports/learning-value-20261221/sharing-after-practice.png)

**The extra ungraded practice solutions alone do not
teach a better solver.** Replaying the half-strength
experience and using an independent final estimate
scores 0.80 points below keeping sharing at 10k
[−1.71, 0.00] and 0.69 below at 50k [−1.58, 0.11].
This is the opposite direction to the prediction.
Neither comparison establishes an improvement.
On the independent learner's experience, sharing only
at the end adds 0.23 [−0.63, 1.28] at 10k and loses
0.34 [−0.77, 0.00] at 50k.

| Use half-strength sharing | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Never | 68.16% | 53.10% | 72.74% | 63.72% |
| When learning only | 68.27% | 54.87% | 71.59% | 62.24% |
| When exporting only | 68.38% | 53.98% | 72.39% | 63.13% |
| Throughout | 69.07% | 56.34% | 72.28% | 63.42% |

At 50k in order zero, independent deployment of
experiences from full strength reached 72.16%, from
types alone 73.20% and from anonymous effects 71.82%,
against 73.54% with no sharing. Using both anonymous
effects and types during practice gave 72.16%.
No rule warrants a costed follow-up. Only the final
fit changed on each history. These comparisons use
ungraded trajectories and the same two-way deployment.
Each original estimate and search path reproduced.

The initial replay missed an intermediate library
refresh. Replaying the refreshes fixed the path error.
The generic checker expected a common vocabulary even
across training histories. Checked vocabulary within
each history and against the saved fit instead. On
restart the compiler cache lacked the probe engine.
Restored the probe build and verified the partial
estimate before proceeding. No incomplete grades.
See `launch/{axprep.py,axreplay.py,axverify.py,axpool.py,plot-sharing-after-practice.py}`,
`ax0-{prep,stage}.log`, `ax0t10-{proof,confirm}.log`,
`ax1-{prep,continue}.log`, `ax*-parity.json`,
`audit-ax*t*.json` and `ax-results.json`. 2026-12-26 Pacific.
