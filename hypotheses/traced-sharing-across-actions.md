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
