# Can a solver use a policy for a different programming language?

## Before transferring anonymous advice across machines

An earlier [transfer of feature directions](traced-learning-a-basis.md#a-stack-basis-predicts-typed-actions-better-than-input-pca)
required the recipient to train its own model.
[Relative forecasts](learning-names-from-its-own-solutions.md#before-transferring-evidence-relative-to-an-existing-solver)
suggest a different route. Give a new solver a
black box that returns a vector of probabilities
on each request. The coordinates could describe
any useful skills of a second machine. Learn what
they mean for the local solver from its own
actions. No matching operations, type information,
native training answers or additional tests.

* Train the donor on its own ungraded programs
  in typed Python from the first order of the
  [two discovery streams](traced-learning-a-basis.md#before-transferring-a-basis-to-a-different-programming-language).
  Fit primitive occurrence counts with the usual
  prior, scale floor 0.25 and PCG with penalty 16.
  Share only the anonymous relations of inputs
  and outputs. Drop language-specific types.
  Apply the same learned map on stack examples
  without refitting or seeing other requests.
* Use the [short memory study](learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling)
  blocks of excluded stack training sources.
  Use the shuffled order first and test the
  grouped order separately. Reset each block
  and search limit. Use standard fixed stack
  prices with lifted calls and the ordinary
  10% join allowance, with no learned library.
* Start with a uniform native distribution for
  each donor coordinate. After a submission,
  assign each native call one unit of credit
  divided among donor coordinates according
  to their forecast times the current probability
  of that native call given the coordinate.
  Update once per request with no grade. For
  future requests, translate both the donor
  forecast and its training prior through the
  table. Multiply native probabilities by their
  ratio, renormalize and apply the corresponding
  change to native prices as before.
* For each donor compare to permuting whole
  action targets across its training inputs,
  and to independently permuting the feature
  rows of its fitted weight matrix. Use seed
  441179. Also compare to using the shared
  features directly as coordinates. Use positive
  and negative parts of the standardized features
  of the first donor, normalized after adding
  one to each part, with a uniform reference.
  Include the original stack solver. Freeze
  before grading, reconstruct all updates and
  independently compare the probability assigned
  to the frozen solver's actions while observing
  only that solver's earlier submissions.
* Primary comparison averages the two donor
  histories on shuffled requests. Expect one
  point over the original solver at 10k, with
  positive block-paired 95% lower bounds against
  fixed and each matched permutation, no loss
  on 4+ or at 100k, at most 0.5 more points
  wrong and no more executions. Check transfer
  to the other order. Require an advantage
  over the feature control to recommend using
  learned advice. This is a mechanism test.
  Donor training, fitting and online updates
  are outside the attempt limit. No timing,
  dev or locked test. Prefix `d28vp`,
  2026-12-30 Pacific.

## Before matching the concentration of the advice

The anonymous donor forecasts may be useful
simply because they are more concentrated.
Even permuted training targets changed
the solver's work, whereas a direct feature
control rarely changed a price. Compare
which coordinates get activated while
holding the full distribution of probabilities
fixed within each request.

* Return to the shuffled stack streams, at
  10k and 100k. Use the same two policies and
  online updates. Keep the original rule for
  comparison. Use a uniform reference across
  donor coordinates in the main comparison.
  This removes any cost for assigning a
  particular meaning to a different coordinate.
  When all names are equally likely there is
  no price change.
* Keep the sorted donor probabilities for
  every request in every matched control.
  Assign them in rank order according to the
  policy trained with shuffled targets, the
  policy with permuted weight rows, and
  independent Gaussian projections of the
  same standardized input. Add a control
  that draws fresh random rankings on every
  request with no consistent mapping. Use
  seed 804115. Compare to preserving the
  learned ranks and replacing probabilities
  with a uniform distribution on the top
  eight features. Apply the same independent
  prediction test as before.
* At 10k expect the learned rankings with a
  uniform reference to gain at least half
  a point over fixed and the consistent
  random projection, with positive block-paired
  95% lower bounds, no more executions than
  fixed, no loss on 4+, and gains over both
  matched permutations. Require a positive
  lower bound against all consistent controls
  to attribute the difference to the policy's
  training. For adoption also require no loss
  overall or at 4+ at 100k and no more than
  0.5 points more wrong than fixed at either
  limit. Check each price, update, previous
  answer and grade. No dev, timing or locked
  test. Prefix `d28vq`, 2026-12-30 Pacific.
