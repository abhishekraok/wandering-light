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
