# Can a search policy learn which example relations are surprising?

## Before comparing real and broken pairs

An output might be shorter than an input for every example.
If this is also true after mixing up their pairing, it tells us
something about the two collections but less about how they
correspond. Try to identify **what depends on the pairing**.
The idea comes from contrasting a joint observation with
[independent draws from the same marginals](https://arxiv.org/abs/1801.04062).
Here the reference distribution is local to one request. There
is no mutual information estimator or extra search for labels.

[Changing the examples](traced-consistent-views.md)
controlled sensitivity to resampling. [Shifted targets](traced-learning-from-partial-solutions.md)
discounted chance partial matches in a search prefix. Try
learning the *first* price from deviations before any search.
Use only visible examples, exactly the same solutions, inventions
and learner, and no new tests for specific operations.

* Start with the verified one-pass practice and its training
  source folds, `tlu0` and `tlv0`. Refit the original log-linear
  model on the same inputs. Reproduce the old fit first.
  The target on excluded mining sources is the successful plain
  100k practice path compressed with the training vocabulary
  alone. Report pooled action log loss, separately 4+, with
  paired 95% intervals over program sources. This is an
  offline check of representation. It conditions on obtaining
  a solution and cannot establish a search or timing advantage.
* Primary feature block. For each of the existing input vs
  output relations, summarize over arguments by mean and max,
  then subtract its mean on **all mismatched example pairs**
  in that request from its observed mean. Zero for a singleton.
  Concatenate this change to the original observations. Compare
  one cyclic shift, duplicating the aligned block, appending
  the mismatched block alone and reversing the pairing before
  taking a contrast (randomly permute outputs with seed 28123).
  Also compare whitening differences by their local standard deviation (floor 0.1),
  and using only the matched vs mismatched rates for these
  relations in place of their original means and spreads.
* A second way to ask this question uses no comparison
  predicates. Take the covariance of the existing descriptions
  of each input with descriptions of the output across examples.
  Average over arguments and divide the block by the square root
  of its width relative to the relation block after standardizing.
  Compare with an equal-size product of the corresponding means
  and a scrambled pairing. Use the original regularization for
  all arms. Test whether it matters which pairs go together,
  beyond just adding more parameters.
* Expect at least 1% less loss for the primary contrast vs
  original and a gain over duplication. Advance the primary,
  or else the best relative loss across overall and 4+, with
  at least 0.5% lower pooled loss, lower 4+ loss and an edge
  over scrambling and the corresponding width control to
  training tune. Otherwise stop before live search. Even a
  positive diagnostic needs a benefit with the added inference
  and training work charged. No dev or test. Evidence under
  `checkpoints/learning-value-20261221/` in the main checkout,
  prefix `d28c`. 2026-12-28 Pacific.
