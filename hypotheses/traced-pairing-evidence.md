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

## Matched relations help predict short paths

| Observation added | Less action log loss | Less on length 4+ |
|---|---:|---:|
| Matched minus mismatched | +0.65% [0.39, 0.92] | +0.002% [−0.47, 0.47] |
| One shift | +0.19% | −0.26% |
| Aligned repeated | −0.01% | −0.41% |
| Mismatched alone | +0.25% | +0.23% |
| Contrast after random pairing | −0.56% | −0.58% |
| Contrast scaled by local spread | +0.09% | −1.05% |
| Replace spreads with mismatch rates | −0.21% | +0.04% |
| Description covariance | +0.24% | +0.19% |
| Covariance after random pairing | −0.06% | −0.10% |
| Product of means | +0.29% | +0.16% |

The primary fell short of the predicted 1%. Its overall gain
was positive in every fold and passed the 0.5% screen, but it
cleared the length 4+ check by a negligible amount. The original
fit reproduced exactly in every fold. Training vocabularies
were applied unchanged to held-out paths. See `d28c-loss.json`,
`d28ccost.log`, `launch/{d28basis,d28cf,d28cgrid}.py`.

## Before paying for contrasts in search

2026-12-28 Pacific. Compare the primary to the original,
repeating the observed features, adding mismatched rates
alone, and scrambling the pairing in the extra block.
Use the full 100k one-pass mining archive, a fresh fit per
method and the same solver as the [delay study](traced-pricing-by-intervention.md#the-original-prices-already-separate-useful-functions-on-tune).
Check the deployed extra features against the offline calculation.
Rotate three repeats at 10k and 100k on tune only, measure
the fit separately and median CPU and elapsed per deployment.
No extra search in training. Expect improved solves at 10k,
little difference at 100k, and a time cost.

Require at least half a point higher solve on average than
the original, no loss at either cap, positive at 4+ and
higher solve than all width controls on average to advance.
Also accept no solve loss with at least 5% faster deployment
on both clocks at both limits. Confirm any gain at covered cost
on excluded training sources before considering dev.
Report wrong and paired intervals as well. Prefix `d28d`.

## Predicting the actions better did not improve search

![What transferred from the matched examples](../reports/learning-value-20261221/pairing-evidence.png)

**Keep the original representation.** On tune the primary
contrast reduced 10k solves from 71.82% to 71.48%, a change
of −0.34 points [−1.10, 0.00]. It tied 100k at 74.91%,
0.00 [−1.02, 1.00], with 5.14% more CPU and 3.81% more elapsed
in deployment. Length 4+ stayed flat at both limits. Wrong
rose from 15.81% to 16.15% at 10k and stayed at 17.87%
at 100k. The mismatched block on its own had the best 100k
point estimate, +0.69 [−0.66, 2.08], yet averaged less than
half a point, and cost more. The primary fit took 5.33 CPU
seconds and 5.64 elapsed vs 4.38 and 4.67 originally. No
larger search or dev comparison warranted.

Deployment and offline features agreed to rounding error.
The original prices and weights reproduced exactly, all
decisions repeated, and regrading agreed throughout.
The intervals are paired 95% resampling source solutions.
See `d28d-fit.json`, `d28d10-effects.json`,
`d28d100-effects.json`, `d28d{10,100}-data.json`,
`audit-d28d{10,100}{0,1,2}.json` and
`launch/{d28dentry,d28dgrid,d28read,plot-pairing-evidence}.py`.
2026-12-28 Pacific.
