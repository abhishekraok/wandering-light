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

## Advice from Python helps short stack searches

![Unaligned Python policies and controls on stack](../reports/learning-value-20261221/python-advice-for-stack-search.png)

**The stack solver learned to use the advice.**
Its only link to Python was a shared description
of the examples and a vector of probabilities.
At 10k with shuffled requests, solves gained
1.19 points [0.30, 2.12] over fixed, 0.73
[0.03, 1.45] over permuted Python solutions
and 1.10 [0.15, 2.06] over permuting the
feature weights. But wrong answers rose
0.85 points [0.26, 1.45]. The gain was
uncertain at 100k and the longer programs
lost ground there. Keep the distinction
between evidence of transfer and readiness
for deployment.

| Advice | Solve 10k | 4+ at 10k | Wrong 10k | Solve 100k | 4+ at 100k | Wrong 100k | Executions vs fixed at 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| No advice | 60.20% | 35.96% | 14.52% | 69.80% | 51.83% | 18.36% | 100.00% |
| Python policy | 61.40% | 38.34% | 15.37% | 70.31% | 51.33% | 19.17% | 96.45% |
| Shuffled training solutions | 60.67% | 36.52% | 14.64% | 69.85% | 51.62% | 18.63% | 99.01% |
| Permuted weight rows | 60.30% | 36.31% | 14.73% | 70.07% | 51.54% | 18.29% | 96.82% |
| Direct features | 60.20% | 35.96% | 14.52% | 69.80% | 51.83% | 18.36% | 100.00% |

* The two Python donors scored 61.47% and
  61.32% at 10k. The mean 4+ gain was 2.39
  points [0.56, 4.35]. At 100k the overall
  change was 0.51 [−0.43, 1.53], at 4+ it
  was −0.49 [−2.02, 1.10]. In the separate
  source-grouped order the gains were 1.46
  [0.36, 2.62] at 10k and 1.10 [0.37, 1.83]
  at 100k.
* On the fixed solver's own 10k calls, the
  transferred prediction gained 24.95% in
  geometric mean probability, compared with
  5.65% for permuted training solutions,
  11.22% for permuted rows and 3.11% for
  direct features. All observed the same
  frozen decisions. This uses unrounded
  distributions. The direct control barely
  changes the rounded prices, motivating
  [matched confidence](#before-matching-the-concentration-of-the-advice).
* Recovered all donor fits, prices, updates,
  previous fixed answers and grades. Paired
  whole blocks including all requests from
  each source, averaging the two donors
  first. Only excluded training sources.
  No donor or adaptation charge, timing,
  dev or locked test. Registration
  `447c74be`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vp-donors.npz`, `d28vp-frozen.json`
and `d28vp-results.json`. Under `launch/`
see `d28vpgrid.py` and `d28vpscore.py`.

## Before asking a stack policy to guide Python

Reverse the direction. A stack policy can
describe its preferred operations without
the Python solver having to implement them.
There is an important difference. In the
Python control all functions have the same
initial price. Any useful preference must
come from advice or experience.

* Take the ungraded submissions of the
  fixed stack solver at 100k on the excluded
  training streams. Use only nonempty paths
  after dropping input reads. Fit one model
  predicting primitive calls with the same
  shared relations, prior, scaling and PCG
  settings as the forward transfer. Replicate
  the input and target permutations with seed
  441179. Only the fitted weights, scaling
  and priors cross machines.
* On the [longer Python streams](learning-names-from-its-own-solutions.md#native-frequencies-improve-python-search-without-buying-more-tests)
  run each learner once with 256 applications
  per request, counting failures. Reset the
  table every 128 requests, respecting fold
  boundaries. Use the same relative update
  as on the stack, with no shared names or
  signatures. Only earlier solved paths
  teach the mapping. Use a uniform local
  prior with the original constant integer
  price. Check two matched controls that
  reorder the donor's actual probabilities by
  the permuted policies, with a uniform
  reference across donor coordinates for
  those two and their matched original.
* Compare to keeping uniform prices and to
  plain local frequency plus one per action.
  Add a hybrid that multiplies frequency
  by the main forecast ratio. Test all on
  common past decisions from the uniform
  solver as well as in live search. Check
  the original fixed answers and costs, all
  updates, prices and successful programs.
* Expect the main relative rule to gain at
  least 0.5 points over fixed with a positive
  stream-paired 95% lower bound, no loss on
  longer problems, and no increase in
  applications. Require positive lower
  bounds over both natural permutations and
  local frequencies to prefer transfer, plus
  the same comparison among the matched
  policies to credit the rankings. Check
  whether the hybrid improves over counts.
  No time claim, grades during updates, dev
  or locked test. Prefix `d28vr`,
  2026-12-30 Pacific.

## Consistent random rankings compete with learned rankings

![Matched probabilities on the stack](../reports/learning-value-20261221/the-order-of-anonymous-coordinates.png)

**Keep the random projection control.** Matching
the concentration of all forecasts weakened
the case for learned rankings. Against a fixed
Gaussian projection, keeping the learned order
changed solves by −0.51 points [−1.22, 0.17]
at 10k and 0.05 [−0.64, 0.78] at 100k. Even
the original transfer with the donor prior
gained only 0.44 [−0.39, 1.24] and −0.24
[−1.24, 0.65] against the projection.

| Ranking | Solve 10k | Wrong 10k | Solve 100k | 4+ at 100k | Wrong 100k | Executions vs fixed at 100k |
|---|---:|---:|---:|---:|---:|---:|
| Fixed solver | 60.20% | 14.52% | 69.80% | 51.83% | 18.36% | 100.00% |
| Original with prior | 61.40% | 15.37% | 70.31% | 51.33% | 19.17% | 97.77% |
| Learned | 60.45% | 15.29% | 70.60% | 51.33% | 18.66% | 92.65% |
| Shuffled targets | 59.64% | 14.61% | 69.17% | 50.42% | 18.14% | 89.47% |
| Permuted feature rows | 59.38% | 14.52% | 68.90% | 50.07% | 18.17% | 90.42% |
| Fixed random projection | 60.96% | 14.76% | 70.56% | 51.90% | 18.29% | 93.43% |
| Fresh random ranks | 59.50% | 14.83% | 69.12% | 50.00% | 18.97% | 106.01% |
| Uniform on learned top eight | 59.69% | 15.68% | 68.68% | 49.65% | 19.58% | 99.29% |

* With uniform reference and identical sorted
  probabilities, keeping the same projection
  throughout a stream beat fresh ranks by
  1.46 points [0.63, 2.29] and 1.44
  [0.33, 2.50] respectively. Its gains over
  fixed prices, 0.75 [−0.05, 1.50] and 0.75
  [−0.14, 1.66], remain uncertain. It used
  the donor's scaling and sorted probabilities.
  [Remove those next](learning-from-search-with-random-features.md).
* Learned rankings beat both matched
  permutations at 100k but neither clearly
  at 10k. At 100k, geometric mean probability
  on independent calls rose 38.33% with
  learned rankings, 29.22% with random
  projections and fell 4.30% with fresh ranks.
* Recovered every policy, price and grade
  including the previous search paths. The
  first donor setup stopped at a local name
  collision. Corrected it before deployment.
  Intervals pair source-grouped blocks with
  shuffled requests. No timing, dev or locked
  test. Registration `218ad062`, 2026-12-30
  Pacific.

In `checkpoints/learning-value-20261221/` see
`d28vq-donors.npz`, `d28vq-frozen.json`
and `d28vq-results.json`. Under `launch/`
see `d28vqdeploy.py` and `d28vqscore.py`.

## Counting local Python calls beats advice from the stack

![The reverse transfer and matched rankings](../reports/learning-value-20261221/stack-advice-for-python-search.png)

**Start with local counts on Python.** They
gained 2.29 points [1.59, 3.07] over equal
prices, including 2.74 [1.59, 3.89] at 4+.
Stack advice improved on equal prices by 1.38
[0.70, 2.02] with 1.46 points less of the
budget spent. It lost 0.90 points [0.11, 1.70]
to local counts. Combining the two changed
solves by −0.05 [−0.54, 0.42] over counting.

| Update | Solves | 4+ | Application budget used | Prediction lift |
|---|---:|---:|---:|---:|
| Equal costs | 33.56% | 1.58% | 73.11% | 0.00% |
| Count local calls | 35.85% | 4.32% | 71.22% | 8.37% |
| Transfer from stack | 34.95% | 3.65% | 71.65% | 16.53% |
| Shuffled stack targets | 33.94% | 1.83% | 72.79% | 2.85% |
| Permuted weight rows | 34.26% | 2.57% | 72.32% | 6.50% |
| Counts and advice | 35.80% | 3.99% | 71.03% | 22.07% |
| Uniform reference | 35.96% | 4.49% | 70.94% | 22.60% |
| Same probabilities, shuffled target ranks | 36.28% | 4.65% | 70.93% | 11.57% |
| Same probabilities, permuted weight ranks | 36.17% | 4.98% | 70.98% | 14.61% |

* The last two controls only scramble the
  ordering. Learned ranks changed solves
  by −0.32 points [−0.74, 0.11] and −0.21
  [−0.70, 0.26] against these controls.
  The strongest scrambled control beat
  counts by 0.43 [0.11, 0.75]. It still
  benefits from the original probabilities.
* Prediction lift measures the geometric
  mean probability of the equal-price
  solver's chosen calls given its own earlier
  choices. The ranking of these gains differs
  from the ranking by solves. Actions the
  search can already reach cheaply can tell
  us little about how to reach a harder goal.
* Fixed outcomes, work, donor fit, updates
  and programs replayed. Every request had
  a fresh 256-application allowance, counting
  failed calls. The intervals pair whole
  streams of distinct roots. Training and
  updates are outside the application cap.
  No timing, dev or locked test. Registration
  `49dcd13b`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28vr-donor.npz`, `d28vr-frozen.json`
and `d28vr-results.json`. Under `launch/`
see `d28vrgrid.py` and `d28vrscore.py`.
