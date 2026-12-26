# Should training a function also train the operations in its definition?

## Before sharing parameters, 2026-12-26 Pacific

[Price inheritance](traced-first-prices.md#price-inheritance-passes-the-memory-screen-on-tune)
uses what the earlier operations have already learned.
Reverse the flow of information too. When a training solution
calls an invented function, can it teach the solver when to
use the individual parts, including in other functions?

Use the existing [conditional price fit](../experiments/traced_fragments/policy.py).
For each new function, add the average conditional weight
vector of the parts to its own trainable vector. Repetitions
count. Optimize through the sum. This is a simple
[label embedding](https://openaccess.thecvf.com/content_cvpr_2013/papers/Akata_Label-Embedding_for_Attribute-Based_2013_CVPR_paper.pdf)
using the learned definitions as attributes. Compile the
sum before deployment. The word frequencies, compressed
paths and search procedure stay unchanged.

* Hold the supervised data, optimizer, budget and
  regularization fixed. Fit independent weights, the
  combined weights, and the mean with no independent new
  parameters. Also try shuffling the mapping of primitive
  names to their weights within argument types and scaling
  independent function weights by the Euclidean norm of
  the corresponding combined label vector. The latter
  changes individual shrinkage by the same amount without
  inducing any correlations. Keep base scores unchanged
  in the embedding. Verify ordinary fits against stored
  ones. Check the gradients and the folded scores.
* Use the verified single 100k pass as primary. Repeat
  with the corrected learner, changing the final fit
  only. Estimate on the mining requests and screen on
  tune at 10k and 50k with the existing lifted
  vocabulary, 10% joins, delay and call cache. Expect
  a larger benefit with fewer solutions. Predict at
  least one point overall with higher 4+ at one cap,
  at most half a point lost at the other. Require
  both a gain over independent prices and higher scores
  than the two controls to credit sharing.
* Also retain complete tying for follow-up if it removes
  at least 25% of the free conditional parameters with
  losses of at most half a point overall and one point on
  4+ at both caps. A parameter reduction does not itself
  reduce deployment work. Report timing separately.
* For a qualifying effect, check on the same excluded
  source groups, rebuilding from that fold's training
  data only. Pay for the teacher, fitting, serving and
  grading. Give the cheaper learner 25%, 50% and 100%
  more attempts, doubling further until both clocks
  are covered. Require a positive source-paired lower
  95% bound and a gain on 4+ at covered cost to claim
  a solve gain. No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`,
prefix `jc`.

## Can a frozen policy use new functions without fitting any new weights?

Before the frozen comparison, 2026-12-26 Pacific.
[One-pass practice](traced-counterexample-teacher.md#one-pass-teaches-more-than-operation-prices)
changes both the vocabulary and the old operations'
prices. The [bounded learner](traced-first-prices.md#price-inheritance-passes-the-memory-screen-on-tune)
can estimate a price from the definition, with some
training state for each candidate. Can a compiler add
functions to an existing policy using **just the
definitions**? This could let a user change the
language without access to past requests or answers.

A call needs every part of its implementation. As a
simple guess for its price, take the **largest** price
of a part on this request. If any part looks implausible
the whole call inherits the penalty. This is motivated by
an upper bound on the probability of a conjunction,
although the policy estimates frequencies of tokens,
so the bound does not literally apply. Compare to a
constant and to giving the right prices to the wrong
implementations. Also ask how much is gained if the
compiler has a use count for each function.

* Train only on the verified single 100k harvest. Fit
  the price learner on the original paths. Separately
  collect the usual definitions by support. Keep the
  primitive prices identical on every request, including
  normalization. Charge both the fit and collection.
  Independently check every definition against the
  joint learner. This first experiment tests the need
  for refitting after choosing functions from the
  same data. It does not test transfer from a different
  corpus.
* Compare no new operations, adding the definitions at
  the default 13, maximum component price, and permuting
  the assignment of these maxima within argument types
  using seed zero. Also use just the smoothed support
  count as prior, then add the mean or sum of the
  conditional logit adjustments of the constituent
  operations. Use the original softmax normalizer for
  these too. Compare all to the library fit on recoded
  solutions. No changes to search, expansion or grading.
* Screen on tune at 50k and 10k, with lifted operations,
  10% joins, delay and caching. Predict the maximum
  recovers at least half the joint learner's advantage
  over prices at 50k. Require a gain of at least one point
  at one budget with no loss over half a point at the
  other and no loss at 4+ above one point. To credit
  conditional pricing require at least half a point
  over its constant and shuffled controls at one budget
  with no overall loss above half a point at the other.
  Retain the constant if sufficient. Use the same test
  against counts to credit an inherited adjustment.
* For survivors, check on excluded sources with the
  original fold-specific price fits. Give the cheaper
  controls 25%, 50%, 100% more deployment attempts
  and then double until both clocks are covered. Credit
  a win only with a positive lower paired 95% bound
  by source and a positive change on longer problems.
  To check dispensability of refitting, report if the
  interval rules out a loss over one point. No dev or
  locked test. Evidence prefix `snap` in the same directory.

## Sharing reduces the number of fitted parameters after corrections

![Conditional weight sharing and frozen prices on tune](../reports/learning-value-20261221/sharing-function-prices.png)

**No rule passes the solve screen for joint training.**
With the single practice pass, adding the mean to a
separate fitted vector raises 71.82% to 72.16% at 10k,
but loses 1.77 points on longer cases. At 50k it raises
74.57% to 75.26%, versus 74.91% with shuffled names and
74.57% with changed shrinkage. Fully tying the conditional
weights gives only 69.07% and 73.88%.

After correction, adding the mean gives 71.48% and
74.57%, versus 71.48% and 73.88% for an independent
fit. **Using the mean alone removes 32% of the free
conditional coefficients** and gets 71.13% and 74.57%.
Longer requests move 59.29% to 58.41% at 10k and 64.60%
to 67.26% at 50k. That qualifies for the parameter
comparison. The last fit saved 6.65% CPU and 6.59%
elapsed but 50k deployment cost 3.90% more CPU and 3.20%
more elapsed. These are single timings. Deployed arrays
are the same size. The gradients and compiled scores
passed synthetic checks, independent fits reproduced
the existing weights, and grades replayed. See
`launch/{jc.py,jccheck.py,joint-fit-jc.sh}`,
`jc{s,m}-check.json`, `jc{s,m}{10,50}-proof.json`.

## Adding new functions to a frozen policy on tune

**Support plus mean inheritance qualifies.** Keeping the
original operations' prices identical, a function priced
at the maximum of its parts gets 69.07% at 10k and
72.51% at 50k. At 50k the no-library learner already
gets 72.51%, and longer requests lose 1.77 points. A
constant gives 68.04% and 73.20%, a shuffle of the
maxima 67.01% and 70.79%.

Adding just support counts gives 68.73% and 72.51%.
Including the mean of the parts' conditional scores
raises that to **69.07% and 74.57%**. The sum scores
68.04% and 71.82%. The mean matches full training on
recoded solutions at 50k, but trails by 2.75 points at
10k. Against using only the frozen original operations,
the mean saves 3.20% CPU and 15.76% elapsed at 50k
including practice and collecting definitions. This
screen has single measurements.

Verified every original price on tune, common definitions,
the mass used to estimate priors and independent grades.
A generic checker initially assumed that the vocabulary
was also identical without new functions. Checked its
exact prefix and the identity of all extended dictionaries,
then reused the timings. See `launch/{snap.py,snapfit.py,snapdict.py,snverify.py,sneval.py}`,
`frozen-operations-{snap,recheck}.log`, `snapt-prep.json`,
`snap{10,50}-proof.json` and `snap-check.json`.

### Before checking excluded sources

* Repeat complete tying against the independent last fit
  after the same corrected teacher on each fold. Expect
  near parity within half a point overall and one point
  on 4+ at both limits. Prefix `jcf`.
* For frozen prices compare support plus the mean against
  the original policy, constant, support and complete
  refitting. Use a matched shuffle of the **mean** within
  argument types for this comparison, keeping support
  fixed, seed zero. Expect a gain over prices, smaller than
  on tune. Check separately against support and shuffled
  assignments before crediting the inherited adjustment.
  Use the registered two-clock comparison for each rule,
  paying for training in full. Prefix `snf`.

## Fewer fitted parameters do not make search cheaper

![Tying during training and adding functions afterwards](../reports/learning-value-20261221/fitting-or-attaching.png)

**Keep the independent fit.** On the corrected teacher,
tying each new function's weights to the arithmetic mean
of its parts removes 32% of free conditional parameters
in each fold. The final policy still uses the same size
arrays. At equal search limits the point estimates clear
the parameter criterion, but the paired intervals admit
losses larger than half a point.

| Deployment | Independent | Tied | Change in points [95%] | Independent 4+ | Tied 4+ | Total CPU | Total elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10k | 71.94% | 71.80% | −0.15 [−0.89, 0.59] | 54.63% | 54.35% | +0.64% | +0.37% |
| 50k | 75.69% | 75.45% | −0.24 [−0.96, 0.47] | 60.96% | 60.53% | +0.77% | +0.41% |

Deployment alone takes 7.72% and 5.77% more CPU and
6.33% and 4.61% more elapsed respectively. The first
independent fits covering both total clocks reach 72.87%
at 12.5k and 76.04% at 62.5k. The differences for tying
are −1.07 [−1.88, −0.29] and −0.58 [−1.33, +0.15].

### Adding calls to frozen prices does less than refitting

First **leave all of the old operation prices alone**.
Keep the one-pass 100k verified harvest. Add the new
calls with prices estimated from frequency plus the
average request adjustment of their constituent operations.

| How to handle the new calls | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| No new calls | 70.24% | 51.97% | 73.16% | 56.60% |
| Constant | 70.34% | 52.67% | 73.65% | 57.58% |
| Frequency only | 70.38% | 52.39% | 73.70% | 57.44% |
| Frequency and a shuffled mean | 70.04% | 51.97% | 73.60% | 57.16% |
| Frequency and the mean | 70.58% | 52.25% | 73.89% | 57.87% |
| Refit all weights jointly | 70.87% | 53.65% | 74.72% | 59.83% |

At 50k the mean gives +0.73 points [0.14, 1.35] over
no calls. It takes 0.73% less total CPU and 0.41%
more elapsed time. At the first cap covering both clocks
for no calls, 62.5k, that advantage shrinks to +0.34
[−0.33, 1.01]. At 10k the corresponding gains are +0.34
[−0.44, 1.13] and −0.39 [−1.23, 0.44] against 15k.

The 50k comparison to frequency alone gives +0.19
[−0.30, 0.70], and to the same adjustment shuffled
within argument types +0.29 [−0.34, 0.91]. There is
no convincing evidence that the inherited adjustment
helps. Refitting the model with the new functions costs
little and leads by 0.83 points overall and 1.97 on
longer programs at 50k. This matters when the training
paths are available.

### Checks and scope

Excluded each group of training programs before the
first search. Matched the independent final estimates
to the corrected learners, verified that additional
calls preserve every old price in the frozen comparison,
checked the control permutations and replayed grades.
Single timing per fold and limit. Each variant pays
for all shared searches, grades, fits and its own
deployment. Independent checking is separate. No dev.

See `launch/{composefold.py,jc.py,jccheck.py,snap.py,snapfit.py,snapdict.py,snverify.py,sneval.py}`,
`launch/{frozen-prices-snf,tied-fit-jcf}.sh`,
`jcf*-check.json`, `{jcf,snf}{10,50}-read.json`,
`audit-{jcf,snf}f*.json`, `frozen-prices-snf.log` and
`tied-fit-jcf.log`. 2026-12-26 Pacific.
