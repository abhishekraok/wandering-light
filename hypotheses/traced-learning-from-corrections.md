# Can a learner repair guesses while building its first library?

## Before comparing feedback on one pass, 2026-12-25 Pacific

The [counterexample student](traced-counterexample-teacher.md)
uses successive full passes, learning prices, inducing a library
and revisiting earlier mistakes. The [growing library](streaming-function-discovery.md)
can instead start with uniform prices and update from each batch
of first submissions. Test whether most of the value of correction
can be obtained during that one pass. Does the system learn more
from fixing a rejected guess than from discarding it?

* Use exactly the [disjoint source stream](traced-stream-learning.md),
  one frozen solver per batch and no more than 50k attempts per
  mining request including restarts. Lifted vocabulary, equal
  initial prices, doubling updates, ridge, growing library and a
  final update. First use [self-taught backward steps](traced-learning-without-requests.md)
  with lazy cached search, 10% joins, order 0. No training on
  tune or dev. Never query the locked test.
* Compare learning from submissions, learning from verified
  successes alone and learning after a counterexample. The
  last learner first answers from shown examples only. When
  an answer is wrong, append a failed **training** example
  to the synthesis constraints and try again with the remaining
  budget. Repeat while budget and evidence remain. This follows
  [counterexample-guided synthesis](https://people.csail.mit.edu/rishabh/papers/sygusFMCAD13.pdf).
  Always predict prices from the original task and fit the same
  representation. Compare giving the training solver extra
  pairs upfront instead. Only the submissions arm is ungraded.
  The others use training labels, never inference feedback.
  A corrected training program can be a label but cannot count
  as the initial answer. Report initial accuracy separately.
* Expect fewer mistaken patterns to become functions. Measure
  how often a repair succeeds, where a new function is used,
  and transfer to 4+ steps. Predict the main gain over discarding
  mistakes on harder problems. Compare **frozen** models on tune
  at 10k and 50k using shown examples only, with identical search
  and independent regrading. For a candidate that gains at least
  a point over either form of imitation, improves 4+ there and
  loses at most half a point at the other cap, repeat in orders
  1 and 2. Include handwritten joins, no function growth, a cheaper
  mining budget and the earlier multipass student as controls for
  a survivor. Distinguish feedback from a better search prior.
* Charge full mining, discovery and evaluation including grading
  to one deployment. Give a cheaper comparison 25%, 50%, 100%
  more deployment attempts, then double further to cover median
  CPU and elapsed. Also report amortized costs across deployments.
  Confirm on held-out training groups, refitting each vocabulary.
  Require positive paired evidence by source against an appropriate
  control before considering any new dev comparison. Keep these
  tests separate from the frozen ungraded comparison.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout.

## Correcting a training mistake helps on later requests

![Corrections during training](../reports/learning-value-20261221/training-repair.png)

**One pass with repairs gives 70.33% at 10k and 74.11%
at 50k on tune.** The ungraded learner gets 68.38% and
72.16%. The gain at 50k fell from +3.09 points on the
first order to +1.95 on average. This clears the screening
rule. It leaves open whether the gain pays for the extra
training. Most of the value of corrections shows up **after**
the stream. The gain on first attempts during learning is
+0.19 [−0.32, 0.72].

| Feedback during training | First answers | Correct after training search | 10k tune | 4+ | 50k tune | 4+ | CPU s incl. 50k | Elapsed s incl. 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Imitate submissions | 71.86% | 71.86% | 68.38% | 54.28% | 72.16% | 62.83% | 109.5 | 26.5 |
| Discard mistakes | 71.85% | 71.85% | 68.38% | 52.80% | 72.51% | 62.54% | 108.8 | 26.6 |
| Repair mistakes | 72.06% | 80.73% | 70.33% | 56.34% | 74.11% | 64.60% | 144.1 | 31.1 |
| Give extra pairs upfront | — | 81.62% | 70.68% | 56.64% | 74.34% | 64.90% | 196.7 | 38.0 |

* The repair learner attempted a correction on 17.32%
  of requests. It succeeded on 50.05% of those. A repair
  contributed a verified solution for 8.67% of all requests.
  Shown examples determined every original submission.
  The upfront comparison used extra pairs even before its
  first attempt. Its training yield cannot measure how
  well it would have served the incoming requests.
* At 10k the gain from repair is +1.95 [0.23, 3.88] vs
  submissions and +1.95 [0.46, 3.60] vs discarding.
  At 50k it is +1.95 [−0.11, 4.01] and +1.60 [0.00, 3.32]
  respectively. Against discarding, the 50k changes by
  order are +3.78, −0.69, +1.72. These are paired 95%
  intervals over source programs, keeping orders together.
  At 50k the share of tune requests solved using a learned
  function rises from 30.93% under submission feedback to
  34.71% with repairs. Function use alone cannot establish
  its contribution.
* Compared with the upfront method, the repair learner
  saves 26.72% CPU and 18.20% elapsed at 50k for a score
  difference of −0.23 [−1.09, 0.59]. The amounts include
  discovery, learning, corrections, grading and deployment.
  Both methods fit the original task representation.
  Only training problems get extra supervision.

All initial submissions and final solutions were audited
separately. The first search cap includes all restarts,
and no initially correct program changed. See
`launch/{repair.py,repairfirst.py,raevidence.py}`,
`launch/correction-ra{0,1,2}.sh`, `ra-summary.json`,
`ra-repeats.json`, `ra?-repair*.rows.jsonl` and
`audit-ra*.json`. The figure uses `launch/plot-training-repair.py`. The repairs follow the existing
[training challenge](../experiments/traced_fragments/run.py).

### Before reducing the training cost, 2026-12-25 Pacific

Test if early corrections are enough. At 10k and 2k training
attempts per request, compare repairing, discarding mistakes,
imitating and taking all extra pairs upfront. Keep one pass
and the original deployment caps. At 50k and 10k training
attempts include repairs without a growing library, with
handwritten joins or with forward training only. Deploy the
latter with discovered rules, as suggested by the
[training swap](traced-learning-without-requests.md#the-rules-help-when-solving-the-new-question-2026-12-25-pacific).
Also swap the deployment rules for the full learner. Compare
with [the earlier student](traced-counterexample-teacher.md)
using the same search and handwritten joins. Reuse measured
training bills for frozen controls. Try order zero first,
then repeat promising cheaper training settings on orders
one and two. To advance a cheaper method require it to stay
within one point on average of 50k repairs at both deployment
caps and reduce both total clocks by 10%, or win at least a
point at one cap, improve 4+ there, and lose no more than
half a point at the other cap. Choose by mean solve rate
then CPU, preferring fewer components within half a point.

Confirm full repairs against discarding, submission imitation,
handwritten rules and the multipass student on the excluded
training groups regardless. Add the best cheap method and its
matched controls if it passes. Refit from scratch inside
each fold. Use fresh training jobs with no evaluation
examples. Report score by original reference length.
Pay for all training work on each fold, including discovery
at most once. Cover costs as registered above. Require
at least one improvement with positive lower paired bound
at covered cost and positive change on 4+ for a dev test.
Report the comparison against the earlier corrected student
even if it wins. No locked test.

### The short training screen

At order zero, removing training joins while keeping
them at deployment reaches **69.76% and 74.23%** at 10k
and 50k on tune. For comparison the full learner has
72.51% and 75.60% on that order, but averages 70.33%
and 74.11% across orders. It is important to compare
the cheaper settings across the same orders.

| Order zero, 50k mining unless marked | Tune 10k | 4+ | Tune 50k | 4+ | Total CPU at 50k vs full | Total elapsed vs full |
|---|---:|---:|---:|---:|---:|---:|
| Repair | 72.51% | 59.29% | 75.60% | 66.37% | — | — |
| No new functions | 68.73% | 53.98% | 71.13% | 58.41% | −1.1% | −2.0% |
| Forward training | 69.76% | 56.64% | 74.23% | 66.37% | −21.7% | −15.1% |
| Handwritten joins throughout | 69.42% | 55.75% | 72.85% | 64.60% | −9.6% | −10.1% |
| Handwritten only at deployment | 72.51% | 59.29% | 74.91% | 64.60% | −0.6% | −0.4% |
| Repair, 10k | 69.76% | 55.75% | 72.51% | 62.83% | −42.0% | −26.4% |
| Upfront, 10k | 69.07% | 53.98% | 72.16% | 61.06% | −42.4% | −27.1% |
| Discard, 10k | 68.04% | 51.33% | 71.82% | 59.29% | −55.8% | −35.0% |
| Imitate, 10k | 67.35% | 50.44% | 71.48% | 59.29% | −55.3% | −34.8% |
| Repair, 2k | 64.95% | 46.90% | 67.70% | 52.21% | −58.5% | −37.2% |
| Imitate, 2k | 66.67% | 47.79% | 69.76% | 55.75% | −66.5% | −41.8% |
| Multipass, handwritten | 71.48% | 59.29% | 73.88% | 64.60% | +76.5% | +74.7% |
| Multipass, same discovered rules | 71.82% | 59.29% | 74.57% | 65.49% | +77.1% | +77.1% |

At 2k upfront yields 65.29% and 68.73%, discarding
62.54% and 65.98%. Stop that short budget. Repeat
forward training at 50k, the 10k repair and its
feedback controls. Include the no-growth and handwritten
comparisons at 50k as diagnostics. Do not select from
the first order alone. The multipass student has its
original measured median training bill. It uses the
same training sources and a different curriculum.
Solver comparisons at this stage match deployment
attempts. The clocks pay for a full training pass and
the tune batch.

Original and changed programs were independently
regraded. The shared full student reproduced its
programs and work. See `launch/{repair-cost-rb.sh,rsstat.py}`,
`rb-pay.json` and `audit-rb0*.json`.

## Forward training is close at a lower cost, 2026-12-25 Pacific

**Use 50k forward search with corrections as the cheaper
candidate.** Give it learned backward steps at deployment.
It saves 21.5% CPU and 15.1% elapsed at 50k for an observed
loss of 0.23 points. The 95% paired interval for forward
minus full training is [−1.95, 1.47] points. The small
observed difference meets the screen. It doesn't establish
equivalence. At 10k the difference is −0.80 [−2.76, 1.20].

| Training, joined deployment unless noted | Tune 10k | 4+ | Tune 50k | 4+ | CPU at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| 50k repair | 70.33% | 56.34% | 74.11% | 64.60% | same | same |
| 50k forward repair | 69.53% | 54.87% | 73.88% | 65.19% | −21.5% | −15.1% |
| Handwritten both stages | 69.07% | 53.69% | 72.16% | 61.36% | −6.4% | −7.7% |
| Handwritten at deployment | 70.33% | 55.75% | 73.65% | 63.42% | −0.6% | −0.4% |
| No function growth | 68.04% | 51.92% | 71.25% | 58.11% | −1.1% | −2.0% |
| 10k repair | 69.19% | 54.87% | 71.82% | 61.06% | −41.5% | −25.8% |
| 10k discard | 67.58% | 51.92% | 70.90% | 58.70% | −55.8% | −35.0% |
| 10k imitate | 67.70% | 51.62% | 71.02% | 58.70% | −55.0% | −34.6% |
| 10k upfront | 69.53% | 55.16% | 72.05% | 60.77% | −40.3% | −25.7% |

These are means over the same orders with median whole-job
costs including training. Removing function growth costs
2.86 points at 50k and saves little time. Cheap 10k
training loses more than a point at both caps. Full
training with corrections and forward training both advance.
See `launch/{repair-cost-rb.sh,repair-cost-rd1.sh,repair-cost-rd2.sh,rsstat.py}`,
`rd-pay.json` and `audit-{rb0,rd1,rd2}*.json`. The
[stream implementation](../experiments/traced_fragments/run.py)
now supports one-pass corrections and
[auditing initial submissions](../experiments/traced_fragments/audit.py)
directly. Repeat the first repair job to check agreement
of programs, model arrays and both grades with the pilot.

### Before measuring the value of correction on other sources

* Use the existing grouped mining folds, keeping each generating
  program inside one fold. Relearn from the complement for
  each order (0, 1, 2). Use the original dev and tune exclusions.
  The inverse rules come from a task-independent experiment on
  the interpreter. Charge their discovery once per paid model
  if used at either stage. Test only the excluded group with
  the model frozen, original shown examples, 10k and 50k.
  Independently replay submissions and final outcomes.
* For both full and forward training, compare verified repair,
  discard and submission feedback under the same training
  search. Test switching to handwritten rules at deployment
  after each repair learner. Include handwritten repairs
  throughout. Refit the earlier multipass learner, verify its
  library and parameters and give it either set of rules. This
  separates changing training search, feedback and deployment.
* For a fixed deployment cap sum fold jobs within each order,
  then take medians of total CPU and elapsed separately.
  Include training, grading and deployment, excluding the
  independent audit. Average the score over orders holding
  requests fixed. Resample generating source groups with all
  their orders together. Show the effect of reusing the model
  over more deployments separately.
* Compare each repair at its original cap to its cheaper
  discard and imitation controls, increasing their attempts
  by 25%, 50%, 100% and doubling further to first cover both
  clocks. Also extend the cheaper repair to cover the original
  multipass student and the full repair if needed. Report
  uncovered clocks explicitly if search saturates. Keep the
  first covering point even if either score is nonmonotone.
  Do not use extra attempts to choose a model on dev.
* The primary feedback comparison is against discarding.
  Also report ungraded imitation. For a new dev comparison
  require a positive lower 95% paired bound and an improvement
  on 4+ at covered cost against a matched control. If both
  learners qualify, prefer higher mean accuracy across original
  caps, then forward training within half a point. Report
  the original student regardless of which learner wins.
  Do not treat the repeated orders as independent requests.
  The folds are an additional training diagnostic. A dev
  comparison would be separate and preregistered.

### The training stream reproduces the private pilot

The first order through the integrated implementation
reproduced 100% of initial and final programs, attempts,
operations, join counts and grades. The library, prior,
normalization and weight arrays match exactly. Both
10k and 50k tune deployments also reproduced the original
programs, work and scores. Initial submissions were
graded independently of final training outcomes. See
`launch/{repair-production-rpar.sh,rparcheck.py}`,
`rpar0-parity.json`, `audit-rpar0*.json` and the
[commands](../docs/GUIDE.md).

## One-pass corrections on excluded sources, 2026-12-25 Pacific

[**Correcting mistakes during training helps on longer
requests.**](../reports/learning-value-20261221/repair-transfer.png)
At 50k the paired gain over discarding wrong answers on
4+ steps is 1.54 percentage points [0.58, 2.57] with
learned backward steps throughout and 1.45 [0.48, 2.47]
when they are used only on the new request. The overall
gains are 0.41 [−0.11, 0.94] and 0.58 [0.10, 1.10].
The bracketed ranges are 95% intervals resampling
generating programs, keeping all training orders together.
These comparisons still give the correction learner more
total compute.

| How the model was trained | 10k | 4+ | 50k | 4+ | CPU at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Imitate first answer | 70.29% | 52.29% | 73.63% | 57.96% | 285.6 s | 73.4 s |
| Discard mistakes | 70.47% | 52.15% | 74.12% | 57.91% | 285.6 s | 73.0 s |
| Repair mistakes | 71.12% | 53.70% | 74.53% | 59.46% | 356.2 s | 82.4 s |
| Forward, imitate | 70.06% | 52.06% | 73.71% | 58.38% | 250.8 s | 68.2 s |
| Forward, discard | 69.83% | 51.78% | 73.31% | 57.54% | 250.8 s | 68.8 s |
| Forward, repair | 70.84% | 53.89% | 73.89% | 58.99% | 304.0 s | 75.1 s |
| Repair with handwritten rules throughout | 70.81% | 53.70% | 74.40% | 59.41% | 342.0 s | 78.1 s |
| Multipass, learned at deployment | 72.38% | 54.78% | 75.55% | 60.53% | 502.0 s | 98.7 s |
| Multipass, handwritten at deployment | 71.94% | 54.63% | 75.69% | 60.96% | 501.7 s | 96.8 s |

Except where specified the deployment uses the learned
rules. Switching only deployment to handwritten rules
gives 74.36% after full repair training and 73.94% after
forward repair training at 50k. For the multipass
learner changing from handwritten to learned at
deployment gives +0.44 points [−0.23, 1.11] at 10k
and −0.15 [−0.63, 0.34] at 50k.

Compared to imitation, full corrections gain 0.83
[0.27, 1.41] and 0.89 [0.33, 1.48] at 10k and 50k.
After forward training the gains fall to 0.78
[0.11, 1.47] and 0.18 [−0.48, 0.85]. Full correction
at 50k saves 29.00% CPU and 14.81% elapsed compared
to multipass with handwritten deployment but loses
1.17 points [0.21, 2.15]. The next comparison
reinvests these savings and the cost of correction.

Times are medians of summed fold jobs over orders,
including the cost of training and discovery wherever
used. Rebuilding the original multipass model from each
fold's complement gave identical libraries and weights.
That model has no varying training order. Each deployment
freshly times it. Replays of initial and final training
answers and all returned deployment programs agreed with
the recorded grades. Some cells shared the machine with
diagnostics and policy fits on separate cores. In
particular this included new-input practice in the
second order and library diagnostics in the third.

See `launch/{repair-folds-ro0.sh,repair-folds-ro1.sh,repair-folds-ro2.sh,rostat.py,roplus.py,plot-repair-transfer.py}`,
`rr*-training.json`, `ro-pooled.json`, `ro-plus.json`,
`ro*.monotonic.json` and `audit-ro*.json` under the
checkpoint directory above.

## Spending the correction budget on search, 2026-12-25 Pacific

![Correction under different amounts of reuse](../reports/learning-value-20261221/repair-paid.png)

**When training serves one evaluation workload, spend the
extra compute on the next request.** Rejecting a wrong
training submission and doubling the deployment cap to
100k scores **75.60%** vs **74.53%** with correction at
50k. The advantage is 1.07 points [0.51, 1.64]. It still
saves 11.45% CPU and 6.46% elapsed time. Forward-only
training gives the same result qualitatively, **74.82%**
vs **73.89%**, +0.93 [0.31, 1.55], using 8.51% less CPU
and 4.15% less elapsed. Both use the self-taught backward
rules at deployment. On 4+ the scores are 60.67% vs
59.46% and 59.93% vs 58.99% respectively.

These are the last cheaper comparisons on both clocks.
The registered first caps **covering** both clocks give
the following estimates. Each row holds the reference
at 50k. The difference is reference minus the longer
comparison in percentage points. Brackets give 95% paired
intervals over generating programs. Costs are changes for
the reference. A negative cost means that the longer
comparison received more compute.

| Reference | Longer comparison | Reference solve | Longer solve | Gain [interval] | 4+ gain | CPU | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|
| Repair | Discard 200k | 74.53% | 76.21% | −1.69 [−2.37, −1.03] | −2.34 | −2.14% | −0.84% |
| Repair | Imitate 200k | 74.53% | 75.56% | −1.04 [−1.81, −0.29] | −1.97 | −1.31% | −0.91% |
| Forward repair | Forward discard 200k | 73.89% | 75.73% | −1.83 [−2.57, −1.11] | −2.43 | −7.60% | −4.89% |
| Forward repair | Forward imitate 200k | 73.89% | 75.61% | −1.72 [−2.57, −0.89] | −2.29 | −7.39% | −4.07% |
| Repair | Forward repair 200k | 74.53% | 75.87% | −1.35 [−2.06, −0.66] | −2.48 | −6.53% | −3.27% |
| Multipass | Forward repair 800k | 75.69% | 76.81% | −1.12 [−2.18, −0.07] | −2.48 | −19.26% | −18.24% |
| Multipass | Repair 400k | 75.69% | 76.72% | −1.02 [−2.06, 0.00] | −2.06 | −4.63% | −8.71% |

Here forward describes training. Unmarked one-pass
learners use backward rules at both stages. The original
multipass learner uses handwritten joins at deployment.
Its cheaper replacements with 200k attempts reach
75.87% and 76.36%, respectively. Both intervals against
multipass still include zero at this cheaper point.
None of this isolates the number of training passes
from the change in initialization, learner or rules.

**Reusing the trained solver narrows the gap.** Divide
each order's training cost by the assumed amount of
reuse, add its deployment job and take medians. At 5×
and 10× reuse the first covering discard cap falls to
75k, at 20× and 100× to 62.5k. There the gain from
repair is −0.29 [−0.81, 0.23] and with forward training
+0.05 [−0.46, 0.58]. The coarse steps can overspend
the allowance. Reuse is a cost projection on the same
workload. No extra independent questions enter the
estimate. Neither version earns a new dev test at 50k.

All extended cells completed. Independent regrading,
membership, payload and model checks passed. The earlier
training costs and initial deployments are reused. During
some runs other diagnostics used separate cores.
The first point at 200k for repair vs discard is close
on elapsed. Even the cheaper 100k point beats repair.

See `launch/{repair-paid-rc50.sh,rcgrid.py,rcread.py,rcpartial.py,plot-repair-paid.py}`,
`rc50.json`, `rc50-first.json`, `rc50-proof.json`,
`rc??b*.monotonic.json` and `audit-rc??b*.json` in
the same directory. The 10k check remains separate.

### A finer cost comparison by varying the cap between deployments

**Before interpolating, 2026-12-25 Pacific.** The grid gives
a direct conservative test and can leave a large unused
balance. Given the 50k result and partial 10k cost measurements,
estimate how the value of feedback varies with reuse. This
relates to [accounting for inference demand](https://proceedings.mlr.press/v235/sardana24a.html)
when deciding how much to spend on training.

For each order, add the costs across its independent folds.
Average across orders for an expected bill. For the cheaper
training recipe choose the highest tested deployment cap
that still fits the reference CPU **and** elapsed means.
If the next higher cap exceeds the bill, randomly choose
between the two caps per whole deployment. Set the probability
of using the higher cap as large as both cost limits allow
using costs alone. This mixes observed outcomes without
assuming a particular solve curve, since we randomize
*between measured policies*. It limits expected costs.
An individual job can exceed the budget.

Compare correcting versus discarding with and without
backward steps in practice, and the more expensive multipass
learner versus one pass. Use 10k and 50k, with reuse factors
1, 2, 5, 10, 20 and 100 and a deployment-only limit. Average
success probabilities over orders, then pair by source and
bootstrap source groups. Check if using the minimum mixing
probability across orders changes a conclusion. Mark missing
brackets. The fitted clocks and orders are fixed in these
intervals. Predict the 50k correction benefit requires
substantial reuse, if it appears at all. Keep this descriptive
analysis separate from the observed operating points and
the decision about dev.

## A longer useful life changes the training decision

![Training versus reuse](../reports/learning-value-20261221/training-reuse.png)

**One deployment favors cheap training. Reuse can justify
a stronger teacher.** With search at 50k and the expected
cost of one workload, correcting during two-way practice
reaches 74.53%. Discarding the mistakes and spending the
savings on search gives 76.04% in expectation. It uses
the 200k cap 71.3% of the time and 100k otherwise. This
fits both clocks on average. Its CPU matches the correction
budget and it uses 0.44% less elapsed time.

| More expensive vs cheaper training | 1× | 2× | 5× | 10× | 20× | 100× |
|---|---:|---:|---:|---:|---:|---:|
| Correct vs discard, two-way | −1.51 | −1.12 | −0.46 | −0.22 | +0.12 | +0.40 |
| Correct vs discard, forward | −1.35 | −0.90 | −0.18 | +0.07 | +0.28 | +0.45 |
| Multipass vs one two-way pass | −0.80 | −0.34 | +0.39 | +0.81 | — | — |
| Multipass vs one forward pass | −0.64 | −0.16 | +0.71 | +1.37 | — | — |

Entries are gains from the more expensive training in
percentage points on excluded groups. Forward and two-way
refer to practice. Deployment uses both directions.
Missing entries mean that even the lowest observed
comparator cap exceeds the reference mean on some clock.
We did not extrapolate to smaller searches.

* The 95% interval for correcting vs discarding in two-way
  practice is [−2.14, −0.90] at 1×. Limiting both clocks
  for **each** order in expectation gives −1.42 points.
  At 20× reuse the main gain of +0.12 has interval
  [−0.38, +0.64]. Even 100× gives [−0.12, +0.94].
* At 10× reuse the multipass learner reaches 75.69%
  vs 74.33% for corrected forward practice. The gain
  is +1.37 [+0.39, +2.35] with +1.32 on 4+. Applying
  the limits to each order gives +1.44 overall. Against
  two-way practice the corresponding gain is only
  +0.81 [−0.16, +1.78]. There are several differences
  between the systems, including type of backward rule
  and model fitting. This is an economic comparison.
* Reuse is projected. Each mixture draws a cap for a
  whole evaluation workload. Its expected scores use
  the measured paired outcomes at the adjacent caps.
  Intervals exclude timing uncertainty, future order
  variation and the variance of drawing a cap once.
  Keep the earlier measured comparisons for deciding
  whether to proceed to dev.

The code verifies identical folds, endpoint solve rates,
artifact hashes and affordability. See
`launch/{lottery.py,plot-training-reuse.py}`,
`rc50-proof.json` and `rc50-lottery.json`.

## Cheaper practice buys a large gain at short horizons

![Corrections with a smaller deployment budget](../reports/learning-value-20261221/short-search.png)

**Spend the savings on more search.** On excluded sources,
correcting during two-way practice adds 0.65 points
[+0.13, +1.18] at 10k deployment attempts. Yet discarding
wrong submissions during practice and allowing just twice
as much search reaches 72.43% vs 71.12% with corrections,
a gain of 1.32 points [+0.70, +1.95]. That saves 18.85%
of CPU and 10.30% of elapsed time including training.
With forward practice the same comparison gives +0.71
[+0.10, +1.31], saving 16.43% CPU and 7.24% elapsed.

| Reference at 10k | Score | Cheaper training | Last affordable | Score | CPU | Elapsed | First covering | Score |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Two-way repair | 71.12% | Discard | 80k | 75.17% | −4.91% | −2.36% | 160k | 75.99% |
| Two-way repair | 71.12% | Imitate | 80k | 74.43% | −4.52% | −2.00% | 160k | 75.29% |
| Forward repair | 70.84% | Forward discard | 40k | 72.82% | −10.35% | −4.23% | 80k | 74.44% |
| Forward repair | 70.84% | Forward imitate | 40k | 73.23% | −9.82% | −4.64% | 80k | 74.43% |
| Two-way repair | 71.12% | Forward repair | 40k | 73.36% | −8.50% | −5.53% | 80k | 74.75% |
| Multipass | 71.94% | Forward repair | 320k | 76.31% | −7.95% | −0.87% | 640k | 76.73% |
| Multipass | 71.94% | Two-way repair | 160k | 76.13% | −12.16% | −2.51% | 320k | 76.68% |

Time changes use the last affordable deployment cap, relative
to the reference, on median job costs. The first covering
cap spends at least as much on both clocks. Imitation uses
ungraded first submissions. All methods use backward steps
at deployment. The learner that went through multiple
passes also used different rules and fitting. Independent
replay and timing checks passed for every completed cell.
One wrapper exited during the 15k comparison. The incomplete
cell is in `interrupted-rc10/`. The retry used a fresh
process with the same cap and kept completed cells with
their original bills. No partial output entered a score.

**Projecting reuse.** At 1×, mixing the two-way discard
caps at 80k and 160k to fit mean costs gives 75.43% vs
71.12% for correcting, a gap of 4.32 points [3.42, 5.25]
before rounding. That gap falls to 1.03 [0.45, 1.62]
at 10× and 0.03 [−0.50, +0.57] at 100×. At 100× forward
repair gains 0.41 points [−0.11, +0.95]. If training is
free that gain reaches 0.57 [0.06, 1.10], but we lack a
feasible comparison under each individual order's clocks.
The result changes with the cost assumption. Neither
short-search correction method earns a dev trial.

See `launch/{repair-paid-rc10.sh,cost-and-orders-retry.sh,rcgrid.py,rcread.py,lottery.py,plot-short-search.py}`,
`rc10.json`, `rc10-proof.json`, `rc10-lottery.json` and
`repair-paid-rc10-retry.log`.

## Before learning from self-correction

An [ungraded second look](traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers)
improves past answers. Does learning those answers
help a third request? Easy-to-find programs may be
cleaner labels, or just reinforce what this learner
already knows. [Recoding verified solutions](traced-recoding-solutions.md)
tested other descriptions without changing which
answers were accepted.

* On each archived training queue with a single
  request per generator, flatten actions under
  the exact menu active at the time. No external
  labels. Train on initial submissions in order,
  followed by successes on previously unanswered
  requests. This must reproduce the earlier
  [two-stage student](traced-unfinished-requests.md#no-clear-gain-from-delaying-unrelated-work)
  including model arrays and the training digest.
* For each successful review that took fewer attempts,
  **replace** the original lesson at its original
  place in that sequence. Keep all other observations
  and the estimator fixed. Also test preserving both
  versions by appending each revised lesson with
  changed primitive actions. Report how much the
  operation counts and learned functions change.
* Freeze and evaluate on the excluded generators
  from all three training folds and orders at 10k
  and 100k. Audit final submissions. Primary is
  the equal-weight mean of these budgets. Use
  the same source-paired intervals and report 4+
  and errors separately. Reuse checked deployments
  for matching controls. This is an opportunity
  test before paying for replay.
* Expect little transfer despite better answers.
  Continue to whole-job timing if replacement buys
  at least 0.50 points with positive 95% lower
  bound and 4+ ahead. Require the same of keeping
  both before separately testing that route.
  Training only. Prefix `jrf`. 2026-12-26 Pacific.

## Self-correction on past questions fails to improve future lessons

![Using corrected earlier answers to teach the next task](../reports/learning-value-20261221/teaching-revisions.png)

**Keep the original lessons.** On excluded training
sources, replacing them with programs that the final
model found sooner changed solves by −0.20 points
[−0.46, 0.05]. Keeping both changed solves by −0.26
[−0.56, 0.05]. Both upper bounds are far below the
0.50 target even before paying for review or refitting.
This is a different outcome from improving the
[answers to the queue itself](traced-unfinished-requests.md#public-retry-reproduces-the-decisions-and-pays-its-way).

| Training version | Future 10k | Future 100k | Mean | Mean 4+ | Mean wrong |
|---|---:|---:|---:|---:|---:|
| First plus new retry successes | 69.70% | 75.03% | 72.37% | 55.08% | 16.59% |
| Replace earlier answers | 69.56% | 74.77% | 72.16% | 55.01% | 16.68% |
| Append changed answers | 69.44% | 74.77% | 72.11% | 54.47% | 16.75% |

Replacement changed 12.96% of library definitions and
moved 2.87% of normalized operation mass (total variation).
Appending the changes added 10.28% more lessons and
14.50% more operation uses. Library turnover rose to
16.67%. All observations were ungraded. Expanded actions
reproduced the earlier student's digest and arrays.
Replayed the baseline alongside each alternative. See
`launch/jfgrid.py`, `jrf-results.json` and
`launch/plot-teaching-revisions.py` under
`checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.
