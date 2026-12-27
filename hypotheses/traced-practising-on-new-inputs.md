# Can a solved problem teach the learner what to practise next?

## Before generating new versions of old programs, 2026-12-25 Pacific

**Re-run a verified solution on a different request's
inputs.** This gives another exact problem for the same
program. The new outputs come from execution. A donor
can be a request the solver has never solved. The
learner need not guess what that request was asking.
Unlike [moving both ends of a path](traced-learning-from-discarded-work.md#changing-the-starting-point-as-well-as-the-goal),
the computation to learn stays the same. Every variant
uses the same amount of supervision on each action.

[DreamCoder](https://arxiv.org/abs/2006.08381) trains the
search model on imagined and replayed problems. Here the
interesting decision is which of many possible variants
could improve the learner on *other* questions. Try a
first-order estimate of progress, related to
[learning example weights from gradients](https://proceedings.mlr.press/v80/ren18a.html).
Also test where two predictors disagree about how hard
the new problem is, inspired by
[reducible holdout loss](https://proceedings.mlr.press/v162/mindermann22a.html).
There is no separate clean validation oracle here.

* Use only the verified corrected student's **mining**
  data, programs and learned vocabulary. For each real
  training problem, pair its program with shown inputs
  from unrelated sources having the same arity and outer
  types. Randomly try up to 40 panels and keep at most
  eight valid, nonconstant panels that do not just copy
  an input. Check the original execution. Record undefined
  or unsupported results. Use no held-out outputs or
  grades to choose among alternatives. Include sampling
  the original shown pairs with replacement. Never use
  tune, dev, the locked test or world evaluation tasks
  for training.
* Split the mining groups by generating program. Build
  a cheap regularized action predictor on each half,
  using the common vocabulary, feature scales and
  action identities. For a new panel, compute the
  gradient of its action loss under the predictor for
  the originating half. Compare it to the gradient
  on *real* problems from the other half under this
  same predictor. The normalized inner product estimates
  agreement on a small update. The donor inputs may
  belong to either training half. The shared upstream
  search and representation make this a teaching
  heuristic only. Confirm the meaning of the score
  with an explicit small step on the real loss.
* Choose a panel per original training program. Compare
  most and least aligned, random valid panel, easiest
  and hardest under the predictor, highest loss gap
  to the other predictor, closest to the original
  question and original-pair bootstrap. Use the
  original if no variant is available. Try a shuffled
  pairing of selected panels and labels. Predict an
  advantage for alignment over sheer difficulty.
* Fit the same convex prices and neural policy as
  in [learning from discarded work](traced-learning-from-discarded-work.md).
  Substitute 25% or 50% of supervision while holding
  the targets, steps, learning rate schedule and
  marginal prior fixed. Compare action loss on the
  previous correct paths on tune. Test the best mix
  by mean relative loss overall and on 4+ among
  aligned runs, and the best alternative on each
  architecture, with matched controls. Keep the
  original student, verified-only and shuffled
  controls. Test actual solves at 10k and 50k,
  delayed evaluation, cached calls and 10% joins.
* Require a point gained overall with positive change
  on 4+ at one cap and at most half a point lost at
  the other, or 15% CPU and elapsed savings with
  no solve loss. For a winner confirm across seeds,
  include the full cost of generation and fitting,
  refit on excluded training source groups, and
  extend the cheaper comparison by 25%, 50%, 100%,
  then double further until covering both clocks.
  Credit choosing what to practise only if the gain
  survives random inputs and reversing the criterion.
  Require a positive paired interval by source at
  covered cost before any new dev registration.

See `checkpoints/learning-value-20261221/` in the main
checkout for scripts and evidence.

## Learners that disagree select useful practice, 2026-12-25 Pacific

**The loss gap selects better examples for action prediction
than maximizing surprise.** The halfway neural blend trained
on 50% gap-selected views lowers loss by 4.63% overall and
3.92% at 4+ relative to the original linear predictor.
Actual solve rates are still open.

| How the new inputs are chosen | Linear, 25% | Linear 4+ | Neural, 50% | Neural 4+ |
|---|---:|---:|---:|---:|
| Original, no substitution | same | same | −1.64% | +0.82% |
| Sample shown pairs with replacement | +0.24% | +0.16% | −2.17% | −0.35% |
| Random transfer | +0.72% | +0.02% | −3.36% | −2.85% |
| Aligned update | +0.22% | +0.10% | −3.71% | −2.72% |
| Least aligned | +0.93% | +0.69% | −2.80% | −1.70% |
| Easiest | +0.41% | +1.31% | −2.99% | −1.43% |
| Hardest | +0.88% | −0.36% | −3.39% | −2.81% |
| Largest loss gap | −0.09% | −0.98% | −4.63% | −3.92% |

Changes in per-action negative log likelihood on solutions
already found on tune. The evaluation uses rounded and
clipped costs. Lower is better. For the neural policy,
the strongest result for the hardest problems alone uses
25% substitution, with −3.75% overall and −3.34% at 4+.
The best result from inputs close to the original is
−2.23% and −0.77% at 25%. Shuffling the correspondence
between the selected questions and programs raises loss
by 2.86% and 3.35% for the 50% neural gap condition.

* Split the original action labels by generating source
  between the two ridge learners. They share a vocabulary
  and feature scaling. The loss
  gap is the average cost of predicting the program's
  operations for the learner from its own half minus
  the cost for the learner from the other half. Among
  possible inputs for the same program, favor those
  where the other learner has the larger advantage.
  This choice differs from random for 85.85% of the
  original labels.
* For the gradient comparison use the cosine between
  the proposed update of the first learner and the
  direction reducing its loss on the other half. Central
  differences agree to within 0.000001 absolute RMS error.
  A step of norm 0.01 decreases opposite-half training
  loss by 0.0632% for aligned views, 0.0142% for
  anti-aligned and 0.0519% for random. This uses the
  comparison data to choose views. It is a check on the
  mechanism, not an independent result.
* Native replay reproduced the original output for
  99.32% of the labels. The whole-program probe has
  a shorter fuel limit than grading. No new transfer
  is attempted after a failed replay. 98.81% of labels
  acquired new inputs, 98.18% had a choice, and 14.10%
  of the accepted inputs came from requests without a
  verified training label. The prototype used 15.70
  CPU seconds to generate all choices and 1.31 CPU
  seconds to score them. Timings are provisional, with
  training on separate cores for another comparison.

For the solve screen select 25% for linear and 50%
for neural, with the decisions above, original-pair
bootstrap and shuffled controls. Test reversing the
loss gap for a gain from the gap selector before
attributing it to that choice.

See `launch/{dream_inputs.py,dreamselect.py,regenerate-dn.sh,regenerate-dnt.sh}`,
`dn-raw.npz`, `dn-selection.json` and `dn-proxy.json`.

## The solve check on the original order, 2026-12-25 Pacific

**The loss-gap learner passes the initial screen on tune.**
At 50k it leads the same neural model with random input
substitution by 0.69 percentage points. It is 1.38 points
above the linear baseline. A shuffled linear control
also gains 1.38 points. Selecting training examples
has not established a benefit yet.

| Training variation | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original linear | 71.48% | 59.29% | 73.88% | 64.60% |
| Neural on true questions only | 72.85% | 62.83% | 73.88% | 63.72% |
| Loss gap | 72.51% | 61.06% | 75.26% | 67.26% |
| Loss gap, shuffled labels | 71.48% | 58.41% | 73.54% | 61.95% |
| Aligned | 72.51% | 61.06% | 74.91% | 66.37% |
| Least aligned | 71.48% | 60.18% | 73.88% | 64.60% |
| Random | 71.13% | 60.18% | 74.57% | 66.37% |
| Bootstrap | 72.16% | 61.06% | 74.57% | 66.37% |
| Easy | 72.51% | 61.06% | 73.54% | 63.72% |
| Hard | 71.82% | 60.18% | 74.91% | 67.26% |
| Linear, loss gap | 71.13% | 58.41% | 73.54% | 63.72% |
| Linear, easy, shuffled | 71.48% | 58.41% | 75.26% | 67.26% |

Neural entries use the halfway blend with the linear
predictor. The gap model at 50k saves 11.7% solver CPU
but only 2.5% whole-job CPU and costs 0.8% more elapsed,
excluding training. No unshuffled linear model reaches
the accuracy threshold. All independent grades agree.
See `launch/new-inputs-de.sh`, `de{10,50}-proof.json`
and `audit-de{10,50}.json`.

### Before the repetitions

Keep the bank of executed panels and split used for
selection fixed. Test the repeatability of the policy
fit and the choice of labels at seeds 0, 1 and 2. Rotate
order. Reproduce the shared seed. Reverse the loss gap
as well as alignment and hardness. Compare with random,
bootstrap, neural verified-only, permutation of gap
labels and the original solver. Repeat the shuffled
easy linear control with new permutations. Use the
same solve and time requirements applied to the mean
solve rate and median timings. Require improvements
over the matched real-only policy and random substitution
as well as over the opposite criterion to pursue a
particular selector. A real-only advantage belongs in
the [nonlinear comparison](traced-learning-from-discarded-work.md).
If selection passes these checks, vary the generated
panels when rebuilding on held-out groups. Pay for the
full pipeline in the covered comparison.

## The gap survives changing the initialization, 2026-12-25 Pacific

[**Keep the loss gap for a held-out test.**](../reports/learning-value-20261221/practice-gap.png) It leads random
transfer at both budgets on each seed. At 50k the gain
over random is 0.46 percentage points [−0.55, 1.35].
The reversal control is weaker by 1.26 [0.36, 2.34].
Choosing by the largest positive gap was useful on
these requests. Its advantage over random practice
still has considerable uncertainty.

| How to practise | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original linear | 71.48% | 59.29% | 73.88% | 64.60% |
| Neural, original only | 72.16% | 61.65% | 73.77% | 64.31% |
| Gap | 72.05% | 60.47% | 75.14% | 67.55% |
| Reverse gap | 71.02% | 58.70% | 73.88% | 64.31% |
| Gap, shuffled labels | 71.36% | 59.00% | 73.65% | 63.72% |
| Random inputs | 71.36% | 60.18% | 74.68% | 66.96% |
| Bootstrap | 71.36% | 59.29% | 74.46% | 66.37% |
| Aligned | 71.82% | 60.18% | 74.57% | 66.37% |
| Least aligned | 71.48% | 60.18% | 73.88% | 65.49% |
| Easy | 72.28% | 60.47% | 73.88% | 64.31% |
| Hard | 71.48% | 59.88% | 74.46% | 66.96% |
| Linear, easy, shuffled | 71.13% | 58.11% | 74.68% | 66.37% |

At 50k, gap minus neural on the original data alone
is +1.37 [−0.53, 3.57]. At 10k it is −0.11
[−1.60, 1.30]. Relative to the original linear
policy at 50k, solver CPU falls by 13.7%, whole-job
CPU by 5.6% and elapsed by 4.6% before training.
Giving the original policy double the attempts reaches
75.26%. The interval for the difference at 50k on
4+ is [−1.16, 7.27]. The learner with the best
prediction loss passed the initial solve test here,
unlike many of our earlier interventions.

All seed-zero fits shared with the first screen
reproduced parameters, attempts and grades. Intervals
resample original generating programs after averaging
the seed-specific predictions per request. The seeds
vary the final fit and permutation. The generator,
two half-predictors and choice of training inputs
remained fixed. Evidence under `launch/{dreamrev.py,dreampool.py,practice-repeats.sh,practice-rotation-dx.sh,repeatread.py}`,
`dxr*-compare.json`, `dxr*b*-proof.json` and
`dx-pooled.json`.

### Before regenerating practice inside independent folds

Use the same three held-out source folds and the
verified multipass learner rebuilt for the
[correction comparison](traced-learning-from-corrections.md#one-pass-corrections-on-excluded-sources-2026-12-25-pacific).
For each complement and each seed regenerate the
possible panels from its own verified answers and
shown inputs. Also change the origin split with the
seed. Use the learner's original normalization within
the complement. Test gap, reversed gap, random,
gap with labels shuffled, the same neural policy
on the true pairs only, and the original prices.
Keep the same 50% substitution, network, blend and
training schedule. Charge the bank, selection and fit
to each learner that needs them. Recheck the shared
screen on the original inputs after simplifying data
preparation. No discarded-work data required.

Use 50k as primary and repeat 10k. Sum all fold costs,
take medians across seeds and show deployment cost
separately. Increase the cheaper side starting with
25%, 50%, 100%, doubling until both clocks are
covered. Compare gap against original prices,
random and the verified-only neural model this way.
For a general learning claim require positive paired
evidence vs the unchanged learner at covered cost
with improvement on 4+, a positive mean improvement
over random, reversal and real-only at the primary
cap, and consistency when stratifying by seed.
Assess credit for choosing the alternative inputs
against the random control separately. Keep dev
and the locked test closed.

## Reproducing the practice choices, 2026-12-25 Pacific

The separate bank and selection stages reproduced all checked
arrays for original-only, gap, reversed and random practice.
The checks include inputs, outputs, targets, source IDs and
ordering. This verifies the simplified data path before
timing the stages. It supplies no new transfer estimate.
See `launch/{training-scripts-parity.sh,dreamfold.py,choosedream.py,lpcheck.py}`
and `dtp-parity.json`.

## Disagreement does not transfer as a selection rule

![New practice on excluded training sources](../reports/learning-value-20261221/fresh-inputs-transfer.png)

**Extra examples help the neural policy. Random examples
work about as well.** At 50k the gain over using the original
examples alone is +0.65 points [0.05, 1.26], positive for each
seed. Against random selection it is −0.05 [−0.38, 0.29].
Reversing the criterion ties the original. Those intervals
resample source groups, pairing all policies and seeds.
The [tune separation](#the-gap-survives-changing-the-initialization-2026-12-25-pacific)
between the two directions disappears on excluded sources.

| Policy and practice | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original linear policy | 71.94% | 54.63% | 75.69% | 60.96% |
| Neural, original examples | 72.04% | 55.62% | 74.80% | 60.35% |
| New inputs, shuffled labels | 71.99% | 54.68% | 75.37% | 60.96% |
| Random | 72.59% | 56.37% | 75.50% | 60.81% |
| Reversed | 72.77% | 57.02% | 75.45% | 61.10% |
| Selected by disagreement | 72.72% | 56.69% | 75.45% | 60.81% |

**The simpler linear policy wins when we pay for training.**
At 50k, selection uses 6.62% less deployment CPU and 5.79%
less elapsed than the linear policy. With training, it costs
7.05% more CPU and 20.43% more elapsed. At 10k it leads
the linear learner by +0.78 points [0.13, 1.44], at 8.32%
more CPU and 21.71% more elapsed overall. Here is what
each cheaper policy buys with the savings. Affordable means
the largest tested cap within both median budgets. Cover
means the first one costing at least as much on both.

| Selection budget | Cheaper policy | Affordable | Solve | Cover | Solve |
|---|---|---:|---:|---:|---:|
| 50k | Linear | 100k | 76.38% | 400k | 77.25% |
| 50k | Random | 50k | 75.50% | 75k | 75.91% |
| 50k | Original examples | 100k | 75.61% | 200k | 76.10% |
| 10k | Linear | 40k | 75.16% | 320k | 77.11% |
| 10k | Random | 10k | 72.59% | 40k | 75.21% |
| 10k | Original examples | 40k | 74.49% | 160k | 75.92% |

The linear policy at 100k beats the 50k proposal by 0.93
points [0.24, 1.62] and by 1.54 points on 4+, with 1.64%
less total CPU and 13.90% less elapsed. The baseline alone
clears the decision, so no dev run. Full bills include the
shared searches once per fit. Efficiency could differ with
extensive reuse. See `launch/{dgv-held-out.sh,foldpay.py,foldread.py}`,
`dgv{10,50}{,-proof}.json`, `audit-dgvx*.json`. The interim
`dgv50-paid.json` and final analysis agree exactly.

## Can a learner make its own exercises by combining newly invented functions?

The [separate skills example](traced-need-for-an-invention.md#a-solution-needed-two-functions-learned-from-different-sources)
shows an answer that depends on inventions learned
from disjoint sources. Instead of waiting for such
an exercise, let the learner make one. The question
is whether predicting the actions behind its own
examples helps search on real requests. Earlier
[play from scratch](traced-practising-from-scratch.md)
lacked both learned functions and real starting states.

* Freeze the ordinary 25k learner that sees
  requests without grades (`cpr0-25000.npz`).
  Use only its own practice inputs. Expand its
  submitted solutions and find which typed
  inventions appeared anywhere under each source
  program. Require two distinct inventions with
  no shared source in that practice order.
* On each stack set try six random compositions
  with compatible types. The second call must
  consume the first result and may take another
  original input. Require both stages to vary
  across the visible examples and to differ from
  the original inputs and from one another.
  Independently replay the selected exercises
  with full programs. No new external feedback.
* Choose one successful composition per eligible
  request. Primary rule chooses the one whose
  two calls look most unexpected to the current
  learner. Minimize their mean logit adjustment
  relative to the prior on the synthetic question.
  Compare a random valid pair from the same request,
  the first call alone from the primary pair,
  its shuffled pair labels across requests, and
  lowering all conditional weights of inventions
  with no generated signal. Give the single call
  double weight so all generated fits see the
  same total weight. Use seed zero.
* Use the same ridge estimator on these new tasks.
  Replace 25% of the original conditional weights
  of inventions, transforming back into the
  original feature coordinates and centering at
  the original mean. Keep the prior, base operation
  prices, menu, and deployment code unchanged.
  The shrinkage control just multiplies the old
  conditional weights of inventions by 75%.
* On training tune at 10k and 100k check solve
  rate, 4+, wrong answers and search work. Use
  type delays, call caching, 10% learned backward
  steps and refinement. Expect selecting unexpected
  combinations to help the longer search. Require
  at least 0.50 points over the original at 100k,
  positive 4+, no loss at 10k and a lead over
  shuffled labels and shrinkage to repeat with new
  seeds. Allow the random pair rule the same check
  but prefer it unless selection adds 0.50 points.
  Learning cost and a matched search comparison
  on excluded training sources would follow a
  reliable screen. No dev or locked test.
  Prefix `wpa`. 2026-12-27 Pacific.

## An individual demonstration beats an unexpected combination on tune

**The proposed selection rule missed.** Unexpected
pairs gained 0.69 points at 100k but trailed
the original at 10k. Random pairs tied shrinkage
at 100k. The best result came from teaching only
the first function of the selected combination.
That comparison is exploratory.

| Conditional prices on training tune | 10k | 4+ | 100k | 4+ | Wrong at 100k |
|---|---:|---:|---:|---:|---:|
| Original | 67.70% | 51.33% | 72.16% | 61.95% | 20.96% |
| Unexpected pair | 67.35% | 50.44% | 72.85% | 62.83% | 19.59% |
| Random pair | 67.35% | 51.33% | 72.51% | 62.83% | 20.27% |
| First function alone | **68.38%** | **52.21%** | **73.20%** | **63.72%** | 19.93% |
| Shuffled pair labels | 66.67% | 50.44% | 72.51% | 62.83% | 19.93% |
| Shrinkage alone | 66.67% | 50.44% | 72.51% | 62.83% | 19.93% |

An exercise was available for 98.88% of practice
requests. 62.78% of draws produced a distinct valid
pair. The selected exercise differed from random on
68.72% of eligible requests. Selection did exploit
the model. Mean logit adjustment for the intended
actions fell from 0.97 to 0.11. All selected
programs replayed independently, including the
intermediate results. First-call training saved
only 0.38% of search CPU at 100k before paying
for the exercises. No cost claim.

See `launch/play_pairs.py`, `launch/wpafit.py`,
`launch/wpacheck.py`, `launch/wpagrid.py`,
`practising-compositions.log`, `wpa-learning.json`,
`wpa-problems.jsonl`, `wpa-replay.json` and
`wpa-results.json` under
`checkpoints/learning-value-20261221/`.
2026-12-27 Pacific.

### Can the learner just try a function on an old input?

The first-call result still used the second
function to choose what to practise. Avoid that
work. The [similarity test](traced-first-prices.md#similarity-misleads-the-search)
looked at functions before seeing when they were
useful. Here the learner has already observed demand.

* Use the other practice orders, with new generator
  seeds one and two respectively. For each practice
  request sample a compatible invention, bind its
  arguments to input columns, run it, and accept
  the first varying output distinct from the inputs.
  Stop after six draws. No combinations or scoring
  of potential exercises for this arm.
* Retain the earlier weight, centering and duplication
  of the single action. Compare to the original,
  shrinkage alone, permuting these direct labels,
  and the first-call control above with its original
  selection. Preserve the learned vocabulary and
  replay generated programs as before. Do not repeat
  the two-call training rules that failed the screen.
* Predict that direct training improves 100k by
  0.50 points on average, with gains in both
  orders, higher average 4+ and no mean loss at
  10k. Require an average advantage over shrinkage
  and shuffling at 100k. Apply the same criteria
  to the exploratory first-call control and prefer
  the cheap rule if both pass. Only then consider
  a full cost test on excluded groups. No dev or
  locked test. Prefix `wpb`. 2026-12-27 Pacific.

## The single-call gain disappears on the other orders

**Stop here.** Neither way of choosing exercises
beat the existing learner at 100k. The cheaper
method tied or lost on each practice order.
The exploratory gain from using just the first
call of a surprising pair did not repeat.

| Training | 10k | 10k 4+ | 100k | 100k 4+ | Wrong at 100k |
|---|---:|---:|---:|---:|---:|
| Original | 68.04% | 52.21% | **72.68%** | **62.39%** | 19.76% |
| Direct | 67.87% | 51.77% | 72.51% | 61.95% | 19.93% |
| First of pair | **68.21%** | **53.10%** | 72.34% | **62.39%** | 20.27% |
| Shrinkage | 68.04% | 51.77% | 72.16% | 61.50% | 20.10% |
| Permuted direct | 68.04% | 51.77% | 71.99% | 61.06% | 20.27% |

These are tune averages over the remaining orders.
The 100k changes were −0.34 and 0.00 points
for direct practice and −0.69 and 0.00 for
the first of a pair. Sampling and building the
features for direct practice took 1.16–1.21 CPU s
versus 6.03–6.29 for pair selection, before fitting
and deployment. Generated exercises passed independent
replay. No further cost test or dev use.

The second generation stopped before completing
because the search compiler cache omitted the
probe. Resumed with the combined cache and
unchanged code. See `practising-single-calls.log`,
`wpb2-generate.log`, `wpb2-restart.log`,
`single-calls-second-order.log`, `launch/play_direct.py`,
`launch/wpbfit.py`, `launch/wpbcheck.py`,
`launch/wpbgrid.py`, `wpb1-learning.json`,
`wpb2-learning.json`, `wpb1-replay.json`,
`wpb2-replay.json`, `wpb1-results.json` and
`wpb2-results.json`. 2026-12-27 Pacific.
